"""Trade-off study: APU (Brayton + load compressor) vs rotary engine.

Both architectures are evaluated under identical mission boundary conditions:
ambient ISA (including hot-day offset), flight Mach, electrical demand and
pneumatic bleed demand.  The model is conceptual: mass/volume correlations,
cooling heat shares and eductor coefficients are declared parameters, not
certified manufacturer data.
"""

from __future__ import annotations

import copy
from pathlib import Path
from typing import Any

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from apu_mdao.disciplines.apu import APUInlet, ExhaustDuct, LoadCompressor, pressure_loss_pi
from apu_mdao.disciplines.rotary import (
    RotaryEngineConfig,
    RotaryEngineModel,
)
from apu_mdao.disciplines.subsystems import (
    CoolingSystemModel,
    EductorModel,
)
from apu_mdao.io.config import MissionPoint, TradeoffConfig, default_tradeoff_config
from apu_mdao.io.datasets import save_records
from apu_mdao.thermo.atmosphere import isa_atmosphere
from apu_mdao.workflows.on_design import build_on_design_mda_coolprop


def _build_apu_mda(config: TradeoffConfig, eductor_enabled: bool) -> Any:
    ratio = EductorModel(config.eductor).effective_backpressure_ratio(eductor_enabled)
    pi_exh_eff = config.apu.pi_exh / max(ratio, 0.2)
    return build_on_design_mda_coolprop(pi_exh=pi_exh_eff)


def evaluate_apu_point(
    point: MissionPoint,
    config: TradeoffConfig,
    mda: Any,
    cooling_model: CoolingSystemModel,
    eductor_model: EductorModel,
    include_cooling: bool = True,
    eductor_enabled: bool | None = None,
    n_cooling_iter: int = 2,
) -> dict[str, float]:
    """Evaluate APU for one mission point including shared cooling loop."""
    T_0, P_0 = isa_atmosphere(point.altitude_m, dT_isa=point.dT_isa)
    apu = config.apu
    on_eductor = config.apu.enable_eductor if eductor_enabled is None else bool(eductor_enabled)
    ratio = eductor_model.effective_backpressure_ratio(on_eductor)
    pi_exh_eff = apu.pi_exh / max(ratio, 0.2)

    P_elec = float(point.P_elec)
    res: dict[str, Any] = {}
    cool: dict[str, float] = {}
    for _ in range(max(1, n_cooling_iter) if include_cooling else 1):
        res = mda.execute(
            {
                "T_0": np.array([T_0]),
                "P_0": np.array([P_0]),
                "M_0": np.array([point.mach]),
                "m_core": np.array([apu.m_core]),
                "m_bleed": np.array([point.m_bleed]),
                "P_elec": np.array([P_elec]),
            }
        )
        m_f = float(res["m_f"].item())
        if not include_cooling:
            break
        fuel_power = m_f * apu.LHV
        Q_heat = (
            config.apu_heat_fraction_fuel * fuel_power
            + config.apu_heat_fraction_elec * P_elec
        )
        cool = cooling_model.evaluate(
            Q_heat, T_0, apu.m_core, bleed_fraction=config.cooling.bleed_cooling_fraction
        )
        P_elec = float(point.P_elec) + cool["W_cool_aux"]

    if not include_cooling:
        cool = cooling_model.evaluate(
            0.0, T_0, apu.m_core, bleed_fraction=0.0
        )

    # Eductor coupling (optional, explicit flag; disabled => zero flows)
    m_f = float(res["m_f"].item())
    m_4 = float(res["m_4"].item()) if "m_4" in res else apu.m_core + m_f
    T_t5 = float(res["T_t5"].item())
    P_t5 = P_0 / pi_exh_eff
    edu = eductor_model.evaluate(
        m_4, P_t5, T_t5, P_0, T_0 + 20.0, enabled=on_eductor
    )
    W_lc = float(res["W_lc"].item()) if "W_lc" in res else 0.0
    W_useful = W_lc + float(point.P_elec)
    mf_kgh = m_f * 3600.0
    return {
        "architecture": "apu",
        "point": point.name,
        "altitude_m": point.altitude_m,
        "dT_isa": point.dT_isa,
        "mach": point.mach,
        "m_bleed": point.m_bleed,
        "P_elec_kW": point.P_elec / 1e3,
        "W_lc_kW": W_lc / 1e3,
        "P_useful_kW": W_useful / 1e3,
        "mf_kgh": mf_kgh,
        "mf_dp_kgh": mf_kgh if point.name == "dp" else float("nan"),
        "T_t3_C": float(res["T_t3"].item()) - 273.15,
        "T_t4_C": float(res["T_t4"].item()) - 273.15,
        "EGT_C": T_t5 - 273.15,
        "W_t_kW": float(res["W_t"].item()) / 1e3,
        "SFC_eq_kgh_per_kWe": mf_kgh / max(W_useful / 1e3, 1e-9),
        "SFC_elec_kgh_per_kWe": mf_kgh / max(point.P_elec / 1e3, 1e-9),
        "Q_cooling_kW": cool["Q_heat"] / 1e3,
        "Q_rejected_kW": cool["Q_rejected"] / 1e3,
        "W_cool_aux_kW": cool["W_cool_aux"] / 1e3,
        "T_coolant_out_C": cool["T_coolant_out_C"],
        "T_margin_K": cool["T_margin_K"],
        "cooling_feasible": float(cool["feasible"]),
        "feasible": float(
            cool["feasible"] > 0.5
            and (T_t5 - 273.15) <= config.max_EGT_C
        ),
        "eductor_enabled": float(on_eductor),
        "eductor_m_secondary_kgs": edu["m_secondary"],
        "eductor_entrainment": edu["entrainment_ratio"],
        "eductor_backpressure_delta_Pa": edu["backpressure_delta"],
        "eductor_ventilation_gain_kgs": edu["secondary_ventilation_gain"],
        "eductor_thermal_signature_reduction": edu["thermal_signature_reduction"],
        "shaft_residual_W": float(res["shaft_residual"].item()),
    }


def evaluate_rotary_point(
    point: MissionPoint,
    config: TradeoffConfig,
    rotary_model: RotaryEngineModel,
    inlet: APUInlet,
    lc: LoadCompressor,
    cooling_model: CoolingSystemModel,
    eductor_model: EductorModel,
    include_cooling: bool = True,
    eductor_enabled: bool | None = None,
    n_cooling_iter: int = 2,
) -> dict[str, float]:
    """Evaluate the rotary-engine architecture at the same boundary point."""
    T_0, P_0 = isa_atmosphere(point.altitude_m, dT_isa=point.dT_isa)
    apu = config.apu
    on_eductor = config.apu.enable_eductor if eductor_enabled is None else bool(eductor_enabled)

    r_in = inlet.execute(
        {
            "T_0": np.array([T_0]),
            "P_0": np.array([P_0]),
            "M_0": np.array([point.mach]),
            "pi_d": np.array([apu.pi_d]),
        }
    )
    r_lc = lc.execute(
        {
            "T_t2": r_in["T_t2"],
            "P_t2": r_in["P_t2"],
            "m_bleed": np.array([point.m_bleed]),
            "pi_lc": np.array([apu.pi_lc]),
            "eta_lc": np.array([apu.eta_lc]),
        }
    )
    W_lc = float(r_lc["W_lc"].item())
    # Bleed air is supplied by a geared/electric load compressor on the rotary shaft
    P_shaft = (
        point.P_elec / (apu.eta_gen * apu.eta_gb)
        + W_lc / max(apu.eta_gb, 1e-6)
    )
    res: dict[str, float] = {}
    cool: dict[str, float] = {}
    Q_waste_elec = point.P_elec * (1.0 / (apu.eta_gen * apu.eta_gb) - 1.0)
    for _ in range(max(1, n_cooling_iter) if include_cooling else 1):
        res = rotary_model.evaluate(P_shaft, T_0, P_0, 1.0)
        if not include_cooling:
            break
        Q_heat = (
            res["Q_cooling"]
            + Q_waste_elec
            + config.rotary_heat_fraction_elec * point.P_elec
        )
        cool = cooling_model.evaluate(
            Q_heat, T_0, max(res["m_air"], 0.05),
            bleed_fraction=0.0,
        )
        P_shaft = (
            point.P_elec / (apu.eta_gen * apu.eta_gb)
            + W_lc / max(apu.eta_gb, 1e-6)
            + cool["W_cool_aux"] / (apu.eta_gen * apu.eta_gb)
        )
    if not include_cooling:
        cool = cooling_model.evaluate(0.0, T_0, max(res["m_air"], 0.05), 0.0)

    res = rotary_model.evaluate(P_shaft, T_0, P_0, 1.0)
    # Rotary exhaust routed through optional eductor/ventilation
    edu = eductor_model.evaluate(
        res["m_exh"], P_0 * 1.02, res["EGT_K"], P_0, T_0 + 15.0, enabled=on_eductor
    )
    mf_kgh = res["m_f"] * 3600.0
    W_useful = point.P_elec + W_lc
    return {
        "architecture": "rotary",
        "point": point.name,
        "altitude_m": point.altitude_m,
        "dT_isa": point.dT_isa,
        "mach": point.mach,
        "m_bleed": point.m_bleed,
        "P_elec_kW": point.P_elec / 1e3,
        "W_lc_kW": W_lc / 1e3,
        "P_useful_kW": W_useful / 1e3,
        "P_shaft_kW": res["P_shaft"] / 1e3,
        "P_max_kW": res["P_max"] / 1e3,
        "load_frac": res["load_frac"],
        "air_excess": res["air_excess"],
        "mf_kgh": mf_kgh,
        "mf_dp_kgh": mf_kgh if point.name == "dp" else float("nan"),
        "T_t3_C": float("nan"),
        "T_t4_C": res["T_peak_K"] - 273.15,
        "T_peak_C": res["T_peak_K"] - 273.15,
        "EGT_C": res["EGT_K"] - 273.15,
        "W_t_kW": res["P_shaft"] / 1e3,
        "SFC_eq_kgh_per_kWe": mf_kgh / max(W_useful / 1e3, 1e-9),
        "SFC_elec_kgh_per_kWe": mf_kgh / max(point.P_elec / 1e3, 1e-9),
        "SFC_kg_per_kWh": res["SFC"] * 3.6e6,
        "eta_brake_pct": res["eta_brake"] * 100.0,
        "eta_otto_pct": res["eta_otto"] * 100.0,
        "Q_cooling_kW": cool["Q_heat"] / 1e3,
        "Q_rejected_kW": cool["Q_rejected"] / 1e3,
        "W_cool_aux_kW": cool["W_cool_aux"] / 1e3,
        "T_coolant_out_C": cool["T_coolant_out_C"],
        "T_margin_K": cool["T_margin_K"],
        "cooling_feasible": float(cool["feasible"]),
        "feasible": float(
            res["feasible"] > 0.5
            and cool["feasible"] > 0.5
            and (res["EGT_K"] - 273.15) <= config.max_EGT_rotary_C
        ),
        "eductor_enabled": float(on_eductor),
        "eductor_m_secondary_kgs": edu["m_secondary"],
        "eductor_entrainment": edu["entrainment_ratio"],
        "eductor_backpressure_delta_Pa": edu["backpressure_delta"],
        "eductor_ventilation_gain_kgs": edu["secondary_ventilation_gain"],
        "eductor_thermal_signature_reduction": edu["thermal_signature_reduction"],
        "shaft_residual_W": 0.0,
    }


def estimate_mass_volume(
    architecture: str,
    P_design_kW: float,
    Q_cooling_kW: float,
    config: TradeoffConfig,
    eductor_enabled: bool = False,
) -> dict[str, float]:
    """Conceptual mass/volume estimates (declared linear correlations)."""
    if architecture == "apu":
        mass = config.apu_mass_per_kw_kg * P_design_kW
        volume = config.apu_volume_per_kw_m3 * P_design_kW
    else:
        mass = config.rotary.mass_per_kw_kg * P_design_kW
        volume = config.rotary.volume_per_kw_m3 * P_design_kW
    mass += config.cooling_mass_per_kw_kg * Q_cooling_kW
    volume += config.cooling_volume_per_kw_m3 * Q_cooling_kW
    if eductor_enabled:
        mass += config.eductor.mass_kg
        volume += config.eductor.volume_m3
    return {"mass_kg": mass, "volume_m3": volume}


def _weighted_summary(records: list[dict[str, Any]], weights: dict[str, float]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for arch in ("apu", "rotary"):
        rows = [r for r in records if r["architecture"] == arch]
        wsum = sum(weights.get(r["point"], 1.0) for r in rows)
        if wsum <= 0:
            continue
        def wavg(key: str) -> float:
            return sum(weights.get(r["point"], 1.0) * float(r[key]) for r in rows) / wsum
        out[arch] = {
            "weighted_mf_kgh": wavg("mf_kgh"),
            "weighted_SFC_eq_kgh_per_kWe": wavg("SFC_eq_kgh_per_kWe"),
            "weighted_SFC_elec_kgh_per_kWe": wavg("SFC_elec_kgh_per_kWe"),
            "weighted_EGT_C": wavg("EGT_C"),
            "weighted_Q_cooling_kW": wavg("Q_cooling_kW"),
            "weighted_W_cool_aux_kW": wavg("W_cool_aux_kW"),
            "weighted_useful_kW": wavg("P_useful_kW"),
            "all_feasible": bool(all(float(r["feasible"]) > 0.5 for r in rows)),
        }
    if "apu" in out and "rotary" in out:
        a, r = out["apu"], out["rotary"]
        out["delta_pct"] = {
            "weighted_mf_kgh": 100.0 * (a["weighted_mf_kgh"] - r["weighted_mf_kgh"]) / r["weighted_mf_kgh"],
            "weighted_SFC_eq_kgh_per_kWe": 100.0 * (
                a["weighted_SFC_eq_kgh_per_kWe"] - r["weighted_SFC_eq_kgh_per_kWe"]
            ) / r["weighted_SFC_eq_kgh_per_kWe"],
            "weighted_EGT_C": a["weighted_EGT_C"] - r["weighted_EGT_C"],
        }
    return out


# ---------------------------------------------------------------------------
# Plot helpers (technical clean style)
# ---------------------------------------------------------------------------
def _style() -> None:
    plt.rcParams.update({
        "font.size": 10,
        "axes.grid": True,
        "grid.alpha": 0.25,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "figure.dpi": 120,
    })


def _plot_mission(records: list[dict[str, Any]], weights: dict[str, float], path: Path) -> None:
    _style()
    points = list(dict.fromkeys(r["point"] for r in records))
    x = np.arange(len(points))
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.4))
    for ax, metric, ylabel in [
        (axes[0], "mf_kgh", "Consumo de combustible  [kg/h]"),
        (axes[1], "EGT_C", "EGT  [°C]"),
    ]:
        width = 0.36
        for j, (arch, color, label) in enumerate([
            ("apu", "#1f77b4", "APU (Brayton + carga)"),
            ("rotary", "#d62728", "Motor rotativo"),
        ]):
            vals = []
            for pt in points:
                row = next(r for r in records if r["architecture"] == arch and r["point"] == pt)
                vals.append(row[metric])
            ax.bar(x + (j - 0.5) * width, vals, width, color=color, label=label)
        ax.set_xticks(x)
        ax.set_xticklabels(points, rotation=15)
        ax.set_ylabel(ylabel)
        ax.legend(fontsize=8)
    fig.suptitle("Trade-off APU vs. motor rotativo bajo misión ponderada")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def _plot_temperature_sweep(records: list[dict[str, Any]], path: Path) -> None:
    _style()
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    for arch, color, marker, label in [
        ("apu", "#1f77b4", "o", "APU"),
        ("rotary", "#d62728", "s", "Rotativo"),
    ]:
        rows = sorted(
            [r for r in records if r["architecture"] == arch],
            key=lambda r: r["dT_isa"],
        )
        dt = [r["dT_isa"] for r in rows]
        axes[0].plot(dt, [r["mf_kgh"] for r in rows], marker=marker, color=color, label=label)
        axes[1].plot(dt, [r["EGT_C"] for r in rows], marker=marker, color=color, label=label)
    axes[0].set_xlabel("Desviación térmica ISA  ΔT  [K]")
    axes[0].set_ylabel("Combustible  [kg/h]")
    axes[0].set_title("Sensibilidad al día caluroso (90 kW, bleed 1 kg/s)")
    axes[0].legend(fontsize=8)
    axes[1].set_xlabel("Desviación térmica ISA  ΔT  [K]")
    axes[1].set_ylabel("EGT  [°C]")
    axes[1].set_title("Temperatura de escape")
    axes[1].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def _plot_power_sweep(records: list[dict[str, Any]], path: Path) -> None:
    _style()
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    for arch, color, marker, label in [
        ("apu", "#1f77b4", "o", "APU"),
        ("rotary", "#d62728", "s", "Rotativo"),
    ]:
        rows = sorted(
            [r for r in records if r["architecture"] == arch],
            key=lambda r: r["P_elec_kW"],
        )
        p = [r["P_elec_kW"] for r in rows]
        axes[0].plot(p, [r["mf_kgh"] for r in rows], marker=marker, color=color, label=label)
        axes[1].plot(p, [r["Q_rejected_kW"] for r in rows], marker=marker, color=color, label=label)
    axes[0].set_xlabel("Demanda eléctrica  [kW]")
    axes[0].set_ylabel("Combustible  [kg/h]")
    axes[0].set_title("Curva de potencia (ISA, bleed 1 kg/s)")
    axes[0].legend(fontsize=8)
    axes[1].set_xlabel("Demanda eléctrica  [kW]")
    axes[1].set_ylabel("Calor rechazado al ambiente  [kW]")
    axes[1].set_title("Carga térmica del sistema de refrigeración")
    axes[1].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def _plot_feasibility(records: list[dict[str, Any]], path: Path) -> None:
    _style()
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.4), sharex=True, sharey=True)
    for ax, arch, title in [
        (axes[0], "apu", "APU"),
        (axes[1], "rotary", "Motor rotativo"),
    ]:
        rows = [r for r in records if r["architecture"] == arch]
        dts = sorted({r["dT_isa"] for r in rows})
        ps = sorted({r["P_elec_kW"] for r in rows})
        mat = np.full((len(ps), len(dts)), np.nan)
        for r in rows:
            i = ps.index(r["P_elec_kW"])
            j = dts.index(r["dT_isa"])
            mat[i, j] = float(r["feasible"])
        # fuel contour for context
        pm = np.zeros_like(mat)
        for r in rows:
            i = ps.index(r["P_elec_kW"])
            j = dts.index(r["dT_isa"])
            pm[i, j] = r["mf_kgh"]
        cf = ax.contourf(dts, ps, pm, levels=10, cmap="viridis", alpha=0.75)
        cb = fig.colorbar(cf, ax=ax)
        cb.set_label("Combustible  [kg/h]", fontsize=8)
        # Mark infeasible points
        for r in rows:
            if float(r["feasible"]) < 0.5:
                ax.scatter(r["dT_isa"], r["P_elec_kW"], marker="x", color="crimson", s=45)
        ax.set_title(title)
        ax.set_xlabel("ΔT ISA  [K]")
    axes[0].set_ylabel("Demanda eléctrica  [kW]")
    fig.suptitle("Frontera de factibilidad (x rojo = punto no factible)")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def _plot_cooling(records: list[dict[str, Any]], path: Path) -> None:
    _style()
    points = list(dict.fromkeys(r["point"] for r in records))
    x = np.arange(len(points))
    fig, ax = plt.subplots(figsize=(9, 4.4))
    width = 0.36
    for j, (arch, color, label) in enumerate([
        ("apu", "#1f77b4", "APU"),
        ("rotary", "#d62728", "Rotativo"),
    ]):
        vals = []
        for pt in points:
            row = next(r for r in records if r["architecture"] == arch and r["point"] == pt)
            vals.append(row["Q_rejected_kW"])
        ax.bar(x + (j - 0.5) * width, vals, width, color=color, label=label)
    ax.set_xticks(x)
    ax.set_xticklabels(points, rotation=15)
    ax.set_ylabel("Calor rechazado  [kW]")
    ax.set_title("Balance térmico del sistema de refrigeración por punto de misión")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def _plot_eductor(records: list[dict[str, Any]], path: Path) -> None:
    _style()
    fig, ax = plt.subplots(figsize=(7.5, 4.2))
    labels = [f"{r['point']} ({r['architecture']})" for r in records]
    vals = [r["mf_kgh"] for r in records]
    colors = ["#1f77b4" if r["eductor_enabled"] < 0.5 else "#2ca02c" for r in records]
    ax.bar(range(len(vals)), vals, color=colors)
    ax.set_xticks(range(len(vals)))
    ax.set_xticklabels(labels, rotation=20, fontsize=8)
    ax.set_ylabel("Combustible  [kg/h]")
    ax.set_title("Eductor opcional: efecto sobre consumo (azul=off, verde=on)")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def run_tradeoff_study(
    config: TradeoffConfig | None = None,
    plot_dir: str | Path | None = None,
    data_dir: str | Path | None = None,
    include_sweeps: bool = True,
    include_eductor_variants: bool = True,
) -> dict[str, Any]:
    """Run mission trade-off, sensitivity sweeps and optional eductor comparison."""
    config = copy.deepcopy(config or default_tradeoff_config())
    cooling = CoolingSystemModel(config.cooling)
    eductor = EductorModel(config.eductor)
    rotary = RotaryEngineModel(config.rotary)
    inlet = APUInlet()
    lc = LoadCompressor()
    mda_apu = _build_apu_mda(config, eductor_enabled=config.apu.enable_eductor)

    mission_records: list[dict[str, Any]] = []
    for pt in config.mission:
        mission_records.append(
            evaluate_apu_point(pt, config, mda_apu, cooling, eductor,
                               eductor_enabled=config.apu.enable_eductor)
        )
        mission_records.append(
            evaluate_rotary_point(pt, config, rotary, inlet, lc, cooling, eductor,
                                  eductor_enabled=config.apu.enable_eductor)
        )
    weights = {pt.name: pt.weight for pt in config.mission}
    summary = _weighted_summary(mission_records, weights)

    # Sizing point (design mission or first point)
    dp_row = next(
        (r for r in mission_records if r["architecture"] == "apu" and r["point"] == "dp"),
        next(r for r in mission_records if r["architecture"] == "apu"),
    )
    P_design_kW = max(float(dp_row["P_useful_kW"]), 1.0)
    Q_cool_dp = max(
        r["Q_cooling_kW"] for r in mission_records
        if r["architecture"] == "apu" and r["point"] == dp_row["point"]
    )
    summary["sizing"] = {
        "P_design_kW": P_design_kW,
        "Q_cooling_apu_dp_kW": Q_cool_dp,
        "eductor_enabled": config.apu.enable_eductor,
    }
    for arch in ("apu", "rotary"):
        summary[arch]["mass_volume"] = estimate_mass_volume(
            arch, P_design_kW, Q_cool_dp, config, config.apu.enable_eductor
        )

    sweep_records: list[dict[str, Any]] = []
    feasibility_records: list[dict[str, Any]] = []
    eductor_records: list[dict[str, Any]] = []
    if include_sweeps:
        # Hot-day sweep at sea level, bleed 1 kg/s, 90 kW electric
        for dt in (-10.0, 0.0, 10.0, 20.0, 35.0, 45.0):
            pt = MissionPoint(f"temp_{dt:+.0f}", 0.0, dt, 0.0, 1.0, 90.0e3, 1.0)
            sweep_records.append(
                evaluate_apu_point(pt, config, mda_apu, cooling, eductor)
            )
            sweep_records.append(
                evaluate_rotary_point(pt, config, rotary, inlet, lc, cooling, eductor)
            )
        # Power sweep at ISA sea level, bleed 1 kg/s
        for p_kw in (40.0, 60.0, 80.0, 100.0, 120.0, 140.0):
            pt = MissionPoint(f"power_{p_kw:.0f}", 0.0, 0.0, 0.0, 1.0, p_kw * 1e3, 1.0)
            sweep_records.append(
                evaluate_apu_point(pt, config, mda_apu, cooling, eductor)
            )
            sweep_records.append(
                evaluate_rotary_point(pt, config, rotary, inlet, lc, cooling, eductor)
            )
        # Feasibility frontier over hot-day offset and electric demand
        for dt in (0.0, 15.0, 25.0, 35.0, 45.0):
            for p_kw in (40.0, 60.0, 80.0, 100.0, 120.0, 140.0):
                pt = MissionPoint(f"f_{dt:.0f}_{p_kw:.0f}", 0.0, dt, 0.0, 1.0,
                                  p_kw * 1e3, 1.0)
                feasibility_records.append(
                    evaluate_apu_point(pt, config, mda_apu, cooling, eductor)
                )
                feasibility_records.append(
                    evaluate_rotary_point(pt, config, rotary, inlet, lc, cooling, eductor)
                )

    if include_eductor_variants:
        dp_point = next(
            (pt for pt in config.mission if pt.name == "dp"), config.mission[0]
        )
        for enabled in (False, True):
            mda_variant = _build_apu_mda(config, eductor_enabled=enabled)
            eductor_records.append(
                evaluate_apu_point(
                    dp_point, config, mda_variant, cooling, eductor,
                    eductor_enabled=enabled,
                )
            )
            eductor_records.append(
                evaluate_rotary_point(
                    dp_point, config, rotary, inlet, lc, cooling, eductor,
                    eductor_enabled=enabled,
                )
            )

    figures: dict[str, str] = {}
    if plot_dir is not None:
        plot_path = Path(plot_dir)
        plot_path.mkdir(parents=True, exist_ok=True)
        outputs = {
            "mission": plot_path / "tradeoff_mission.png",
            "temperature": plot_path / "tradeoff_temperature_sweep.png",
            "power": plot_path / "tradeoff_power_sweep.png",
            "feasibility": plot_path / "tradeoff_feasibility.png",
            "cooling": plot_path / "tradeoff_cooling.png",
        }
        _plot_mission(mission_records, weights, outputs["mission"])
        if include_sweeps:
            _plot_temperature_sweep(
                [r for r in sweep_records if r["point"].startswith("temp_")],
                outputs["temperature"],
            )
            _plot_power_sweep(
                [r for r in sweep_records if r["point"].startswith("power_")],
                outputs["power"],
            )
            _plot_feasibility(feasibility_records, outputs["feasibility"])
        _plot_cooling(mission_records, outputs["cooling"])
        if include_eductor_variants:
            outputs["eductor"] = plot_path / "tradeoff_eductor.png"
            _plot_eductor(eductor_records, outputs["eductor"])
        figures = {k: str(v) for k, v in outputs.items()}
    if data_dir is not None:
        data_path = Path(data_dir)
        data_path.mkdir(parents=True, exist_ok=True)
        save_records(mission_records, data_path / "tradeoff_mission.json")
        save_records(mission_records, data_path / "tradeoff_mission.csv")
        if include_sweeps:
            save_records(sweep_records, data_path / "tradeoff_sweeps.json")
            save_records(feasibility_records, data_path / "tradeoff_feasibility.json")
        if include_eductor_variants:
            save_records(eductor_records, data_path / "tradeoff_eductor.json")
        import json

        (data_path / "tradeoff_summary.json").write_text(
            json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8"
        )

    return {
        "mission_records": mission_records,
        "summary": summary,
        "sweep_records": sweep_records,
        "feasibility_records": feasibility_records,
        "eductor_records": eductor_records,
        "figures": figures,
    }
