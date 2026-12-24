#!/usr/bin/env python3
"""Generate reproducible plots and datasets for the Hugo documentation site.

Run from the repository root:

    PYTHONPATH=src .venv/bin/python scripts/generate_artifacts.py

All figures are written to ``docs/static/images`` and tabular/JSON artifacts to
``docs/static/data`` so Hugo serves them without any additional build step.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from apu_mdao.io.datasets import save_records  # noqa: E402
from apu_mdao.thermo.atmosphere import isa_atmosphere  # noqa: E402
from apu_mdao.thermo.cantera_mixture import JetAMixture  # noqa: E402
from apu_mdao.thermo.coolprop_gas import CoolPropMedium  # noqa: E402
from apu_mdao.workflows.multipoint_mdo import (  # noqa: E402
    APUMultipointDiscipline,
    run_multipoint_mdo,
)
from apu_mdao.workflows.off_design import (  # noqa: E402
    mapping_arrays,
    run_off_design_cases,
    verify_jacobians_off_design,
)
from apu_mdao.workflows.on_design import (  # noqa: E402
    build_on_design_mda_coolprop,
    build_on_design_mda_cantera,
    run_on_design_cases,
    save_n2_diagram,
    verify_jacobians_cantera,
    verify_jacobians_coolprop,
)
from apu_mdao.workflows.tradeoff import run_tradeoff_study  # noqa: E402

IMAGES = ROOT / "docs" / "static" / "images"
DATA = ROOT / "docs" / "static" / "data"


def _json_default(obj):
    if hasattr(obj, "item"):
        return obj.item()
    if hasattr(obj, "tolist"):
        return obj.tolist()
    return str(obj)


def _write_json(path: Path, payload) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(payload, indent=2, ensure_ascii=False, default=_json_default),
        encoding="utf-8",
    )


def _style() -> None:
    plt.rcParams.update(
        {
            "font.size": 10,
            "axes.grid": True,
            "grid.alpha": 0.25,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "figure.dpi": 130,
        }
    )


def plot_architecture(path: Path) -> None:
    _style()
    fig, ax = plt.subplots(figsize=(12, 6.2))
    ax.set_xlim(0, 12)
    ax.set_ylim(0, 6.4)
    ax.axis("off")

    def box(x, y, w, h, text, fc="#e8f1fb", ec="#1f77b4"):
        patch = FancyBboxPatch(
            (x, y), w, h, boxstyle="round,pad=0.04,rounding_size=0.12",
            linewidth=1.4, edgecolor=ec, facecolor=fc, zorder=2,
        )
        ax.add_patch(patch)
        ax.text(x + w / 2, y + h / 2, text, ha="center", va="center",
                fontsize=8.5, zorder=3)

    def arrow(x1, y1, x2, y2, color="#333333", style="-|>"):
        ax.add_patch(
            FancyArrowPatch(
                (x1, y1), (x2, y2), arrowstyle=style, mutation_scale=12,
                linewidth=1.3, color=color, zorder=1,
            )
        )

    box(0.2, 3.4, 1.25, 0.9, "APUInlet\n(0 -> t2)")
    box(1.75, 3.4, 1.35, 0.9, "Load\nCompressor\n(t2 -> tb / W_lc)")
    box(3.4, 3.4, 1.45, 0.9, "Core\nCompressor\n(t2 -> t3 / W_c)")
    box(5.15, 3.4, 1.45, 0.9, "Combustor\n(t3 -> t4 / m_f)")
    box(6.9, 3.4, 1.45, 0.9, "Turbine\n(t4 -> t5 / W_t)")
    box(8.65, 3.4, 1.35, 0.9, "Exhaust\nDuct\n(P_t5 -> P_0)")
    box(10.35, 3.4, 1.4, 0.9, "Optional\nEductor / Bleed\n(cooling, vent)")

    for x1, x2 in [(1.45, 1.75), (3.1, 3.4), (4.85, 5.15), (6.6, 6.9), (8.35, 8.65), (10.0, 10.35)]:
        arrow(x1, 3.85, x2, 3.85)

    box(3.35, 1.35, 1.55, 0.85, "GeneratorLoad\n+ W_acc\n(P_elec)")
    box(5.3, 1.35, 1.7, 0.85, "ShaftBalance\n(W_t = (W_c+W_lc+...)/eta_m)")
    box(7.35, 1.35, 1.65, 0.85, "APUPerformance\n(W_useful, SFC, eta_th)")
    box(3.55, 5.15, 2.2, 0.8, "Shaft: W_c + W_lc + W_gen + W_acc", fc="#fdf1e6", ec="#d62728")
    box(6.55, 5.15, 2.4, 0.8, "Turbo-machinery coupling: pi_c, T_t4", fc="#fdf1e6", ec="#d62728")
    box(1.75, 0.15, 2.7, 0.85, "Shared CoolingSystemModel\n(Q_heat, Q_rejected, W_cool_aux)", fc="#eaf7ea", ec="#2ca02c")
    box(6.9, 0.15, 3.3, 0.85, "Cantera equilibrium option\n(CanteraCombustor / Turbine / Shaft)", fc="#f5edf9", ec="#9467bd")

    arrow(4.1, 2.2, 4.1, 3.4, color="#d62728")
    arrow(6.15, 2.2, 6.15, 3.4, color="#d62728")
    arrow(6.15, 2.2, 7.35, 1.78, color="#2ca02c")
    arrow(2.45, 3.4, 2.45, 2.2, color="#2ca02c")
    arrow(3.1, 4.3, 3.3, 5.15, color="#555555")
    arrow(7.2, 4.3, 7.4, 5.15, color="#555555")

    ax.text(
        6.0, 6.15, "APU + optional subsystems architecture in GEMSEO",
        ha="center", va="center", fontsize=13, fontweight="bold",
    )
    ax.text(
        6.0, 0.52, "Turquoise/green = shared cooling & ventilation; purple = Cantera alternative path",
        ha="center", va="center", fontsize=8, color="#555555",
    )
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_ts_diagram(res: dict[str, np.ndarray], path: Path) -> dict[str, dict[str, float]]:
    _style()
    med = CoolPropMedium("Air")
    T0, P0 = isa_atmosphere(0.0)
    s_ref = med.s_TP(T0, P0)
    states = {
        "0": (float(res["T_0"].item()), float(res["P_0"].item())),
        "2": (float(res["T_t2"].item()), float(res["P_t2"].item())),
        "b": (float(res["T_tb"].item()), float(res["P_tb"].item())),
        "3": (float(res["T_t3"].item()), float(res["P_t3"].item())),
        "4": (float(res["T_t4"].item()), float(res["P_t4"].item())),
        "5": (float(res["T_t5"].item()), float(res["P_t5"].item())),
    }
    s_vals = {k: (med.s_TP(T, P) - s_ref) / 1e3 for k, (T, P) in states.items()}
    T_C = {k: T - 273.15 for k, (T, P) in states.items()}

    paths = [
        (["0", "2"], "#7f7f7f", "--", "Intake 0→2"),
        (["2", "b"], "#2ca02c", "-", "Load compressor 2→b"),
        (["2", "3"], "#1f77b4", "-", "Core compressor 2→3"),
        (["3", "4"], "#d62728", "-", "Combustor 3→4"),
        (["4", "5"], "#ff7f0e", "-", "Turbine 4→5"),
        (["5", "0"], "#8c564b", ":", "Exhaust 5→0"),
    ]
    fig, ax = plt.subplots(figsize=(8.0, 5.0))
    for keys, color, ls, label in paths:
        ax.plot(
            [s_vals[k] for k in keys],
            [T_C[k] for k in keys],
            color=color, linestyle=ls, linewidth=2.0, marker="o",
            markersize=4, label=label,
        )
    for k in states:
        ax.annotate(
            f" {k}", (s_vals[k], T_C[k]), xytext=(5, 4),
            textcoords="offset points", fontsize=9, fontweight="bold",
        )
    ax.set_xlabel("Entropy relative to ambient  s - s₀  [kJ/(kg K)]")
    ax.set_ylabel("Temperature  [°C]")
    ax.set_title("On-design T-s diagram (ECS nominal, ISA sea level)")
    ax.legend(fontsize=8, loc="upper left")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return {
        k: {"T_K": T, "P_Pa": P, "s_rel_kJ_kgK": s_vals[k], "T_C": T_C[k]}
        for k, (T, P) in states.items()
    }


def plot_compressor_map(bundle: dict, od_results: list[dict], path: Path) -> None:
    _style()
    arrs = mapping_arrays(bundle["cc_map"])
    beta = arrs["beta_grid"]
    n_grid = arrs["n_grid"]
    fig, ax = plt.subplots(figsize=(9.0, 5.2))
    cf = ax.contourf(beta, n_grid, arrs["eta_c"] * 100.0, levels=14, cmap="viridis")
    cb = fig.colorbar(cf, ax=ax)
    cb.set_label("Isentropic efficiency  η_c  [%]")
    cs = ax.contour(
        beta, n_grid, arrs["pi_c"], levels=[4.0, 5.0, 6.0, 7.0, 8.0],
        colors="white", linewidths=0.9, alpha=0.9,
    )
    ax.clabel(cs, fontsize=7, fmt="%.0f")
    ax.scatter(
        [r["beta_c"] for r in od_results],
        [r["n_c"] for r in od_results],
        c="#d62728", s=55, edgecolor="white", zorder=5, label="Misión off-design",
    )
    for r in od_results:
        ax.annotate(
            r["corto"], (r["beta_c"], r["n_c"]), xytext=(6, 4),
            textcoords="offset points", fontsize=8, color="white",
            bbox=dict(boxstyle="round,pad=0.15", fc="#333333", alpha=0.65),
        )
    ax.set_xlabel("β (posición de admisión / carga)")
    ax.set_ylabel("Velocidad relativa  N_rel")
    ax.set_title("Mapa del compresor de núcleo y puntos de misión")
    ax.legend(fontsize=8, loc="lower right")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_offdesign_envelope(results: list[dict], path: Path) -> None:
    _style()
    labels = [r["corto"] for r in results]
    x = np.arange(len(labels))
    fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.2))
    axes[0].bar(x, [r["T_t4_C"] for r in results], color="#d62728", alpha=0.85)
    axes[0].set_title("T_t4  [°C]")
    axes[1].bar(x, [r["EGT_C"] for r in results], color="#ff7f0e", alpha=0.85)
    axes[1].set_title("EGT = T_t5  [°C]")
    axes[2].bar(x, [r["mf_kgh"] for r in results], color="#1f77b4", alpha=0.85)
    axes[2].set_title("Combustible  [kg/h]")
    for ax in axes:
        ax.set_xticks(x)
        ax.set_xticklabels(labels, rotation=25, ha="right", fontsize=8)
    fig.suptitle("Envolvente off-design de la APU (anclaje Fase 3)")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_mdo_grid_and_history(mdo_out: dict, grid: dict, path_grid: Path, path_hist: Path) -> None:
    _style()
    pi_vals = np.array(grid["pi_vals"])
    mc_vals = np.array(grid["mc_vals"])
    mf = np.array(grid["mf_grid"])
    g_t3 = np.array(grid["g_Tt3_grid"])
    g_egt = np.array(grid["g_EGT_grid"])
    g_sm = np.array(grid["g_SM_grid"])

    fig, ax = plt.subplots(figsize=(8.4, 5.2))
    X, Y = np.meshgrid(pi_vals, mc_vals)
    cf = ax.contourf(X, Y, mf, levels=12, cmap="viridis")
    fig.colorbar(cf, ax=ax).set_label("Combustible de misión ponderado  [kg/h]")
    cs = ax.contour(X, Y, mf, levels=8, colors="white", linewidths=0.8)
    ax.clabel(cs, fontsize=7, fmt="%.1f")
    feasible = (g_t3 <= 0) & (g_egt <= 0) & (g_sm <= 0)
    ax.contour(X, Y, feasible.astype(float), levels=[0.5], colors="#ffd166", linewidths=1.8)
    infeasible_pts = ~feasible
    ax.scatter(
        X[infeasible_pts], Y[infeasible_pts], marker="x", color="#ff4d4d",
        s=40, label="Infactible",
    )
    opt = mdo_out["optimum"]
    ax.scatter(
        [opt["pi_c_d"]], [opt["m_core_d"]], marker="*", color="#ffd166",
        edgecolor="black", s=220, zorder=6,
        label=f"Óptimo ({opt['pi_c_d']:.2f}, {opt['m_core_d']:.2f})",
    )
    ax.set_xlabel("π_c de diseño")
    ax.set_ylabel("m_core de diseño  [kg/s]")
    ax.set_title("Espacio de diseño MDO: combustible de misión")
    ax.legend(fontsize=8, loc="best")
    fig.tight_layout()
    fig.savefig(path_grid, dpi=150)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(7.8, 4.6))
    hist = np.arange(1, len(mdo_out["pi_history"]) + 1)
    ax.plot(hist, mdo_out["pi_history"], marker="o", label="π_c", color="#1f77b4")
    ax.plot(hist, mdo_out["mc_history"], marker="s", label="m_core", color="#2ca02c")
    ax.set_xlabel("Iteración SLSQP")
    ax.set_ylabel("Variable de diseño")
    ax.set_title("Convergencia MDO multipunto")
    ax.legend()
    ax2 = ax.twinx()
    obj_hist = mdo_out.get("objective_history", [])
    if obj_hist:
        ax2.plot(hist[: len(obj_hist)], obj_hist, marker="^", color="#d62728",
                 linestyle="--", label="mf_mission")
        ax2.set_ylabel("mf_mission  [kg/h]")
        ax2.grid(False)
    fig.tight_layout()
    fig.savefig(path_hist, dpi=150)
    plt.close(fig)


def main() -> None:
    _style()
    IMAGES.mkdir(parents=True, exist_ok=True)
    DATA.mkdir(parents=True, exist_ok=True)

    print("[1/7] Architecture diagram")
    plot_architecture(IMAGES / "architecture.png")

    print("[2/7] On-design MDA, N2, T-s and jacobians")
    mda_cp = build_on_design_mda_coolprop()
    on_cases = run_on_design_cases(mda_cp)
    save_records(on_cases, DATA / "on_design_cases.json")
    save_records(on_cases, DATA / "on_design_cases.csv")
    save_n2_diagram(mda_cp, str(IMAGES / "n2_on_design.png"))
    res_ecs = mda_cp.execute(
        {
            "T_0": np.array([288.15]),
            "P_0": np.array([101325.0]),
            "M_0": np.array([0.0]),
            "m_core": np.array([2.0]),
            "m_bleed": np.array([1.0]),
            "P_elec": np.array([90.0e3]),
        }
    )
    ts_states = plot_ts_diagram(res_ecs, IMAGES / "ts_on_design.png")
    jac_cp = verify_jacobians_coolprop()

    mda_can, _ = build_on_design_mda_cantera(mix=JetAMixture())
    can_res = mda_can.execute(
        {
            "T_0": np.array([288.15]),
            "P_0": np.array([101325.0]),
            "M_0": np.array([0.0]),
            "m_core": np.array([2.0]),
            "m_bleed": np.array([1.0]),
            "P_elec": np.array([90.0e3]),
        }
    )
    by_name = {d.name: d for d in mda_can.disciplines}
    jac_can = verify_jacobians_cantera(
        by_name["CanteraCombustor"],
        by_name["CanteraTurbine"],
        by_name["CanteraShaftBalance"],
    )
    _write_json(
        DATA / "jacobian_checks.json",
        {"coolprop": jac_cp, "cantera": jac_can},
    )
    _write_json(
        DATA / "design_anchor.json",
        {
            "ts_states": ts_states,
            "cantera_ecs": {
                "T_t4_K": float(can_res["T_t4"].item()),
                "T_t5_K": float(can_res["T_t5"].item()),
                "m_f_kgs": float(can_res["m_f"].item()),
            },
        },
    )

    print("[3/7] Off-design envelope, N2, map and jacobians")
    od = run_off_design_cases(include_mes_fase3_comparison=True)
    bundle = od["bundle"]
    save_records(od["results"], DATA / "off_design_envelope.json")
    save_records(od["results"], DATA / "off_design_envelope.csv")
    save_records([od["comparison_f3_f4_mes"]], DATA / "off_design_phase3_phase4.json")
    save_n2_diagram(bundle["mda_od"], str(IMAGES / "n2_off_design.png"))
    plot_compressor_map(bundle, od["results"], IMAGES / "compressor_map.png")
    plot_offdesign_envelope(od["results"], IMAGES / "offdesign_envelope.png")
    jac_od = verify_jacobians_off_design(
        bundle["cc_map"], bundle["turb_map"], bundle["flow_balance"]
    )
    payload = json.loads((DATA / "jacobian_checks.json").read_text(encoding="utf-8"))
    payload["off_design"] = jac_od
    _write_json(DATA / "jacobian_checks.json", payload)

    print("[4/7] Trade-off study (APU vs rotary) with sweeps and data export")
    tradeoff = run_tradeoff_study(
        plot_dir=IMAGES / "tradeoff",
        data_dir=DATA / "tradeoff",
        include_sweeps=True,
        include_eductor_variants=True,
    )

    print("[5/7] Multipoint MDO optimisation")
    mdo_out = run_multipoint_mdo(max_iter=12, x0=(6.2, 2.3))
    _write_json(
        DATA / "mdo_summary.json",
        {
            "optimum": mdo_out["optimum"],
            "feasible": mdo_out["feasible"],
            "base_vals": mdo_out["base_vals"],
            "opt_vals": mdo_out["opt_vals"],
            "pi_history": mdo_out["pi_history"],
            "mc_history": mdo_out["mc_history"],
            "objective_history": mdo_out.get("objective_history", []),
            "n_evaluations": mdo_out["n_evaluations"],
        },
    )

    print("[6/7] Coarse MDO design-space grid")
    mp = APUMultipointDiscipline(mix=JetAMixture())
    pi_vals = np.linspace(5.0, 8.0, 5).tolist()
    mc_vals = np.linspace(1.8, 2.6, 4).tolist()
    mf_grid = np.zeros((len(mc_vals), len(pi_vals)))
    g_t3_grid = np.zeros_like(mf_grid)
    g_egt_grid = np.zeros_like(mf_grid)
    g_sm_grid = np.zeros_like(mf_grid)
    for i, mc in enumerate(mc_vals):
        for j, pi in enumerate(pi_vals):
            vals = mp._eval_multipoint(pi_c_d=pi, m_core_d=mc)
            mf_grid[i, j] = vals["mf_mission_kgh"]
            g_t3_grid[i, j] = vals["g_Tt3"]
            g_egt_grid[i, j] = vals["g_EGT"]
            g_sm_grid[i, j] = vals["g_SM"]
            print(f"    grid ({pi:.2f}, {mc:.2f}) -> {vals['mf_mission_kgh']:.2f}")
    grid = {
        "pi_vals": pi_vals,
        "mc_vals": mc_vals,
        "mf_grid": mf_grid.tolist(),
        "g_Tt3_grid": g_t3_grid.tolist(),
        "g_EGT_grid": g_egt_grid.tolist(),
        "g_SM_grid": g_sm_grid.tolist(),
    }
    _write_json(DATA / "mdo_design_grid.json", grid)
    plot_mdo_grid_and_history(
        mdo_out,
        grid,
        IMAGES / "mdo_design_space.png",
        IMAGES / "mdo_history.png",
    )

    print("[7/7] Summary manifest")
    manifest = {
        "on_design_cases": len(on_cases),
        "off_design_cases": len(od["results"]),
        "tradeoff_figures": tradeoff["figures"],
        "mdo_optimum": mdo_out["optimum"],
        "images": sorted(p.name for p in IMAGES.rglob("*.png")),
    }
    _write_json(DATA / "artifact_manifest.json", manifest)
    print("Done. Artifacts written to", IMAGES, "and", DATA)


if __name__ == "__main__":
    main()
