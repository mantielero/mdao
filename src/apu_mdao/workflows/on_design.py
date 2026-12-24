"""On-design APU MDA workflows and Jacobian verification."""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from typing import Any

import numpy as np
from gemseo import create_mda, generate_n2_plot

from apu_mdao.disciplines.apu import (
    APUInlet,
    APUPerformance,
    CanteraCombustor,
    CanteraShaftBalance,
    CanteraTurbine,
    Combustor,
    CoreCompressor,
    ExhaustDuct,
    GeneratorLoad,
    LoadCompressor,
    ShaftBalance,
    Turbine,
)
from apu_mdao.thermo.cantera_mixture import JetAMixture

DEFAULT_ON_DESIGN_CASES: list[tuple[str, dict[str, float]]] = [
    (
        "Tierra ISA - Solo electrico (No Bleed)",
        {"T_0": 288.15, "P_0": 101325.0, "M_0": 0.0,
         "m_core": 2.0, "m_bleed": 0.0, "P_elec": 90.0e3},
    ),
    (
        "Tierra ISA - ECS nominal + 90 kW",
        {"T_0": 288.15, "P_0": 101325.0, "M_0": 0.0,
         "m_core": 2.0, "m_bleed": 1.0, "P_elec": 90.0e3},
    ),
    (
        "Tierra ISA+35 C - MES (1.3 kg/s + 40 kW)",
        {"T_0": 323.15, "P_0": 101325.0, "M_0": 0.0,
         "m_core": 2.0, "m_bleed": 1.3, "P_elec": 40.0e3},
    ),
]

# Scale-separated check groups: small steps are only safe for O(1) variables;
# CoolProp real-gas noise requires ~0.05 K for temperature sensitivities.
JACOBIAN_CHECK_GROUPS: list[dict[str, Any]] = [
    {"input_names": ["T_t4"], "step": 5e-2, "threshold": 1e-5},
    {"input_names": ["m_4", "eta_t"], "step": 1e-4, "threshold": 1e-5},
    {"input_names": ["P_t4", "P_t5"], "step": 1.0, "threshold": 1e-5},
]


def _check_groups(discipline: Any, groups: Iterable[Mapping[str, Any]]) -> bool:
    results = []
    for group in groups:
        kwargs = dict(group)
        kwargs.setdefault("derr_approx", "centered_differences")
        results.append(bool(discipline.check_jacobian(**kwargs)))
    return all(results)


def verify_jacobians_coolprop(
    comb: Combustor | None = None,
    turb: Turbine | None = None,
    shaft: ShaftBalance | None = None,
    load_compressor: LoadCompressor | None = None,
    core_compressor: CoreCompressor | None = None,
) -> dict[str, bool]:
    """Run scale-separated ``check_jacobian`` for CoolProp disciplines."""
    comb = comb or Combustor()
    turb = turb or Turbine()
    shaft = shaft or ShaftBalance()
    lc = load_compressor or LoadCompressor()
    cc = core_compressor or CoreCompressor()
    out: dict[str, bool] = {}

    out["Combustor"] = all(
        [
            _check_groups(comb, [
                {"input_names": ["T_t3", "T_t4"], "step": 5e-2, "threshold": 1e-5},
                {"input_names": ["m_core", "pi_b", "eta_b"], "step": 1e-4, "threshold": 1e-5},
                {"input_names": ["P_t3"], "step": 1.0, "threshold": 1e-5},
                {"input_names": ["LHV"], "step": 100.0, "threshold": 1e-5},
            ])
        ]
    )
    out["Turbine"] = _check_groups(
        turb,
        [
            {"input_names": ["T_t4"], "step": 5e-2, "threshold": 1e-5},
            {"input_names": ["m_4", "eta_t"], "step": 1e-4, "threshold": 1e-5},
            {"input_names": ["P_t4", "P_t5"], "step": 1.0, "threshold": 1e-5},
        ],
    )
    out["ShaftBalance"] = _check_groups(
        shaft,
        [
            {"input_names": ["eta_m", "m_4"], "step": 1e-4, "threshold": 1e-5},
            {"input_names": ["W_c", "W_lc", "W_gen", "W_acc", "h_t5", "P_t4", "W_t"],
             "step": 1.0, "threshold": 1e-5},
        ],
    )
    lc_groups = [
        {"input_names": ["T_t2"], "step": 5e-2, "threshold": 1e-5},
        {"input_names": ["m_bleed", "pi_lc", "eta_lc"], "step": 1e-4, "threshold": 1e-5},
        {"input_names": ["P_t2"], "step": 1.0, "threshold": 1e-5},
    ]
    if getattr(lc, "enable_igv", False):
        lc_groups.append({"input_names": ["igv_deg"], "step": 1e-3, "threshold": 1e-4})
    out["LoadCompressor"] = _check_groups(lc, lc_groups)
    cc_groups = [
        {"input_names": ["T_t2"], "step": 5e-2, "threshold": 1e-5},
        {"input_names": ["m_core", "pi_c", "eta_c"], "step": 1e-4, "threshold": 1e-5},
        {"input_names": ["P_t2"], "step": 1.0, "threshold": 1e-5},
    ]
    out["CoreCompressor"] = _check_groups(cc, cc_groups)
    return out


def verify_jacobians_cantera(
    comb: CanteraCombustor,
    turb: CanteraTurbine,
    shaft: CanteraShaftBalance,
) -> dict[str, bool]:
    """Scale-separated ``check_jacobian`` for Cantera disciplines."""
    out: dict[str, bool] = {}
    out["CanteraCombustor"] = _check_groups(
        comb,
        [
            {"input_names": ["T_t3", "T_t4"], "step": 5e-2, "threshold": 1e-5},
            {"input_names": ["m_core", "eta_b"], "step": 1e-4, "threshold": 1e-5},
            # Cantera's equilibrium solver needs a slightly larger pressure-
            # ratio step for the tiny equilibrium h(P) sensitivity.
            {"input_names": ["pi_b"], "step": 1e-3, "threshold": 1e-5},
            {"input_names": ["P_t3"], "step": 1.0, "threshold": 1e-5},
            {"input_names": ["LHV"], "step": 100.0, "threshold": 1e-5},
        ],
    )
    out["CanteraTurbine"] = _check_groups(
        turb,
        [
            {"input_names": ["T_t4"], "step": 5e-2, "threshold": 1e-5},
            {"input_names": ["m_4", "eta_t"], "step": 1e-4, "threshold": 1e-5},
            {"input_names": ["f"], "step": 1e-5, "threshold": 1e-5},
            {"input_names": ["P_t4", "P_t5"], "step": 1.0, "threshold": 1e-5},
        ],
    )
    out["CanteraShaftBalance"] = _check_groups(
        shaft,
        [
            {"input_names": ["eta_m", "m_4"], "step": 1e-4, "threshold": 1e-5},
            {"input_names": ["f"], "step": 1e-5, "threshold": 1e-5},
            {"input_names": ["W_c", "W_lc", "W_gen", "W_acc", "h_t5", "P_t4", "W_t"],
             "step": 1.0, "threshold": 1e-5},
        ],
    )
    return out


def build_on_design_mda_coolprop(pi_exh: float = 0.97) -> Any:
    """Build the Fase 2 CoolProp on-design MDA chain (same topology as tutorial)."""
    disciplines = [
        APUInlet(),
        LoadCompressor(),
        CoreCompressor(),
        GeneratorLoad(),
        ExhaustDuct(pi_exh=pi_exh),
        Combustor(),
        Turbine(),
        ShaftBalance(),
        APUPerformance(),
    ]
    return create_mda(
        "MDAChain",
        disciplines=disciplines,
        inner_mda_name="MDANewtonRaphson",
        tolerance=1e-9,
        max_mda_iter=30,
    )


def build_on_design_mda_cantera(
    mix: JetAMixture | None = None,
    equilibrium: bool = True,
) -> tuple[Any, JetAMixture]:
    """Build the Fase 3 Cantera on-design MDA chain."""
    mix = mix or JetAMixture()
    comb = CanteraCombustor(mix=mix, equilibrium=equilibrium)
    turb = CanteraTurbine(mix=mix, equilibrium=equilibrium)
    shaft = CanteraShaftBalance(mix=mix, equilibrium=equilibrium)
    disciplines = [
        APUInlet(),
        LoadCompressor(),
        CoreCompressor(),
        GeneratorLoad(),
        ExhaustDuct(),
        comb,
        turb,
        shaft,
        APUPerformance(),
    ]
    mda = create_mda(
        "MDAChain",
        disciplines=disciplines,
        inner_mda_name="MDANewtonRaphson",
        tolerance=1e-9,
        max_mda_iter=30,
    )
    return mda, mix


# Backwards-friendly alias matching the tutorial naming
def construir_mda_apu() -> Any:
    return build_on_design_mda_coolprop()


def construir_mda_apu_cantera(
    mix: JetAMixture, equilibrium: bool = True
) -> tuple[Any, Any, Any, Any]:
    mda, mix_out = build_on_design_mda_cantera(mix=mix, equilibrium=equilibrium)
    by_name = {sm.name: sm for sm in mda.disciplines} if hasattr(mda, "disciplines") else {}
    comb = by_name.get("CanteraCombustor")
    turb = by_name.get("CanteraTurbine")
    shaft = by_name.get("CanteraShaftBalance")
    return mda, comb, turb, shaft


def run_on_design_cases(
    mda: Any,
    cases: Iterable[tuple[str, Mapping[str, float]]] | None = None,
) -> list[dict[str, float]]:
    """Execute design cases and return SI + reporting records."""
    cases = list(cases or DEFAULT_ON_DESIGN_CASES)
    records: list[dict[str, float]] = []
    for label, params in cases:
        inp = {k: np.array([v], dtype=float) for k, v in params.items()}
        res = mda.execute(inp)
        m_f = float(res["m_f"].item())
        W_useful = float(res["W_useful"].item()) if "W_useful" in res else float(res["P_elec"].item())
        rec = {
            "case": label,
            "T_t4_C": float(res["T_t4"].item()) - 273.15,
            "EGT_C": float(res["T_t5"].item()) - 273.15,
            "T_t3_C": float(res["T_t3"].item()) - 273.15,
            "mf_kgh": m_f * 3600.0,
            "W_t_kW": float(res["W_t"].item()) / 1e3,
            "W_useful_kW": W_useful / 1e3,
            "SFC_kgh_per_kwe": (
                m_f * 3600.0 / (W_useful / 1e3) if W_useful > 0 else float("nan")
            ),
            "eta_th_pct": (
                float(res["eta_th_useful"].item()) * 100.0
                if "eta_th_useful" in res else float("nan")
            ),
            "shaft_residual_W": float(res["shaft_residual"].item()),
        }
        records.append(rec)
    return records


def save_n2_diagram(mda: Any, path: str, show: bool = False) -> None:
    """Write a GEMSEO N2 diagram using the disciplines of an MDA chain."""
    disciplines = getattr(mda, "disciplines", None)
    if disciplines is None:
        # MDAChain may expose root_mda / disciplines depending on GEMSEO version
        disciplines = getattr(getattr(mda, "mda", None), "disciplines", None)
    if disciplines:
        generate_n2_plot(list(disciplines), file_path=path, save=True, show=show)
