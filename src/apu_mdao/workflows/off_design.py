"""Off-design APU workflow: design-point anchoring, maps and flow matching."""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from typing import Any

import numpy as np
from gemseo import create_mda

from apu_mdao.disciplines.apu import (
    APUInlet,
    APUPerformance,
    CanteraCombustor,
    CanteraShaftBalance,
    CanteraTurbineMap,
    CentrifugalCompressorMap,
    CoreCompressor,
    ExhaustDuct,
    FlowBalance,
    GeneratorLoad,
    LoadCompressor,
)
from apu_mdao.thermo.atmosphere import isa_atmosphere
from apu_mdao.thermo.cantera_mixture import JetAMixture
from apu_mdao.workflows.on_design import build_on_design_mda_cantera

#: Tutorial-compatible off-design envelope cases:
#: (label, short, altitude_m, dT_isa, mach, m_bleed, P_elec)
DEFAULT_OFFDESIGN_CASES: list[tuple[str, str, float, float, float, float, float]] = [
    ("DP: Tierra ISA ECS + 90 kW", "DP ISA", 0.0, 0.0, 0.0, 1.0, 90.0e3),
    ("Tierra ISA No Bleed + 90 kW", "No Bleed", 0.0, 0.0, 0.0, 0.0, 90.0e3),
    ("Tierra ISA+35 C MES (1.3+40kW)", "MES +35 C", 0.0, 35.0, 0.0, 1.3, 40.0e3),
    ("Vuelo 6 km ISA M=0.5 (0.5+60kW)", "6 km M=0.5", 6000.0, 0.0, 0.5, 0.5, 60.0e3),
    ("Vuelo 9 km ISA M=0.7 (0.35+60kW)", "9 km M=0.7", 9000.0, 0.0, 0.7, 0.35, 60.0e3),
]


def verify_jacobians_off_design(
    cc: CentrifugalCompressorMap,
    turb: CanteraTurbineMap,
    fb: FlowBalance,
) -> dict[str, bool]:
    """Scale-separated jacobian verification for the off-design maps."""
    out: dict[str, bool] = {}
    # At the design point eta_c(n_c) is stationary (quadratic maximum), so the
    # centred finite difference of T/h/s w.r.t. N_rel is dominated by curvature
    # and CoolProp round-off.  Check the map at a nearby non-stationary
    # operating point instead; the analytic Jacobian is exact everywhere.
    map_operating = {
        "T_t2": np.array([288.15]),
        "P_t2": np.array([99805.125]),
        "N_rel": np.array([1.05]),
        "pi_c": np.array([5.8]),
    }
    out["CompressorMap"] = all(
        [
            cc.check_jacobian(
                input_names=["T_t2"], derr_approx="centered_differences",
                step=5e-2, threshold=1e-5, input_data=map_operating,
            ),
            cc.check_jacobian(
                input_names=["N_rel", "pi_c"], derr_approx="centered_differences",
                step=1e-4, threshold=1e-5, input_data=map_operating,
            ),
            cc.check_jacobian(
                input_names=["P_t2"], derr_approx="centered_differences",
                step=1.0, threshold=1e-5, input_data=map_operating,
            ),
        ]
    )
    out["TurbineMap"] = all(
        [
            turb.check_jacobian(
                input_names=["T_t4"], derr_approx="centered_differences",
                step=5e-2, threshold=1e-5,
            ),
            turb.check_jacobian(
                input_names=["m_4", "N_rel"], derr_approx="centered_differences",
                step=1e-4, threshold=1e-5,
            ),
            turb.check_jacobian(
                input_names=["f"], derr_approx="centered_differences",
                step=1e-5, threshold=1e-5,
            ),
            turb.check_jacobian(
                input_names=["P_t4", "P_t5"], derr_approx="centered_differences",
                step=1.0, threshold=1e-5,
            ),
        ]
    )
    out["FlowBalance"] = all(
        [
            fb.check_jacobian(
                input_names=["m_4", "m_4_map", "pi_b"],
                derr_approx="centered_differences", step=1e-4, threshold=1e-5,
            ),
            fb.check_jacobian(
                input_names=["P_t4", "P_t2"],
                derr_approx="centered_differences", step=1.0, threshold=1e-5,
            ),
        ]
    )
    return out


def compute_design_anchor(
    mix: JetAMixture | None = None,
    equilibrium: bool = True,
) -> dict[str, Any]:
    """Solve the Fase 3 design point and return anchor states for map sizing."""
    mix = mix or JetAMixture()
    mda_dp, _ = build_on_design_mda_cantera(mix=mix, equilibrium=equilibrium)
    dp_in = {
        "T_0": np.array([288.15]), "P_0": np.array([101325.0]),
        "M_0": np.array([0.0]), "m_core": np.array([2.0]),
        "m_bleed": np.array([1.0]), "P_elec": np.array([90.0e3]),
    }
    res_dp = mda_dp.execute(dp_in)
    return {"mix": mix, "mda_dp": mda_dp, "res_dp": res_dp, "dp_in": dp_in}


def build_off_design_mda(
    mix: JetAMixture,
    anchor: Mapping[str, Any],
    m_core_d: float = 2.0,
    pi_c_d: float = 6.0,
    eta_c_d: float = 0.82,
    eta_t_d: float = 0.86,
    equilibrium: bool = True,
) -> dict[str, Any]:
    """Instantiate maps from the design anchor and assemble the OD MDA chain."""
    res_dp = anchor["res_dp"]
    cc_map = CentrifugalCompressorMap(
        T_t2_d=float(res_dp["T_t2"].item()) if "T_t2" in res_dp else 288.15,
        P_t2_d=float(res_dp["P_t2"].item()) if "P_t2" in res_dp else 99805.125,
        m_core_d=m_core_d,
        pi_c_d=pi_c_d,
        eta_c_d=eta_c_d,
    )
    turb_map = CanteraTurbineMap(
        mix=mix,
        m_4_d=float(res_dp["m_4"].item()),
        P_t4_d=float(res_dp["P_t4"].item()),
        T_t4_d=float(res_dp["T_t4"].item()),
        P_t5_d=float(res_dp["P_t5"].item()) if "P_t5" in res_dp else 104458.8,
        eta_t_d=eta_t_d,
        equilibrium=equilibrium,
    )
    fb = FlowBalance()
    disciplines = [
        APUInlet(),
        LoadCompressor(),
        GeneratorLoad(),
        ExhaustDuct(),
        cc_map,
        CanteraCombustor(mix=mix, equilibrium=equilibrium),
        turb_map,
        fb,
        CanteraShaftBalance(mix=mix, equilibrium=equilibrium),
        APUPerformance(),
    ]
    mda_od = create_mda(
        "MDAChain",
        disciplines=disciplines,
        inner_mda_name="MDANewtonRaphson",
        tolerance=1e-9,
        max_mda_iter=40,
    )
    return {
        "mda_od": mda_od,
        "cc_map": cc_map,
        "turb_map": turb_map,
        "flow_balance": fb,
        "disciplines": disciplines,
        "anchor": anchor,
    }


def run_off_design_cases(
    mix: JetAMixture | None = None,
    cases: Iterable[tuple[str, str, float, float, float, float, float]] | None = None,
    m_core_d: float = 2.0,
    pi_c_d: float = 6.0,
    equilibrium: bool = True,
    include_mes_fase3_comparison: bool = True,
) -> dict[str, Any]:
    """Run the off-design envelope and optionally compare with fixed-flow Fase 3."""
    anchor = compute_design_anchor(mix=mix, equilibrium=equilibrium)
    mix = anchor["mix"]
    bundle = build_off_design_mda(
        mix, anchor, m_core_d=m_core_d, pi_c_d=pi_c_d, equilibrium=equilibrium
    )
    mda_od = bundle["mda_od"]
    res_dp = anchor["res_dp"]
    cases_list = list(cases or DEFAULT_OFFDESIGN_CASES)
    results: list[dict[str, float]] = []
    for nombre, corto, alt, dt, mach, mb, pe in cases_list:
        T_0, P_0 = isa_atmosphere(alt, dT_isa=dt)
        inp = {
            "T_0": np.array([T_0]),
            "P_0": np.array([P_0]),
            "M_0": np.array([mach]),
            "N_rel": np.array([1.0]),
            "m_bleed": np.array([mb]),
            "P_elec": np.array([pe]),
            "pi_c": np.array([pi_c_d]),
            "T_t4": np.array([float(res_dp["T_t4"].item())]),
        }
        r = mda_od.execute(inp)
        results.append(
            {
                "etiqueta": nombre,
                "corto": corto,
                "alt_m": alt,
                "dT_isa": dt,
                "mach": mach,
                "m_bleed": mb,
                "P_elec_kW": pe / 1e3,
                "n_c": float(r["n_c"].item()),
                "m_core": float(r["m_core"].item()),
                "m_c_corr_rel": float(r["m_c_corr_rel"].item()),
                "pi_c": float(r["pi_c"].item()),
                "beta_c": float(r["beta_c"].item()),
                "SM_pct": float(r["SM"].item()),
                "T_t4_C": float(r["T_t4"].item()) - 273.15,
                "EGT_C": float(r["T_t5"].item()) - 273.15,
                "mf_kgh": float(r["m_f"].item()) * 3600.0,
                "flow_err": float(r["flow_error_rel"].item()),
            }
        )

    comparison: dict[str, float] = {}
    if include_mes_fase3_comparison:
        T_mes, P_mes = isa_atmosphere(0.0, dT_isa=35.0)
        r_f3_mes = anchor["mda_dp"].execute({
            "T_0": np.array([T_mes]), "P_0": np.array([P_mes]), "M_0": np.array([0.0]),
            "m_core": np.array([m_core_d]), "m_bleed": np.array([1.3]),
            "P_elec": np.array([40.0e3]),
        })
        mes = next(r for r in results if abs(r["dT_isa"] - 35.0) < 1e-6) if any(
            abs(r["dT_isa"] - 35.0) < 1e-6 for r in results
        ) else results[min(2, len(results) - 1)]
        comparison = {
            "m_core_f3": m_core_d,
            "m_core_f4": mes["m_core"],
            "pi_c_f3": 6.0,
            "pi_c_f4": mes["pi_c"],
            "T_t4_f3_C": float(r_f3_mes["T_t4"].item()) - 273.15,
            "T_t4_f4_C": mes["T_t4_C"],
            "EGT_f3_C": float(r_f3_mes["T_t5"].item()) - 273.15,
            "EGT_f4_C": mes["EGT_C"],
            "mf_f3_kgh": float(r_f3_mes["m_f"].item()) * 3600.0,
            "mf_f4_kgh": mes["mf_kgh"],
        }

    return {
        "anchor": anchor,
        "bundle": bundle,
        "results": results,
        "comparison_f3_f4_mes": comparison,
    }


def mapping_arrays(cc_map: CentrifugalCompressorMap) -> dict[str, np.ndarray]:
    """Compute contour grids for plotting the compressor map."""
    n_grid = np.linspace(0.90, 1.10, 60)
    beta_grid = np.linspace(0.0, 1.0, 45)
    m_mat = np.zeros((len(n_grid), len(beta_grid)))
    pi_mat = np.zeros_like(m_mat)
    eta_mat = np.zeros_like(m_mat)
    for i, nc in enumerate(n_grid):
        for j, beta in enumerate(beta_grid):
            pi, mrel, eta, _ = cc_map.evaluate_map_point(nc, beta)
            m_mat[i, j] = mrel
            pi_mat[i, j] = pi
            eta_mat[i, j] = eta
    return {
        "n_grid": n_grid,
        "beta_grid": beta_grid,
        "m_corr_rel": m_mat,
        "pi_c": pi_mat,
        "eta_c": eta_mat,
    }
