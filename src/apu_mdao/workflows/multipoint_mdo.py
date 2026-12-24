"""Multipoint MDO workflow for the APU (mission-weighted fuel minimization)."""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from typing import Any

import numpy as np
from gemseo import create_design_space, create_mda, create_scenario
from gemseo.core.discipline import Discipline

from apu_mdao.disciplines.apu import (
    APUInlet,
    APUPerformance,
    CanteraCombustor,
    CanteraShaftBalance,
    CanteraTurbine,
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

#: Mission points shared with the original Fase 5 prototype (weights sum to 1.0)
MISSION_POINTS: dict[str, dict[str, float]] = {
    "dp": {
        "alt": 0.0, "dT": 0.0, "mach": 0.0,
        "m_bleed": 1.0, "P_elec": 90.0e3, "weight": 0.35,
    },
    "no_bleed": {
        "alt": 0.0, "dT": 0.0, "mach": 0.0,
        "m_bleed": 0.0, "P_elec": 90.0e3, "weight": 0.35,
    },
    "mes": {
        "alt": 0.0, "dT": 35.0, "mach": 0.0,
        "m_bleed": 1.3, "P_elec": 40.0e3, "weight": 0.10,
    },
    "alt6": {
        "alt": 6000.0, "dT": 0.0, "mach": 0.5,
        "m_bleed": 0.5, "P_elec": 60.0e3, "weight": 0.20,
    },
}


class APUMultipointDiscipline(Discipline):
    """Evaluate DP + 3 off-design points in GEMSEO/Cantera for each design pair."""

    _INPUTS = ("pi_c_d", "m_core_d")
    _OUTPUTS = (
        "mf_mission_kgh",
        "mf_dp_kgh",
        "mf_no_bleed_kgh",
        "mf_mes_kgh",
        "mf_alt6_kgh",
        "T_t3_mes_C",
        "T_t4_dp_C",
        "T_t4_mes_C",
        "EGT_dp_C",
        "EGT_mes_C",
        "SM_mes_pct",
        "SM_min_pct",
        "g_Tt3",
        "g_EGT",
        "g_SM",
    )

    def __init__(
        self,
        mix: JetAMixture,
        T_t3_max_C: float = 325.0,
        EGT_max_C: float = 600.0,
        SM_min_req_pct: float = 10.0,
        W_acc: float = 12.0e3,
        eta_m: float = 0.98,
        mission_points: Mapping[str, Mapping[str, float]] | None = None,
        name: str = "APUMultipointDiscipline",
    ) -> None:
        super().__init__(name=name)
        self.mix = mix
        self.T_t3_max_C = T_t3_max_C
        self.EGT_max_C = EGT_max_C
        self.SM_min_req_pct = SM_min_req_pct
        self.W_acc = W_acc
        self.eta_m = eta_m
        self.mission_points = dict(mission_points or MISSION_POINTS)

        self.io.input_grammar.update_from_names(self._INPUTS)
        self.io.output_grammar.update_from_names(self._OUTPUTS)
        self.io.input_grammar.defaults.update(
            {
                "pi_c_d": np.array([6.0]),
                "m_core_d": np.array([2.0]),
            }
        )

        inlet = APUInlet()
        lc = LoadCompressor()
        gen = GeneratorLoad()
        exh = ExhaustDuct()
        self.boundary_conds: dict[str, dict[str, float]] = {}
        for key, pt in self.mission_points.items():
            T_0, P_0 = isa_atmosphere(pt["alt"], dT_isa=pt["dT"])
            r_in = inlet.execute(
                {
                    "T_0": np.array([T_0]),
                    "P_0": np.array([P_0]),
                    "M_0": np.array([pt["mach"]]),
                }
            )
            r_lc = lc.execute(
                {
                    "T_t2": r_in["T_t2"],
                    "P_t2": r_in["P_t2"],
                    "m_bleed": np.array([pt["m_bleed"]]),
                }
            )
            r_gen = gen.execute({"P_elec": np.array([pt["P_elec"]])})
            r_exh = exh.execute({"P_0": np.array([P_0])})
            self.boundary_conds[key] = {
                "T_t2": float(r_in["T_t2"].item()),
                "P_t2": float(r_in["P_t2"].item()),
                "P_t5": float(r_exh["P_t5"].item()),
                "W_lc": float(r_lc["W_lc"].item()),
                "W_gen": float(r_gen["W_gen"].item()),
                "weight": float(pt["weight"]),
            }

        self._mda_dp = create_mda(
            "MDAChain",
            disciplines=[
                CoreCompressor(),
                CanteraCombustor(mix=self.mix, equilibrium=True),
                CanteraTurbine(mix=self.mix, equilibrium=True),
                CanteraShaftBalance(mix=self.mix, equilibrium=True),
            ],
            inner_mda_name="MDANewtonRaphson",
            tolerance=1e-10,
            max_mda_iter=40,
        )

    def _eval_multipoint(self, pi_c_d: float, m_core_d: float) -> dict[str, float]:
        dp_bc = self.boundary_conds["dp"]
        r_dp = self._mda_dp.execute(
            {
                "T_t2": np.array([dp_bc["T_t2"]]),
                "P_t2": np.array([dp_bc["P_t2"]]),
                "P_t5": np.array([dp_bc["P_t5"]]),
                "W_lc": np.array([dp_bc["W_lc"]]),
                "W_gen": np.array([dp_bc["W_gen"]]),
                "W_acc": np.array([self.W_acc]),
                "eta_m": np.array([self.eta_m]),
                "m_core": np.array([m_core_d]),
                "pi_c": np.array([pi_c_d]),
                "T_t4": np.array([1080.0]),
            }
        )
        m_4_d = float(r_dp["m_4"].item())
        P_t4_d = float(r_dp["P_t4"].item())
        T_t4_d = float(r_dp["T_t4"].item())
        P_t5_d = dp_bc["P_t5"]
        mf_dp_kgh = float(r_dp["m_f"].item()) * 3600.0
        EGT_dp_C = float(r_dp["T_t5"].item()) - 273.15

        od_results: dict[str, dict[str, float]] = {}
        sm_values = [
            100.0 * (
                ((1.0 + 1.18 * (pi_c_d - 1.0)) / pi_c_d) * (0.975 / 0.90) - 1.0
            )
        ]
        for key in ("no_bleed", "mes", "alt6"):
            bc = self.boundary_conds[key]
            cc_map = CentrifugalCompressorMap(
                T_t2_d=dp_bc["T_t2"],
                P_t2_d=dp_bc["P_t2"],
                m_core_d=m_core_d,
                pi_c_d=pi_c_d,
                eta_c_d=0.82,
            )
            turb_map = CanteraTurbineMap(
                mix=self.mix,
                m_4_d=m_4_d,
                P_t4_d=P_t4_d,
                T_t4_d=T_t4_d,
                P_t5_d=P_t5_d,
                eta_t_d=0.86,
                equilibrium=True,
            )
            mda_od = create_mda(
                "MDAChain",
                disciplines=[
                    cc_map,
                    CanteraCombustor(mix=self.mix, equilibrium=True),
                    turb_map,
                    FlowBalance(),
                    CanteraShaftBalance(mix=self.mix, equilibrium=True),
                ],
                inner_mda_name="MDANewtonRaphson",
                tolerance=1e-10,
                max_mda_iter=40,
            )
            r_od = mda_od.execute(
                {
                    "T_t2": np.array([bc["T_t2"]]),
                    "P_t2": np.array([bc["P_t2"]]),
                    "P_t5": np.array([bc["P_t5"]]),
                    "W_lc": np.array([bc["W_lc"]]),
                    "W_gen": np.array([bc["W_gen"]]),
                    "W_acc": np.array([self.W_acc]),
                    "eta_m": np.array([self.eta_m]),
                    "N_rel": np.array([1.0]),
                    "pi_c": np.array([pi_c_d]),
                    "T_t4": np.array([T_t4_d]),
                }
            )
            sm_od = float(r_od["SM"].item())
            sm_values.append(sm_od)
            od_results[key] = {
                "mf_kgh": float(r_od["m_f"].item()) * 3600.0,
                "T_t3_C": float(r_od["T_t3"].item()) - 273.15,
                "T_t4_C": float(r_od["T_t4"].item()) - 273.15,
                "EGT_C": float(r_od["T_t5"].item()) - 273.15,
                "SM_pct": sm_od,
            }

        mf_mission_kgh = (
            dp_bc["weight"] * mf_dp_kgh
            + self.boundary_conds["no_bleed"]["weight"] * od_results["no_bleed"]["mf_kgh"]
            + self.boundary_conds["mes"]["weight"] * od_results["mes"]["mf_kgh"]
            + self.boundary_conds["alt6"]["weight"] * od_results["alt6"]["mf_kgh"]
        )
        T_t3_mes_C = od_results["mes"]["T_t3_C"]
        EGT_mes_C = od_results["mes"]["EGT_C"]
        SM_min_pct = min(sm_values)
        g_Tt3 = (T_t3_mes_C - self.T_t3_max_C) / 100.0
        g_EGT = (EGT_mes_C - self.EGT_max_C) / 100.0
        g_SM = (self.SM_min_req_pct - SM_min_pct) / 10.0
        return {
            "mf_mission_kgh": mf_mission_kgh,
            "mf_dp_kgh": mf_dp_kgh,
            "mf_no_bleed_kgh": od_results["no_bleed"]["mf_kgh"],
            "mf_mes_kgh": od_results["mes"]["mf_kgh"],
            "mf_alt6_kgh": od_results["alt6"]["mf_kgh"],
            "T_t3_mes_C": T_t3_mes_C,
            "T_t4_dp_C": T_t4_d - 273.15,
            "T_t4_mes_C": od_results["mes"]["T_t4_C"],
            "EGT_dp_C": EGT_dp_C,
            "EGT_mes_C": EGT_mes_C,
            "SM_mes_pct": od_results["mes"]["SM_pct"],
            "SM_min_pct": SM_min_pct,
            "g_Tt3": g_Tt3,
            "g_EGT": g_EGT,
            "g_SM": g_SM,
        }

    def _run(self, input_data: Mapping[str, Any]) -> dict[str, np.ndarray]:
        pi_c_d = input_data["pi_c_d"].item()
        m_core_d = input_data["m_core_d"].item()
        vals = self._eval_multipoint(float(pi_c_d), float(m_core_d))
        return {k: np.array([v]) for k, v in vals.items()}

    def _compute_jacobian(
        self,
        input_names: Iterable[str] = (),
        output_names: Iterable[str] = (),
    ) -> None:
        pi_c_d = self.io.data["pi_c_d"].item()
        m_core_d = self.io.data["m_core_d"].item()
        steps = {"pi_c_d": 5e-3, "m_core_d": 5e-3}
        req_outputs = set(output_names) if output_names else set(self._OUTPUTS)
        req_inputs = set(input_names) if input_names else set(self._INPUTS)
        self._init_jacobian(input_names, output_names)
        for in_name in req_inputs:
            h = steps[in_name]
            if in_name == "pi_c_d":
                out_p = self._eval_multipoint(pi_c_d + h, m_core_d)
                out_m = self._eval_multipoint(pi_c_d - h, m_core_d)
            else:
                out_p = self._eval_multipoint(pi_c_d, m_core_d + h)
                out_m = self._eval_multipoint(pi_c_d, m_core_d - h)
            for out_name in req_outputs:
                deriv = (out_p[out_name] - out_m[out_name]) / (2.0 * h)
                self.jac[out_name][in_name] = np.array([[deriv]], dtype=float)


def run_multipoint_mdo(
    mix: JetAMixture | None = None,
    T_t3_max_C: float = 325.0,
    EGT_max_C: float = 600.0,
    SM_min_req_pct: float = 10.0,
    max_iter: int = 30,
    x0: tuple[float, float] = (6.2, 2.5),
    bounds: tuple[tuple[float, float], tuple[float, float]] = ((4.5, 9.0), (1.7, 3.2)),
    evaluate_base: bool = True,
) -> dict[str, Any]:
    """Run the multi-point MDO scenario and return optimum + history."""
    mix = mix or JetAMixture()
    mp = APUMultipointDiscipline(
        mix=mix,
        T_t3_max_C=T_t3_max_C,
        EGT_max_C=EGT_max_C,
        SM_min_req_pct=SM_min_req_pct,
    )
    base_vals = mp._eval_multipoint(pi_c_d=6.0, m_core_d=2.0) if evaluate_base else {}

    design_space = create_design_space()
    design_space.add_variable(
        "pi_c_d", lower_bound=bounds[0][0], upper_bound=bounds[0][1], value=x0[0]
    )
    design_space.add_variable(
        "m_core_d", lower_bound=bounds[1][0], upper_bound=bounds[1][1], value=x0[1]
    )
    scenario = create_scenario(
        disciplines=[mp],
        objective_name="mf_mission_kgh",
        design_space=design_space,
        formulation_name="MDF",
        scenario_type="MDO",
    )
    scenario.add_constraint(
        "g_Tt3", constraint_type="ineq", value=0.0, positive=False,
        constraint_name="Tt3_mes_limit",
    )
    scenario.add_constraint(
        "g_EGT", constraint_type="ineq", value=0.0, positive=False,
        constraint_name="EGT_mes_limit",
    )
    scenario.add_constraint(
        "g_SM", constraint_type="ineq", value=0.0, positive=False,
        constraint_name="SM_min_limit",
    )
    for obs in ("T_t3_mes_C", "EGT_mes_C", "SM_min_pct", "mf_dp_kgh", "mf_no_bleed_kgh"):
        scenario.add_observable(obs)

    scenario.execute(
        algo_name="SLSQP", max_iter=max_iter, ftol_rel=1e-5, xtol_rel=1e-5
    )
    opt = scenario.optimization_result
    pi_opt = float(opt.x_opt[0])
    mc_opt = float(opt.x_opt[1])
    opt_vals = mp._eval_multipoint(pi_opt, mc_opt)
    pi_hist = [pi_opt]
    mc_hist = [mc_opt]
    obj_hist = [float(opt_vals["mf_mission_kgh"])]
    try:
        dataset = scenario.to_dataset(opt_naming=False)
        pi_hist = dataset.get_view(variable_names="pi_c_d").to_numpy().ravel().tolist()
        mc_hist = dataset.get_view(variable_names="m_core_d").to_numpy().ravel().tolist()
        try:
            obj_hist = (
                dataset.get_view(variable_names="mf_mission_kgh")
                .to_numpy()
                .ravel()
                .tolist()
            )
        except Exception:
            obj_hist = [float(opt_vals["mf_mission_kgh"])]
    except Exception:
        pass
    return {
        "discipline": mp,
        "optimum": {"pi_c_d": pi_opt, "m_core_d": mc_opt},
        "feasible": bool(opt.is_feasible),
        "base_vals": base_vals,
        "opt_vals": opt_vals,
        "pi_history": pi_hist,
        "mc_history": mc_hist,
        "objective_history": obj_hist,
        "n_evaluations": len(pi_hist),
    }
