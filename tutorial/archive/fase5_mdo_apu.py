from __future__ import annotations

from collections.abc import Iterable, Mapping
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
from gemseo import create_design_space, create_mda, create_scenario
from gemseo.core.discipline import Discipline

from fase1_apu import APUInlet
from fase1_jacobiano_doe import LoadCompressor
from fase2_apu_mda import CoreCompressor, ExhaustDuct, GeneratorLoad
from fase3_cantera_apu import (
    CanteraCombustor,
    CanteraShaftBalance,
    CanteraTurbine,
    JetAMixture,
)
from fase4_offdesign_apu import (
    CanteraTurbineMap,
    CentrifugalCompressorMap,
    FlowBalance,
    isa_atmosphere,
)

# Perfil de misión conceptual de la APU (pesos suman 1.0)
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
    """Evalúa DP + 3 puntos Off-Design en GEMSEO/Cantera para cada (pi_c_d, m_core_d)."""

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
        name: str = "APUMultipointDiscipline",
    ) -> None:
        super().__init__(name=name)
        self.mix = mix
        self.T_t3_max_C = T_t3_max_C
        self.EGT_max_C = EGT_max_C
        self.SM_min_req_pct = SM_min_req_pct
        self.W_acc = W_acc
        self.eta_m = eta_m

        self.io.input_grammar.update_from_names(self._INPUTS)
        self.io.output_grammar.update_from_names(self._OUTPUTS)
        self.io.input_grammar.defaults.update(
            {
                "pi_c_d": np.array([6.0]),
                "m_core_d": np.array([2.0]),
            }
        )

        # Pre-evaluamos condiciones ambientales y cargas fijas (independientes de x)
        inlet = APUInlet()
        lc = LoadCompressor()
        gen = GeneratorLoad()
        exh = ExhaustDuct()
        self.boundary_conds: dict[str, dict[str, float]] = {}

        for key, pt in MISSION_POINTS.items():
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
                "T_t2": r_in["T_t2"].item(),
                "P_t2": r_in["P_t2"].item(),
                "P_t5": r_exh["P_t5"].item(),
                "W_lc": r_lc["W_lc"].item(),
                "W_gen": r_gen["W_gen"].item(),
                "weight": pt["weight"],
            }

        # MDA reutilizable para el punto de diseño (DP)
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
        # 1. Resolver Punto de Diseño (dimensiona la turbina y ancla los mapas)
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

        m_4_d = r_dp["m_4"].item()
        P_t4_d = r_dp["P_t4"].item()
        T_t4_d = r_dp["T_t4"].item()
        P_t5_d = dp_bc["P_t5"]
        mf_dp_kgh = r_dp["m_f"].item() * 3600.0
        EGT_dp_C = r_dp["T_t5"].item() - 273.15

        # 2. Resolver los 3 puntos Off-Design anclados a este candidato
        od_results: dict[str, dict[str, float]] = {}
        sm_values = [
            100.0 * (1.18 * (pi_c_d - 1.0) + 1.0) / pi_c_d - 100.0  # SM en DP
        ]
        # Nota: en DP (beta=0.5), aplicamos el factor exacto de forma (1-0.25*k_s)/(1-k_s)
        sm_values[0] = 100.0 * (
            ((1.0 + 1.18 * (pi_c_d - 1.0)) / pi_c_d) * (0.975 / 0.90) - 1.0
        )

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
            sm_od = r_od["SM"].item()
            sm_values.append(sm_od)
            od_results[key] = {
                "mf_kgh": r_od["m_f"].item() * 3600.0,
                "T_t3_C": r_od["T_t3"].item() - 273.15,
                "T_t4_C": r_od["T_t4"].item() - 273.15,
                "EGT_C": r_od["T_t5"].item() - 273.15,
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
        SM_mes_pct = od_results["mes"]["SM_pct"]
        SM_min_pct = min(sm_values)

        # Restricciones adimensionales (todas <= 0 cuando son factibles)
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
            "SM_mes_pct": SM_mes_pct,
            "SM_min_pct": SM_min_pct,
            "g_Tt3": g_Tt3,
            "g_EGT": g_EGT,
            "g_SM": g_SM,
        }

    def _run(self, input_data: Mapping[str, Any]) -> dict[str, np.ndarray]:
        pi_c_d = input_data["pi_c_d"].item()
        m_core_d = input_data["m_core_d"].item()
        vals = self._eval_multipoint(pi_c_d, m_core_d)
        return {k: np.array([v]) for k, v in vals.items()}

    def _compute_jacobian(
        self,
        input_names: Iterable[str] = (),
        output_names: Iterable[str] = (),
    ) -> None:
        # Diferencias centradas sobre el par (pi_c_d, m_core_d).
        # El acoplamiento interno DP -> OD se propaga completo porque cada
        # perturbación re-ancla los mapas y resuelve con MDANewtonRaphson (tol=1e-10).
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


def graficar_espacio_diseno_mdo(
    mp_disc: APUMultipointDiscipline,
    pi_hist: np.ndarray,
    mc_hist: np.ndarray,
    pi_opt: float,
    mc_opt: float,
) -> None:
    print("\nGenerando malla de contornos del espacio de diseño (10x10 evaluaciones Cantera)...")
    pi_vec = np.linspace(4.5, 8.5, 10)
    mc_vec = np.linspace(1.7, 3.1, 10)
    PI, MC = np.meshgrid(pi_vec, mc_vec)

    mf_grid = np.zeros_like(PI)
    t3_grid = np.zeros_like(PI)
    egt_grid = np.zeros_like(PI)
    sm_grid = np.zeros_like(PI)

    for i in range(MC.shape[0]):
        for j in range(PI.shape[1]):
            res = mp_disc._eval_multipoint(float(PI[i, j]), float(MC[i, j]))
            mf_grid[i, j] = res["mf_mission_kgh"]
            t3_grid[i, j] = res["T_t3_mes_C"]
            egt_grid[i, j] = res["EGT_mes_C"]
            sm_grid[i, j] = res["SM_min_pct"]

    fig, ax = plt.subplots(figsize=(9.5, 6.2))
    cf = ax.contourf(PI, MC, mf_grid, levels=16, cmap="viridis", alpha=0.80)
    cbar = fig.colorbar(cf, ax=ax)
    cbar.set_label(r"Combustible ponderado de misión  [kg/h]")

    # Fronteras de restricción activas
    c_t3 = ax.contour(
        PI, MC, t3_grid, levels=[mp_disc.T_t3_max_C],
        colors="orange", linewidths=2.2,
    )
    ax.clabel(c_t3, fmt=f"T_t3 = {mp_disc.T_t3_max_C:.0f} °C", fontsize=8.5)

    c_egt = ax.contour(
        PI, MC, egt_grid, levels=[mp_disc.EGT_max_C],
        colors="crimson", linewidths=2.2, linestyles="--",
    )
    ax.clabel(c_egt, fmt=f"EGT = {mp_disc.EGT_max_C:.0f} °C", fontsize=8.5)

    c_sm = ax.contour(
        PI, MC, sm_grid, levels=[mp_disc.SM_min_req_pct],
        colors="white", linewidths=2.2, linestyles="-.",
    )
    ax.clabel(c_sm, fmt=lambda val: f"SM = {val:.1f}%", fontsize=8.5)

    # Trayectoria de SLSQP, punto base (Fase 4) y óptimo convergido
    ax.plot(
        pi_hist, mc_hist, "-o", color="#111111", markersize=4.5,
        linewidth=1.5, label="Trayectoria SLSQP",
    )
    ax.scatter(
        [6.0], [2.0], s=110, marker="s", color="red", edgecolor="white",
        zorder=6, label="Base Fase 4 (6.0, 2.0)",
    )
    ax.scatter(
        [pi_opt], [mc_opt], s=190, marker="*", color="gold", edgecolor="black",
        zorder=7, label=f"Óptimo ({pi_opt:.2f}, {mc_opt:.2f})",
    )

    ax.set_xlabel(r"Relación de compresión de diseño  [-]")
    ax.set_ylabel(r"Caudal másico de diseño  [kg/s]")
    ax.set_title("Optimización multipunto MDO de la APU (GEMSEO + Cantera + SLSQP)")
    ax.legend(loc="upper left", fontsize=8.5, framealpha=0.9)
    fig.tight_layout()
    fig.savefig("apu_mdo_espacio_diseno.png", dpi=150)
    plt.show()


def imprimir_comparativa(
    base: dict[str, float],
    opt_vals: dict[str, float],
    pi_opt: float,
    mc_opt: float,
    mp_disc: APUMultipointDiscipline,
) -> None:
    filas = [
        ("pi_c_d [-]", 6.00, pi_opt, ""),
        ("m_core_d [kg/s]", 2.00, mc_opt, ""),
        ("mf_mission [kg/h]", base["mf_mission_kgh"], opt_vals["mf_mission_kgh"], "Objetivo"),
        ("  - mf DP [kg/h]", base["mf_dp_kgh"], opt_vals["mf_dp_kgh"], ""),
        ("  - mf No Bleed [kg/h]", base["mf_no_bleed_kgh"], opt_vals["mf_no_bleed_kgh"], ""),
        ("  - mf MES +35 C [kg/h]", base["mf_mes_kgh"], opt_vals["mf_mes_kgh"], ""),
        ("  - mf Vuelo 6 km [kg/h]", base["mf_alt6_kgh"], opt_vals["mf_alt6_kgh"], ""),
        ("T_t4 DP [C]", base["T_t4_dp_C"], opt_vals["T_t4_dp_C"], ""),
        ("EGT DP [C]", base["EGT_dp_C"], opt_vals["EGT_dp_C"], ""),
        ("T_t3 MES [C]", base["T_t3_mes_C"], opt_vals["T_t3_mes_C"], f"<= {mp_disc.T_t3_max_C:.0f} C"),
        ("T_t4 MES [C]", base["T_t4_mes_C"], opt_vals["T_t4_mes_C"], ""),
        ("EGT MES [C]", base["EGT_mes_C"], opt_vals["EGT_mes_C"], f"<= {mp_disc.EGT_max_C:.0f} C"),
        ("SM min (MES) [%]", base["SM_min_pct"], opt_vals["SM_min_pct"], f">= {mp_disc.SM_min_req_pct:.1f}%"),
    ]
    print(f"\n{'Métrica':<24} {'Base F4':>10} {'Óptimo MDO':>12} {'Delta':>10}   {'Límite'}")
    print("-" * 74)
    for nombre, v0, v1, lim in filas:
        print(f"{nombre:<24} {v0:10.2f} {v1:12.2f} {v1 - v0:+10.2f}   {lim}")

    activas = []
    if abs(opt_vals["g_Tt3"]) < 1e-2:
        activas.append("T_t3_MES")
    if abs(opt_vals["g_EGT"]) < 1e-2:
        activas.append("EGT_MES")
    if abs(opt_vals["g_SM"]) < 1e-2:
        activas.append("SM_min")
    print(f"\nRestricciones activas en el óptimo: {', '.join(activas) if activas else 'Ninguna'}")


if __name__ == "__main__":
    mix = JetAMixture()
    mp_disc = APUMultipointDiscipline(
        mix=mix,
        T_t3_max_C=325.0,
        EGT_max_C=600.0,
        SM_min_req_pct=10.0,
    )

    # 1. Evaluación del diseño base de las Fases 2–4 (esperado: infactible en MES)
    base_vals = mp_disc._eval_multipoint(pi_c_d=6.0, m_core_d=2.0)

    # 2. Espacio de diseño (arrancamos en un punto cercano a la zona factible)
    design_space = create_design_space()
    design_space.add_variable("pi_c_d", lower_bound=4.5, upper_bound=9.0, value=6.2)
    design_space.add_variable("m_core_d", lower_bound=1.7, upper_bound=3.2, value=2.5)

    # 3. Escenario MDO en GEMSEO
    scenario = create_scenario(
        disciplines=[mp_disc],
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

    print("Ejecutando MDOScenario multipunto (SLSQP + Cantera + mapas Off-Design)...")
    scenario.execute(
        algo_name="SLSQP",
        max_iter=30,
        ftol_rel=1e-5,
        xtol_rel=1e-5,
    )

    opt = scenario.optimization_result
    x_opt = {
        name: float(opt.x_opt[i])
        for i, name in enumerate(design_space.variable_names)
    }
    pi_opt = x_opt["pi_c_d"]
    mc_opt = x_opt["m_core_d"]
    opt_vals = mp_disc._eval_multipoint(pi_opt, mc_opt)

    dataset = scenario.to_dataset(opt_naming=False)
    pi_hist = dataset.get_view(variable_names="pi_c_d").to_numpy().ravel()
    mc_hist = dataset.get_view(variable_names="m_core_d").to_numpy().ravel()

    print(
        f"\nConvergencia SLSQP -> factible: {opt.is_feasible} | "
        f"evaluaciones registradas: {len(dataset)}"
    )
    imprimir_comparativa(base_vals, opt_vals, pi_opt, mc_opt, mp_disc)

    graficar_espacio_diseno_mdo(mp_disc, pi_hist, mc_hist, pi_opt, mc_opt)

