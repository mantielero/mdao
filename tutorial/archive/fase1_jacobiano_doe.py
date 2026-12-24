from __future__ import annotations

from collections.abc import Iterable, Mapping
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
from CoolProp.CoolProp import PropsSI
from gemseo import create_design_space, create_scenario
from gemseo.core.discipline import Discipline

from fase1_apu import APUInlet


class LoadCompressor(Discipline):
    """Compresor de carga de APU con jacobiano analítico exacto en CoolProp."""

    _INPUTS = ("T_t2", "P_t2", "m_bleed", "pi_lc", "eta_lc")
    _OUTPUTS = ("T_tb", "P_tb", "h_tb", "s_tb", "delta_s_lc", "W_lc")

    def __init__(self, name: str = "LoadCompressor", fluid: str = "Air") -> None:
        super().__init__(name=name)
        self.fluid = fluid

        self.io.input_grammar.update_from_names(self._INPUTS)
        self.io.output_grammar.update_from_names(self._OUTPUTS)
        self.io.input_grammar.defaults.update(
            {
                "T_t2": np.array([288.15]),     # K
                "P_t2": np.array([99805.125]),  # Pa
                "m_bleed": np.array([1.0]),     # kg/s
                "pi_lc": np.array([3.5]),       # P_tb / P_t2
                "eta_lc": np.array([0.80]),     # rendimiento isentrópico
            }
        )

    def _run(self, input_data: Mapping[str, Any]) -> dict[str, np.ndarray]:
        T_t2 = input_data["T_t2"].item()
        P_t2 = input_data["P_t2"].item()
        m_bleed = input_data["m_bleed"].item()
        pi_lc = input_data["pi_lc"].item()
        eta_lc = input_data["eta_lc"].item()

        h_t2 = PropsSI("H", "T", T_t2, "P", P_t2, self.fluid)
        s_t2 = PropsSI("S", "T", T_t2, "P", P_t2, self.fluid)

        P_tb = P_t2 * pi_lc
        h_tb_is = PropsSI("H", "P", P_tb, "S", s_t2, self.fluid)

        h_tb = h_t2 + (h_tb_is - h_t2) / eta_lc
        T_tb = PropsSI("T", "H", h_tb, "P", P_tb, self.fluid)
        s_tb = PropsSI("S", "H", h_tb, "P", P_tb, self.fluid)

        W_lc = m_bleed * (h_tb - h_t2)
        delta_s_lc = s_tb - s_t2

        return {
            "T_tb": np.array([T_tb]),
            "P_tb": np.array([P_tb]),
            "h_tb": np.array([h_tb]),
            "s_tb": np.array([s_tb]),
            "delta_s_lc": np.array([delta_s_lc]),
            "W_lc": np.array([W_lc]),
        }

    def _compute_jacobian(
        self,
        input_names: Iterable[str] = (),
        output_names: Iterable[str] = (),
    ) -> None:
        # En GEMSEO 6.x, self.io.data conserva entradas y salidas de la última ejecución
        data = self.io.data
        T_t2 = data["T_t2"].item()
        P_t2 = data["P_t2"].item()
        m_bleed = data["m_bleed"].item()
        pi_lc = data["pi_lc"].item()
        eta_lc = data["eta_lc"].item()

        # 1. Propiedades y derivadas en la entrada (t2)
        h_t2 = PropsSI("H", "T", T_t2, "P", P_t2, self.fluid)
        s_t2 = PropsSI("S", "T", T_t2, "P", P_t2, self.fluid)
        cp_t2 = PropsSI("CPMASS", "T", T_t2, "P", P_t2, self.fluid)
        v_t2 = 1.0 / PropsSI("D", "T", T_t2, "P", P_t2, self.fluid)
        alpha_t2 = PropsSI(
            "isobaric_expansion_coefficient", "T", T_t2, "P", P_t2, self.fluid
        )

        dh_t2 = {
            "T_t2": cp_t2,
            "P_t2": v_t2 * (1.0 - alpha_t2 * T_t2),
            "m_bleed": 0.0,
            "pi_lc": 0.0,
            "eta_lc": 0.0,
        }
        ds_t2 = {
            "T_t2": cp_t2 / T_t2,
            "P_t2": -alpha_t2 * v_t2,
            "m_bleed": 0.0,
            "pi_lc": 0.0,
            "eta_lc": 0.0,
        }

        # 2. Presión de descarga y estado isentrópico (tb_is)
        P_tb = P_t2 * pi_lc
        dP_tb = {
            "T_t2": 0.0,
            "P_t2": pi_lc,
            "m_bleed": 0.0,
            "pi_lc": P_t2,
            "eta_lc": 0.0,
        }

        h_tb_is = PropsSI("H", "P", P_tb, "S", s_t2, self.fluid)
        T_tb_is = PropsSI("T", "P", P_tb, "S", s_t2, self.fluid)
        v_tb_is = 1.0 / PropsSI("D", "P", P_tb, "S", s_t2, self.fluid)

        dh_tb_is = {
            x: v_tb_is * dP_tb[x] + T_tb_is * ds_t2[x] for x in self._INPUTS
        }

        # 3. Salto entálpico real y entalpía de descarga (h_tb)
        delta_h = (h_tb_is - h_t2) / eta_lc
        ddelta_h = {x: (dh_tb_is[x] - dh_t2[x]) / eta_lc for x in self._INPUTS}
        ddelta_h["eta_lc"] -= delta_h / eta_lc

        dh_tb = {x: dh_t2[x] + ddelta_h[x] for x in self._INPUTS}

        # 4. Propiedades en el estado real de salida (tb)
        h_tb = h_t2 + delta_h
        T_tb = PropsSI("T", "H", h_tb, "P", P_tb, self.fluid)
        cp_tb = PropsSI("CPMASS", "T", T_tb, "P", P_tb, self.fluid)
        v_tb = 1.0 / PropsSI("D", "T", T_tb, "P", P_tb, self.fluid)
        alpha_tb = PropsSI(
            "isobaric_expansion_coefficient", "T", T_tb, "P", P_tb, self.fluid
        )

        dT_tb = {
            x: (dh_tb[x] - v_tb * (1.0 - alpha_tb * T_tb) * dP_tb[x]) / cp_tb
            for x in self._INPUTS
        }
        ds_tb = {
            x: (dh_tb[x] - v_tb * dP_tb[x]) / T_tb for x in self._INPUTS
        }
        ddelta_s = {x: ds_tb[x] - ds_t2[x] for x in self._INPUTS}

        # 5. Potencia de eje (W_lc)
        dW_lc = {x: m_bleed * ddelta_h[x] for x in self._INPUTS}
        dW_lc["m_bleed"] += delta_h

        derivs = {
            "T_tb": dT_tb,
            "P_tb": dP_tb,
            "h_tb": dh_tb,
            "s_tb": ds_tb,
            "delta_s_lc": ddelta_s,
            "W_lc": dW_lc,
        }

        # Inicializar y rellenar únicamente el bloque solicitado por GEMSEO
        req_outputs = set(output_names) if output_names else set(self._OUTPUTS)
        req_inputs = set(input_names) if input_names else set(self._INPUTS)
        self._init_jacobian(input_names, output_names)
        for out_name in req_outputs:
            for in_name in req_inputs:
                # GEMSEO exige arrays 2D de forma (dim_salida, dim_entrada)
                self.jac[out_name][in_name] = np.array(
                    [[derivs[out_name][in_name]]], dtype=float
                )


def verificar_jacobiano(lc: LoadCompressor) -> None:
    punto_nominal = {
        "T_t2": np.array([288.15]),
        "P_t2": np.array([99805.125]),
        "m_bleed": np.array([1.0]),
        "pi_lc": np.array([3.5]),
        "eta_lc": np.array([0.80]),
    }

    # CoolProp es C++ real (no admite complex_step): usamos diferencias centradas.
    # Separamos P_t2 porque su escala (~1e5 Pa) pide un paso mayor que eta_lc (~0.8).
    ok_adim = lc.check_jacobian(
        input_data=punto_nominal,
        input_names=["T_t2", "m_bleed", "pi_lc", "eta_lc"],
        derr_approx="centered_differences",
        step=1e-4,
        threshold=1e-5,
    )
    ok_p = lc.check_jacobian(
        input_data=punto_nominal,
        input_names=["P_t2"],
        derr_approx="centered_differences",
        step=1.0,  # 1 Pa sobre ~1e5 Pa (paso relativo ~1e-5)
        threshold=1e-5,
    )
    print(f"Check jacobiano (T_t2, m_bleed, pi_lc, eta_lc): {ok_adim}")
    print(f"Check jacobiano (P_t2):                         {ok_p}")

    # Inspección física de las sensibilidades de W_lc y T_tb
    jac = lc.linearize(input_data=punto_nominal, compute_all_jacobians=True)
    print("\n--- Sensibilidades en el punto nominal (Tierra ISA, 1.0 kg/s) ---")
    print(f"dW_lc / d(pi_lc)   = {jac['W_lc']['pi_lc'].item()/1e3:8.2f} kW")
    print(f"dW_lc / d(eta_lc)  = {jac['W_lc']['eta_lc'].item()/1e3:8.2f} kW")
    print(f"dW_lc / d(T_t2)    = {jac['W_lc']['T_t2'].item()/1e3:8.3f} kW/K")
    print(f"dW_lc / d(m_bleed) = {jac['W_lc']['m_bleed'].item()/1e3:8.2f} kW/(kg/s)")
    print(f"dW_lc / d(P_t2)    = {jac['W_lc']['P_t2'].item():8.4e} W/Pa")
    print(f"dT_tb / d(pi_lc)   = {jac['T_tb']['pi_lc'].item():8.2f} K")
    print(f"dT_tb / d(eta_lc)  = {jac['T_tb']['eta_lc'].item():8.2f} K")


def barrido_parametrico(inlet: APUInlet, lc: LoadCompressor) -> None:
    design_space = create_design_space()
    design_space.add_variable("pi_lc", lower_bound=2.0, upper_bound=5.0, value=3.5)
    design_space.add_variable("eta_lc", lower_bound=0.70, upper_bound=0.88, value=0.80)

    # Encadenamos APUInlet -> LoadCompressor con MDF (misma arquitectura que en Fase 2)
    scenario = create_scenario(
        disciplines=[inlet, lc],
        objective_name="W_lc",
        design_space=design_space,
        formulation_name="MDF",
        scenario_type="DOE",
    )
    scenario.add_observable("T_tb")
    scenario.add_observable("P_tb")
    scenario.add_observable("delta_s_lc")

    # Malla factorial completa 7 x 7 = 49 evaluaciones
    pi_grid = np.linspace(2.0, 5.0, 7)
    eta_grid = np.linspace(0.70, 0.88, 7)
    PI, ETA = np.meshgrid(pi_grid, eta_grid, indexing="ij")
    samples = np.column_stack([PI.ravel(), ETA.ravel()])

    scenario.execute(algo_name="CustomDOE", samples=samples)    


    dataset = scenario.to_dataset(opt_naming=False)
    pi_arr = dataset.get_view(variable_names="pi_lc").to_numpy().ravel()
    eta_arr = dataset.get_view(variable_names="eta_lc").to_numpy().ravel()
    w_kw = dataset.get_view(variable_names="W_lc").to_numpy().ravel() / 1e3
    t_c = dataset.get_view(variable_names="T_tb").to_numpy().ravel() - 273.15
    p_kpa = dataset.get_view(variable_names="P_tb").to_numpy().ravel() / 1e3
    ds_arr = dataset.get_view(variable_names="delta_s_lc").to_numpy().ravel()

    print("\n--- Muestra de puntos del DOE (Tierra ISA, m_bleed = 1.0 kg/s) ---")
    print(f"{'pi_lc':>6} {'eta_lc':>7} {'P_tb [kPa]':>11} {'T_tb [C]':>9} {'W_lc [kW]':>10} {'ds [J/kgK]':>11}")
    for idx in [0, 3, 6, 24, 42, 45, 48]:
        print(
            f"{pi_arr[idx]:6.2f} {eta_arr[idx]:7.2f} {p_kpa[idx]:11.1f} "
            f"{t_c[idx]:9.1f} {w_kw[idx]:10.2f} {ds_arr[idx]:11.2f}"
        )

    # Mapa de contornos para visualizar el compromiso potencia vs. temperatura de sangrado
    fig, ax = plt.subplots(figsize=(8, 5.5))
    cf = ax.tricontourf(pi_arr, eta_arr, w_kw, levels=16, cmap="viridis")
    cbar = fig.colorbar(cf, ax=ax)
    cbar.set_label("Potencia absorbida  [kW]")

    cs_t = ax.tricontour(pi_arr, eta_arr, t_c, levels=8, colors="white", linewidths=1.1)
    ax.clabel(cs_t, fmt="%.0f °C", fontsize=8)
    ax.scatter(pi_arr, eta_arr, c="black", s=10, alpha=0.45, label="Muestras DOE (7×7)")

    ax.set_xlabel(r"Relación de compresión  [-]")
    ax.set_ylabel(r"Rendimiento isentrópico  [-]")
    ax.set_title(r"Mapa paramétrico del compresor de carga (APU, Tierra ISA, 1.0 kg/s)")
    ax.legend(loc="lower right")
    fig.tight_layout()
    fig.savefig("mapa_compresor_carga_apu.png", dpi=150)
    plt.show()


if __name__ == "__main__":
    inlet_disc = APUInlet()
    lc_disc = LoadCompressor()

    verificar_jacobiano(lc_disc)
    barrido_parametrico(inlet_disc, lc_disc)

