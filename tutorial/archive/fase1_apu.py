
from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import numpy as np
from CoolProp.CoolProp import PropsSI
from gemseo.core.discipline import Discipline


class APUInlet(Discipline):
    """Admisión adiabática de una APU: pasa de condiciones estáticas (0) a totales (t2)."""

    def __init__(self, name: str = "APUInlet", fluid: str = "Air") -> None:
        super().__init__(name=name)
        self.fluid = fluid

        self.io.input_grammar.update_from_names(["T_0", "P_0", "M_0", "pi_d"])
        self.io.output_grammar.update_from_names(
            ["V_0", "a_0", "T_t0", "P_t0", "T_t2", "P_t2", "h_t2", "s_t2"]
        )
        # Valores por defecto: tierra ISA con 1.5 % de pérdida de carga en el conducto
        self.io.input_grammar.defaults.update(
            {
                "T_0": np.array([288.15]),    # K
                "P_0": np.array([101325.0]),  # Pa
                "M_0": np.array([0.0]),       # -
                "pi_d": np.array([0.985]),    # P_t2 / P_t0
            }
        )

    def _run(self, input_data: Mapping[str, Any]) -> dict[str, np.ndarray]:
        T_0 = input_data["T_0"].item()
        P_0 = input_data["P_0"].item()
        M_0 = input_data["M_0"].item()
        pi_d = input_data["pi_d"].item()

        # Estado estático ambiente y velocidad del sonido real
        h_0 = PropsSI("H", "T", T_0, "P", P_0, self.fluid)
        s_0 = PropsSI("S", "T", T_0, "P", P_0, self.fluid)
        a_0 = PropsSI("A", "T", T_0, "P", P_0, self.fluid)
        V_0 = M_0 * a_0

        # Estancamiento isentrópico ideal (estación t0)
        h_t0 = h_0 + 0.5 * V_0**2
        T_t0 = PropsSI("T", "H", h_t0, "S", s_0, self.fluid)
        P_t0 = PropsSI("P", "H", h_t0, "S", s_0, self.fluid)

        # Pérdida de presión total adiabática en el ducto (estación t2)
        h_t2 = h_t0
        P_t2 = pi_d * P_t0
        T_t2 = PropsSI("T", "H", h_t2, "P", P_t2, self.fluid)
        s_t2 = PropsSI("S", "H", h_t2, "P", P_t2, self.fluid)

        return {
            "V_0": np.array([V_0]),
            "a_0": np.array([a_0]),
            "T_t0": np.array([T_t0]),
            "P_t0": np.array([P_t0]),
            "T_t2": np.array([T_t2]),
            "P_t2": np.array([P_t2]),
            "h_t2": np.array([h_t2]),
            "s_t2": np.array([s_t2]),
        }


class LoadCompressor(Discipline):
    """Compresor de carga dedicado de una APU (estación t2 -> descarga de bleed tb)."""

    def __init__(self, name: str = "LoadCompressor", fluid: str = "Air") -> None:
        super().__init__(name=name)
        self.fluid = fluid

        self.io.input_grammar.update_from_names(
            ["T_t2", "P_t2", "m_bleed", "pi_lc", "eta_lc"]
        )
        self.io.output_grammar.update_from_names(
            ["T_tb", "P_tb", "h_tb", "s_tb", "delta_s_lc", "W_lc"]
        )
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

        # 1. Estado total de entrada
        h_t2 = PropsSI("H", "T", T_t2, "P", P_t2, self.fluid)
        s_t2 = PropsSI("S", "T", T_t2, "P", P_t2, self.fluid)

        # 2. Compresión isentrópica ideal hasta P_tb
        P_tb = P_t2 * pi_lc
        h_tb_is = PropsSI("H", "P", P_tb, "S", s_t2, self.fluid)

        # 3. Compresión adiabática real con rendimiento isentrópico
        h_tb = h_t2 + (h_tb_is - h_t2) / eta_lc
        T_tb = PropsSI("T", "H", h_tb, "P", P_tb, self.fluid)
        s_tb = PropsSI("S", "H", h_tb, "P", P_tb, self.fluid)

        # 4. Potencia requerida en el eje y generación de entropía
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


def simular_caso(
    etiqueta: str,
    inlet: APUInlet,
    lc: LoadCompressor,
    T_0: float,
    P_0: float,
    M_0: float,
    m_bleed: float,
    pi_lc: float = 3.5,
    eta_lc: float = 0.80,
) -> None:
    res_in = inlet.execute(
        {
            "T_0": np.array([T_0]),
            "P_0": np.array([P_0]),
            "M_0": np.array([M_0]),
        }
    )
    res_lc = lc.execute(
        {
            "T_t2": res_in["T_t2"],
            "P_t2": res_in["P_t2"],
            "m_bleed": np.array([m_bleed]),
            "pi_lc": np.array([pi_lc]),
            "eta_lc": np.array([eta_lc]),
        }
    )

    # Referencia rápida de gas ideal (gamma = 1.4, cp = 1005 J/(kg·K))
    T_t2 = res_in["T_t2"].item()
    T_tb_id = T_t2 * (1.0 + (pi_lc ** ((1.4 - 1.0) / 1.4) - 1.0) / eta_lc)
    W_lc_id = m_bleed * 1005.0 * (T_tb_id - T_t2)

    print(f"\n=== {etiqueta} ===")
    print(f"V_0 = {res_in['V_0'].item():.2f} m/s | a_0 = {res_in['a_0'].item():.2f} m/s")
    print(
        f"Estacion t0: T_t0 = {res_in['T_t0'].item():.2f} K | "
        f"P_t0 = {res_in['P_t0'].item()/1e3:.2f} kPa"
    )
    print(
        f"Estacion t2: T_t2 = {T_t2:.2f} K | "
        f"P_t2 = {res_in['P_t2'].item()/1e3:.2f} kPa"
    )
    print(
        f"Descarga tb (CoolProp): T_tb = {res_lc['T_tb'].item():.2f} K "
        f"({res_lc['T_tb'].item() - 273.15:.1f} C) | "
        f"P_tb = {res_lc['P_tb'].item()/1e3:.2f} kPa | "
        f"W_LC = {res_lc['W_lc'].item()/1e3:.2f} kW | "
        f"ds = {res_lc['delta_s_lc'].item():.2f} J/(kg·K)"
    )
    print(
        f"Control gas ideal:      T_tb = {T_tb_id:.2f} K | "
        f"W_LC = {W_lc_id/1e3:.2f} kW"
    )


if __name__ == "__main__":
    inlet_disc = APUInlet()
    lc_disc = LoadCompressor()

    simular_caso(
        "Tierra ISA (ECS nominal)",
        inlet_disc, lc_disc,
        T_0=288.15, P_0=101325.0, M_0=0.0, m_bleed=1.0,
    )
    simular_caso(
        "Vuelo ~6000 m ISA (M = 0.5)",
        inlet_disc, lc_disc,
        T_0=249.15, P_0=47181.0, M_0=0.5, m_bleed=0.8,
    )

