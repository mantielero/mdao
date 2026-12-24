"""Turbine disciplines: CoolProp air model and Cantera combustion products."""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from typing import Any

import numpy as np
from CoolProp.CoolProp import PropsSI
from gemseo.core.discipline import Discipline

from apu_mdao.disciplines._common import fill_scalar_jacobian
from apu_mdao.thermo.cantera_mixture import JetAMixture


class Turbine(Discipline):
    """APU turbine (t4 -> t5) with analytic CoolProp Jacobian."""

    _INPUTS = ("T_t4", "P_t4", "m_4", "P_t5", "eta_t")
    _OUTPUTS = ("T_t5", "h_t5", "s_t5", "delta_s_t", "W_t", "pi_t")

    def __init__(self, name: str = "Turbine", fluid: str = "Air") -> None:
        super().__init__(name=name)
        self.fluid = fluid
        self.io.input_grammar.update_from_names(self._INPUTS)
        self.io.output_grammar.update_from_names(self._OUTPUTS)
        self.io.input_grammar.defaults.update(
            {
                "T_t4": np.array([1100.0]),
                "P_t4": np.array([574877.5]),
                "m_4": np.array([2.03]),
                "P_t5": np.array([104458.8]),
                "eta_t": np.array([0.86]),
            }
        )

    def _run(self, input_data: Mapping[str, Any]) -> dict[str, np.ndarray]:
        T_t4 = input_data["T_t4"].item()
        P_t4 = input_data["P_t4"].item()
        m_4 = input_data["m_4"].item()
        P_t5 = input_data["P_t5"].item()
        eta_t = input_data["eta_t"].item()

        h_t4 = PropsSI("H", "T", T_t4, "P", P_t4, self.fluid)
        s_t4 = PropsSI("S", "T", T_t4, "P", P_t4, self.fluid)
        pi_t = P_t4 / P_t5

        h_t5_is = PropsSI("H", "P", P_t5, "S", s_t4, self.fluid)
        delta_h = eta_t * (h_t4 - h_t5_is)
        h_t5 = h_t4 - delta_h

        T_t5 = PropsSI("T", "H", h_t5, "P", P_t5, self.fluid)
        s_t5 = PropsSI("S", "H", h_t5, "P", P_t5, self.fluid)
        W_t = m_4 * delta_h
        return {
            "T_t5": np.array([T_t5]),
            "h_t5": np.array([h_t5]),
            "s_t5": np.array([s_t5]),
            "delta_s_t": np.array([s_t5 - s_t4]),
            "W_t": np.array([W_t]),
            "pi_t": np.array([pi_t]),
        }

    def _compute_jacobian(
        self,
        input_names: Iterable[str] = (),
        output_names: Iterable[str] = (),
    ) -> None:
        data = self.io.data
        T_t4 = data["T_t4"].item()
        P_t4 = data["P_t4"].item()
        m_4 = data["m_4"].item()
        P_t5 = data["P_t5"].item()
        eta_t = data["eta_t"].item()

        h_t4 = PropsSI("H", "T", T_t4, "P", P_t4, self.fluid)
        s_t4 = PropsSI("S", "T", T_t4, "P", P_t4, self.fluid)
        cp_4 = PropsSI("CPMASS", "T", T_t4, "P", P_t4, self.fluid)
        v_4 = 1.0 / PropsSI("D", "T", T_t4, "P", P_t4, self.fluid)
        alpha_4 = PropsSI("isobaric_expansion_coefficient", "T", T_t4, "P", P_t4, self.fluid)

        dh_t4 = {x: 0.0 for x in self._INPUTS}
        dh_t4["T_t4"] = cp_4
        dh_t4["P_t4"] = v_4 * (1.0 - alpha_4 * T_t4)

        ds_t4 = {x: 0.0 for x in self._INPUTS}
        ds_t4["T_t4"] = cp_4 / T_t4
        ds_t4["P_t4"] = -alpha_4 * v_4

        dP_t5 = {x: 0.0 for x in self._INPUTS}
        dP_t5["P_t5"] = 1.0

        dpi_t = {x: 0.0 for x in self._INPUTS}
        dpi_t["P_t4"] = 1.0 / P_t5
        dpi_t["P_t5"] = -P_t4 / (P_t5**2)

        h_t5_is = PropsSI("H", "P", P_t5, "S", s_t4, self.fluid)
        T_t5_is = PropsSI("T", "P", P_t5, "S", s_t4, self.fluid)
        v_t5_is = 1.0 / PropsSI("D", "P", P_t5, "S", s_t4, self.fluid)

        dh_t5_is = {
            x: v_t5_is * dP_t5[x] + T_t5_is * ds_t4[x] for x in self._INPUTS
        }

        delta_h_is = h_t4 - h_t5_is
        delta_h = eta_t * delta_h_is
        ddelta_h = {x: eta_t * (dh_t4[x] - dh_t5_is[x]) for x in self._INPUTS}
        ddelta_h["eta_t"] += delta_h_is

        dh_t5 = {x: dh_t4[x] - ddelta_h[x] for x in self._INPUTS}
        h_t5 = h_t4 - delta_h
        T_t5 = PropsSI("T", "H", h_t5, "P", P_t5, self.fluid)
        cp_5 = PropsSI("CPMASS", "T", T_t5, "P", P_t5, self.fluid)
        v_5 = 1.0 / PropsSI("D", "T", T_t5, "P", P_t5, self.fluid)
        alpha_5 = PropsSI("isobaric_expansion_coefficient", "T", T_t5, "P", P_t5, self.fluid)

        dT_t5 = {
            x: (dh_t5[x] - v_5 * (1.0 - alpha_5 * T_t5) * dP_t5[x]) / cp_5
            for x in self._INPUTS
        }
        ds_t5 = {x: (dh_t5[x] - v_5 * dP_t5[x]) / T_t5 for x in self._INPUTS}
        ddelta_s_t = {x: ds_t5[x] - ds_t4[x] for x in self._INPUTS}

        dW_t = {x: m_4 * ddelta_h[x] for x in self._INPUTS}
        dW_t["m_4"] += delta_h

        derivs = {
            "T_t5": dT_t5,
            "h_t5": dh_t5,
            "s_t5": ds_t5,
            "delta_s_t": ddelta_s_t,
            "W_t": dW_t,
            "pi_t": dpi_t,
        }
        fill_scalar_jacobian(
            self, derivs, self._INPUTS, self._OUTPUTS, input_names, output_names
        )


class CanteraTurbine(Discipline):
    """Cantera turbine expanding real combustion products (t4 -> t5)."""

    _INPUTS = ("T_t4", "P_t4", "m_4", "P_t5", "eta_t", "f")
    _OUTPUTS = ("T_t5", "h_t5", "s_t5", "delta_s_t", "W_t", "pi_t")

    def __init__(
        self,
        mix: JetAMixture,
        equilibrium: bool = True,
        name: str = "CanteraTurbine",
    ) -> None:
        super().__init__(name=name)
        self.mix = mix
        self.equilibrium = equilibrium
        self.io.input_grammar.update_from_names(self._INPUTS)
        self.io.output_grammar.update_from_names(self._OUTPUTS)
        self.io.input_grammar.defaults.update(
            {
                "T_t4": np.array([1100.0]),
                "P_t4": np.array([574877.5]),
                "m_4": np.array([2.03]),
                "P_t5": np.array([104458.8]),
                "eta_t": np.array([0.86]),
                "f": np.array([0.015]),
            }
        )

    def _eval_turbine(
        self,
        T_t4: float,
        P_t4: float,
        m_4: float,
        P_t5: float,
        eta_t: float,
        f: float,
    ) -> tuple[dict[str, float], dict[str, float]]:
        gas = self.mix.set_state(T_t4, P_t4, f, self.equilibrium)
        h_t4 = gas.enthalpy_mass
        s_t4 = gas.entropy_mass
        cp_4 = gas.cp_mass
        v_4 = 1.0 / gas.density_mass
        pi_t = P_t4 / P_t5

        gas.SP = s_t4, P_t5
        if self.equilibrium:
            gas.equilibrate("SP")
        h_t5_is = gas.enthalpy_mass
        T_t5_is = gas.T
        v_t5_is = 1.0 / gas.density_mass

        delta_h_is = h_t4 - h_t5_is
        delta_h = eta_t * delta_h_is
        h_t5 = h_t4 - delta_h

        gas.HP = h_t5, P_t5
        if self.equilibrium:
            gas.equilibrate("HP")
        T_t5 = gas.T
        s_t5 = gas.entropy_mass
        cp_5 = gas.cp_mass
        v_5 = 1.0 / gas.density_mass
        W_t = m_4 * delta_h

        outputs = {
            "T_t5": float(T_t5),
            "h_t5": float(h_t5),
            "s_t5": float(s_t5),
            "delta_s_t": float(s_t5 - s_t4),
            "W_t": float(W_t),
            "pi_t": float(pi_t),
        }
        aux = {
            "cp_4": cp_4,
            "v_4": v_4,
            "T_t5_is": T_t5_is,
            "v_t5_is": v_t5_is,
            "cp_5": cp_5,
            "v_5": v_5,
            "delta_h_is": delta_h_is,
            "delta_h": delta_h,
        }
        return outputs, aux

    def _run(self, input_data: Mapping[str, Any]) -> dict[str, np.ndarray]:
        outs, _ = self._eval_turbine(
            input_data["T_t4"].item(),
            input_data["P_t4"].item(),
            input_data["m_4"].item(),
            input_data["P_t5"].item(),
            input_data["eta_t"].item(),
            input_data["f"].item(),
        )
        return {k: np.array([v]) for k, v in outs.items()}

    def _compute_jacobian(
        self,
        input_names: Iterable[str] = (),
        output_names: Iterable[str] = (),
    ) -> None:
        data = self.io.data
        T_t4 = data["T_t4"].item()
        P_t4 = data["P_t4"].item()
        m_4 = data["m_4"].item()
        P_t5 = data["P_t5"].item()
        eta_t = data["eta_t"].item()
        f = data["f"].item()

        outs, aux = self._eval_turbine(T_t4, P_t4, m_4, P_t5, eta_t, f)
        T_t5 = outs["T_t5"]

        if self.equilibrium:
            cp_eq4 = self.mix.equilibrium_cp(T_t4, P_t4, f)
            dh4_dP = self.mix.equilibrium_dh_dp(T_t4, P_t4, f)
            cp_eq5 = self.mix.equilibrium_cp(T_t5, P_t5, f)
        else:
            cp_eq4 = aux["cp_4"]
            dh4_dP = 0.0
            cp_eq5 = aux["cp_5"]

        dh_t4 = {x: 0.0 for x in self._INPUTS}
        dh_t4["T_t4"] = cp_eq4
        dh_t4["P_t4"] = dh4_dP
        dh_t4["f"] = 0.0
        dP_t4 = {x: 0.0 for x in self._INPUTS}
        dP_t4["P_t4"] = 1.0
        # Gibbs identity at the equilibrium state: dh = T ds + v dP
        ds_t4 = {
            x: (dh_t4[x] - aux["v_4"] * dP_t4[x]) / T_t4 for x in self._INPUTS
        }

        dP_t5 = {x: 0.0 for x in self._INPUTS}
        dP_t5["P_t5"] = 1.0
        dpi_t = {x: 0.0 for x in self._INPUTS}
        dpi_t["P_t4"] = 1.0 / P_t5
        dpi_t["P_t5"] = -P_t4 / (P_t5**2)

        # Gibbs identity along the isentrope
        dh_t5_is = {
            x: aux["v_t5_is"] * dP_t5[x] + aux["T_t5_is"] * ds_t4[x]
            for x in self._INPUTS
        }
        ddelta_h = {x: eta_t * (dh_t4[x] - dh_t5_is[x]) for x in self._INPUTS}
        ddelta_h["eta_t"] += aux["delta_h_is"]
        dh_t5 = {x: dh_t4[x] - ddelta_h[x] for x in self._INPUTS}

        dT_t5 = {x: dh_t5[x] / cp_eq5 for x in self._INPUTS}
        ds_t5 = {x: (dh_t5[x] - aux["v_5"] * dP_t5[x]) / T_t5 for x in self._INPUTS}
        ddelta_s_t = {x: ds_t5[x] - ds_t4[x] for x in self._INPUTS}
        dW_t = {x: m_4 * ddelta_h[x] for x in self._INPUTS}
        dW_t["m_4"] += aux["delta_h"]

        derivs = {
            "T_t5": dT_t5,
            "h_t5": dh_t5,
            "s_t5": ds_t5,
            "delta_s_t": ddelta_s_t,
            "W_t": dW_t,
            "pi_t": dpi_t,
        }

        if f > 1e-7:
            df_step = min(1e-5, 0.5 * f)
            out_p, _ = self._eval_turbine(T_t4, P_t4, m_4, P_t5, eta_t, f + df_step)
            out_m, _ = self._eval_turbine(T_t4, P_t4, m_4, P_t5, eta_t, f - df_step)
            for out_name in self._OUTPUTS:
                derivs[out_name]["f"] = (out_p[out_name] - out_m[out_name]) / (2.0 * df_step)
        else:
            df_step = 1e-5
            out_p, _ = self._eval_turbine(T_t4, P_t4, m_4, P_t5, eta_t, f + df_step)
            for out_name in self._OUTPUTS:
                derivs[out_name]["f"] = (out_p[out_name] - outs[out_name]) / df_step

        fill_scalar_jacobian(
            self, derivs, self._INPUTS, self._OUTPUTS, input_names, output_names
        )
