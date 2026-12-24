"""Combustor disciplines: CoolProp lumped air model and Cantera real products."""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from typing import Any

import numpy as np
from CoolProp.CoolProp import PropsSI
from gemseo.core.discipline import Discipline
from scipy.optimize import brentq

from apu_mdao.disciplines._common import fill_scalar_jacobian
from apu_mdao.thermo.cantera_mixture import JetAMixture


class Combustor(Discipline):
    """0D combustor (t3 -> t4) with analytic CoolProp Jacobian."""

    _INPUTS = ("T_t3", "P_t3", "m_core", "T_t4", "pi_b", "eta_b", "LHV")
    _OUTPUTS = ("P_t4", "h_t4", "f", "m_f", "m_4")

    def __init__(self, name: str = "Combustor", fluid: str = "Air") -> None:
        super().__init__(name=name)
        self.fluid = fluid
        # Reference (298.15 K, 1 atm) cancelling CoolProp's enthalpy offset
        self.h_ref = PropsSI("H", "T", 298.15, "P", 101325.0, self.fluid)

        self.io.input_grammar.update_from_names(self._INPUTS)
        self.io.output_grammar.update_from_names(self._OUTPUTS)
        self.io.input_grammar.defaults.update(
            {
                "T_t3": np.array([520.0]),
                "P_t3": np.array([598830.75]),
                "m_core": np.array([2.0]),
                "T_t4": np.array([1100.0]),
                "pi_b": np.array([0.96]),
                "eta_b": np.array([0.985]),
                "LHV": np.array([43.1e6]),
            }
        )

    def _run(self, input_data: Mapping[str, Any]) -> dict[str, np.ndarray]:
        T_t3 = input_data["T_t3"].item()
        P_t3 = input_data["P_t3"].item()
        m_core = input_data["m_core"].item()
        T_t4 = input_data["T_t4"].item()
        pi_b = input_data["pi_b"].item()
        eta_b = input_data["eta_b"].item()
        LHV = input_data["LHV"].item()

        P_t4 = pi_b * P_t3
        h_t3 = PropsSI("H", "T", T_t3, "P", P_t3, self.fluid)
        h_t4 = PropsSI("H", "T", T_t4, "P", P_t4, self.fluid)

        f = (h_t4 - h_t3) / (eta_b * LHV - (h_t4 - self.h_ref))
        m_f = f * m_core
        m_4 = m_core + m_f
        return {
            "P_t4": np.array([P_t4]),
            "h_t4": np.array([h_t4]),
            "f": np.array([f]),
            "m_f": np.array([m_f]),
            "m_4": np.array([m_4]),
        }

    def _compute_jacobian(
        self,
        input_names: Iterable[str] = (),
        output_names: Iterable[str] = (),
    ) -> None:
        data = self.io.data
        T_t3 = data["T_t3"].item()
        P_t3 = data["P_t3"].item()
        m_core = data["m_core"].item()
        T_t4 = data["T_t4"].item()
        pi_b = data["pi_b"].item()
        eta_b = data["eta_b"].item()
        LHV = data["LHV"].item()

        h_t3 = PropsSI("H", "T", T_t3, "P", P_t3, self.fluid)
        cp_3 = PropsSI("CPMASS", "T", T_t3, "P", P_t3, self.fluid)
        v_3 = 1.0 / PropsSI("D", "T", T_t3, "P", P_t3, self.fluid)
        alpha_3 = PropsSI("isobaric_expansion_coefficient", "T", T_t3, "P", P_t3, self.fluid)

        P_t4 = pi_b * P_t3
        h_t4 = PropsSI("H", "T", T_t4, "P", P_t4, self.fluid)
        cp_4 = PropsSI("CPMASS", "T", T_t4, "P", P_t4, self.fluid)
        v_4 = 1.0 / PropsSI("D", "T", T_t4, "P", P_t4, self.fluid)
        alpha_4 = PropsSI("isobaric_expansion_coefficient", "T", T_t4, "P", P_t4, self.fluid)

        dP_t4 = {x: 0.0 for x in self._INPUTS}
        dP_t4["P_t3"] = pi_b
        dP_t4["pi_b"] = P_t3

        dh_t3 = {x: 0.0 for x in self._INPUTS}
        dh_t3["T_t3"] = cp_3
        dh_t3["P_t3"] = v_3 * (1.0 - alpha_3 * T_t3)

        dh_t4 = {x: v_4 * (1.0 - alpha_4 * T_t4) * dP_t4[x] for x in self._INPUTS}
        dh_t4["T_t4"] += cp_4

        num = h_t4 - h_t3
        den = eta_b * LHV - (h_t4 - self.h_ref)
        f = num / den

        dnum = {x: dh_t4[x] - dh_t3[x] for x in self._INPUTS}
        dden = {x: -dh_t4[x] for x in self._INPUTS}
        dden["eta_b"] += LHV
        dden["LHV"] += eta_b

        df = {x: (dnum[x] * den - num * dden[x]) / (den**2) for x in self._INPUTS}
        dm_f = {x: m_core * df[x] for x in self._INPUTS}
        dm_f["m_core"] += f
        dm_4 = {x: dm_f[x] for x in self._INPUTS}
        dm_4["m_core"] += 1.0

        derivs = {
            "P_t4": dP_t4,
            "h_t4": dh_t4,
            "f": df,
            "m_f": dm_f,
            "m_4": dm_4,
        }
        fill_scalar_jacobian(
            self, derivs, self._INPUTS, self._OUTPUTS, input_names, output_names
        )


class CanteraCombustor(Discipline):
    """Cantera combustor (Jet-A + air -> equilibrium/frozen products)."""

    _INPUTS = ("T_t3", "P_t3", "m_core", "T_t4", "pi_b", "eta_b", "LHV")
    _OUTPUTS = ("P_t4", "h_t4", "f", "phi", "m_f", "m_4")

    def __init__(
        self,
        mix: JetAMixture,
        equilibrium: bool = True,
        name: str = "CanteraCombustor",
    ) -> None:
        super().__init__(name=name)
        self.mix = mix
        self.equilibrium = equilibrium

        self.io.input_grammar.update_from_names(self._INPUTS)
        self.io.output_grammar.update_from_names(self._OUTPUTS)
        self.io.input_grammar.defaults.update(
            {
                "T_t3": np.array([520.0]),
                "P_t3": np.array([598830.75]),
                "m_core": np.array([2.0]),
                "T_t4": np.array([1100.0]),
                "pi_b": np.array([0.96]),
                "eta_b": np.array([0.985]),
                "LHV": np.array([43.1e6]),
            }
        )

    def _solve_f(
        self,
        T_t3: float,
        P_t3: float,
        T_t4: float,
        P_t4: float,
        eta_b: float,
        lhv: float,
    ) -> float:
        h_air_3 = self.mix.eval_enthalpy(T_t3, P_t3, 0.0, equilibrium=False)
        h_f_eff = self.mix.effective_fuel_enthalpy(eta_b, lhv)

        def residual(f_val: float) -> float:
            h_4 = self.mix.eval_enthalpy(T_t4, P_t4, f_val, self.equilibrium)
            return (1.0 + f_val) * h_4 - h_air_3 - f_val * h_f_eff

        f_max = 0.99 * self.mix.f_st
        return float(brentq(residual, 0.0, f_max, xtol=1e-12))

    def _run(self, input_data: Mapping[str, Any]) -> dict[str, np.ndarray]:
        T_t3 = input_data["T_t3"].item()
        P_t3 = input_data["P_t3"].item()
        m_core = input_data["m_core"].item()
        T_t4 = input_data["T_t4"].item()
        pi_b = input_data["pi_b"].item()
        eta_b = input_data["eta_b"].item()
        lhv = input_data["LHV"].item()

        P_t4 = pi_b * P_t3
        f = self._solve_f(T_t3, P_t3, T_t4, P_t4, eta_b, lhv)
        h_t4 = self.mix.eval_enthalpy(T_t4, P_t4, f, self.equilibrium)
        m_f = f * m_core
        m_4 = m_core + m_f
        phi = f / self.mix.f_st

        return {
            "P_t4": np.array([P_t4]),
            "h_t4": np.array([h_t4]),
            "f": np.array([f]),
            "phi": np.array([phi]),
            "m_f": np.array([m_f]),
            "m_4": np.array([m_4]),
        }

    def _compute_jacobian(
        self,
        input_names: Iterable[str] = (),
        output_names: Iterable[str] = (),
    ) -> None:
        data = self.io.data
        T_t3 = data["T_t3"].item()
        P_t3 = data["P_t3"].item()
        m_core = data["m_core"].item()
        T_t4 = data["T_t4"].item()
        pi_b = data["pi_b"].item()
        eta_b = data["eta_b"].item()
        lhv = data["LHV"].item()

        P_t4 = pi_b * P_t3
        f = data["f"].item()
        h_f_eff = self.mix.effective_fuel_enthalpy(eta_b, lhv)

        cp_3 = self.mix.set_state(T_t3, P_t3, 0.0, equilibrium=False).cp_mass

        gas_4 = self.mix.set_state(T_t4, P_t4, f, self.equilibrium)
        h_t4 = gas_4.enthalpy_mass
        if self.equilibrium:
            dT = 0.05
            h4_p = self.mix.eval_enthalpy(T_t4 + dT, P_t4, f, True)
            h4_m = self.mix.eval_enthalpy(T_t4 - dT, P_t4, f, True)
            dh4_dT4 = (h4_p - h4_m) / (2.0 * dT)
            dh4_dP4 = self.mix.equilibrium_dh_dp(T_t4, P_t4, f)
        else:
            dh4_dT4 = gas_4.cp_mass
            dh4_dP4 = 0.0

        if f > 1e-7:
            df_step = min(1e-5, 0.5 * f)
            hf_p = self.mix.eval_enthalpy(T_t4, P_t4, f + df_step, self.equilibrium)
            hf_m = self.mix.eval_enthalpy(T_t4, P_t4, f - df_step, self.equilibrium)
            dh4_df = (hf_p - hf_m) / (2.0 * df_step)
        else:
            df_step = 1e-5
            hf_p = self.mix.eval_enthalpy(T_t4, P_t4, f + df_step, self.equilibrium)
            dh4_df = (hf_p - h_t4) / df_step

        dR_df = h_t4 + (1.0 + f) * dh4_df - h_f_eff
        dR = {x: 0.0 for x in self._INPUTS}
        dR["T_t3"] = -cp_3
        dR["T_t4"] = (1.0 + f) * dh4_dT4
        dR["P_t3"] = (1.0 + f) * dh4_dP4 * pi_b
        dR["pi_b"] = (1.0 + f) * dh4_dP4 * P_t3
        dR["eta_b"] = -f * lhv
        dR["LHV"] = -f * eta_b

        df = {x: -dR[x] / dR_df for x in self._INPUTS}
        dP_t4 = {x: 0.0 for x in self._INPUTS}
        dP_t4["P_t3"] = pi_b
        dP_t4["pi_b"] = P_t3

        dh_t4 = {x: dh4_df * df[x] for x in self._INPUTS}
        dh_t4["T_t4"] += dh4_dT4
        dh_t4["P_t3"] += dh4_dP4 * pi_b
        dh_t4["pi_b"] += dh4_dP4 * P_t3

        dphi = {x: df[x] / self.mix.f_st for x in self._INPUTS}
        dm_f = {x: m_core * df[x] for x in self._INPUTS}
        dm_f["m_core"] += f
        dm_4 = {x: dm_f[x] for x in self._INPUTS}
        dm_4["m_core"] += 1.0

        derivs = {
            "P_t4": dP_t4,
            "h_t4": dh_t4,
            "f": df,
            "phi": dphi,
            "m_f": dm_f,
            "m_4": dm_4,
        }
        fill_scalar_jacobian(
            self, derivs, self._INPUTS, self._OUTPUTS, input_names, output_names
        )
