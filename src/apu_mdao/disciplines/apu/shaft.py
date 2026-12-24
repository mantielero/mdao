"""Shaft power balance disciplines (single shaft APU)."""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from typing import Any

import numpy as np
from CoolProp.CoolProp import PropsSI
from gemseo.core.discipline import Discipline

from apu_mdao.disciplines._common import fill_scalar_jacobian
from apu_mdao.thermo.cantera_mixture import JetAMixture


class GeneratorLoad(Discipline):
    """Mechanical shaft power required by generator + gearbox."""

    def __init__(self, name: str = "GeneratorLoad") -> None:
        super().__init__(name=name)
        self.io.input_grammar.update_from_names(["P_elec", "eta_gen", "eta_gb"])
        self.io.output_grammar.update_from_names(["W_gen"])
        self.io.input_grammar.defaults.update(
            {
                "P_elec": np.array([90.0e3]),
                "eta_gen": np.array([0.92]),
                "eta_gb": np.array([0.97]),
            }
        )

    def _run(self, input_data: Mapping[str, Any]) -> dict[str, np.ndarray]:
        P_elec = input_data["P_elec"].item()
        eta_gen = input_data["eta_gen"].item()
        eta_gb = input_data["eta_gb"].item()
        return {"W_gen": np.array([P_elec / (eta_gen * eta_gb)])}


class ShaftBalance(Discipline):
    """Single-shaft balance updating ``T_t4`` as a fixed point (CoolProp)."""

    _INPUTS = (
        "W_c", "W_lc", "W_gen", "W_acc", "eta_m",
        "h_t5", "m_4", "P_t4", "W_t",
    )
    _OUTPUTS = ("W_t_req", "h_t4_req", "T_t4", "shaft_residual")

    def __init__(self, name: str = "ShaftBalance", fluid: str = "Air") -> None:
        super().__init__(name=name)
        self.fluid = fluid
        h_t5_default = PropsSI("H", "T", 760.0, "P", 104458.8, self.fluid)
        self.io.input_grammar.update_from_names(self._INPUTS)
        self.io.output_grammar.update_from_names(self._OUTPUTS)
        self.io.input_grammar.defaults.update(
            {
                "W_c": np.array([470.0e3]),
                "W_lc": np.array([155.0e3]),
                "W_gen": np.array([100.0e3]),
                "W_acc": np.array([12.0e3]),
                "eta_m": np.array([0.98]),
                "h_t5": np.array([h_t5_default]),
                "m_4": np.array([2.03]),
                "P_t4": np.array([574877.5]),
                "W_t": np.array([752.0e3]),
            }
        )

    def _run(self, input_data: Mapping[str, Any]) -> dict[str, np.ndarray]:
        W_c = input_data["W_c"].item()
        W_lc = input_data["W_lc"].item()
        W_gen = input_data["W_gen"].item()
        W_acc = input_data["W_acc"].item()
        eta_m = input_data["eta_m"].item()
        h_t5 = input_data["h_t5"].item()
        m_4 = input_data["m_4"].item()
        P_t4 = input_data["P_t4"].item()
        W_t = input_data["W_t"].item()

        W_t_req = (W_c + W_lc + W_gen + W_acc) / eta_m
        h_t4_req = h_t5 + W_t_req / m_4
        T_t4 = PropsSI("T", "H", h_t4_req, "P", P_t4, self.fluid)
        shaft_residual = W_t - W_t_req
        return {
            "W_t_req": np.array([W_t_req]),
            "h_t4_req": np.array([h_t4_req]),
            "T_t4": np.array([T_t4]),
            "shaft_residual": np.array([shaft_residual]),
        }

    def _compute_jacobian(
        self,
        input_names: Iterable[str] = (),
        output_names: Iterable[str] = (),
    ) -> None:
        data = self.io.data
        W_c = data["W_c"].item()
        W_lc = data["W_lc"].item()
        W_gen = data["W_gen"].item()
        W_acc = data["W_acc"].item()
        eta_m = data["eta_m"].item()
        h_t5 = data["h_t5"].item()
        m_4 = data["m_4"].item()
        P_t4 = data["P_t4"].item()

        W_t_req = (W_c + W_lc + W_gen + W_acc) / eta_m
        h_t4_req = h_t5 + W_t_req / m_4
        T_t4 = PropsSI("T", "H", h_t4_req, "P", P_t4, self.fluid)
        cp_4 = PropsSI("CPMASS", "T", T_t4, "P", P_t4, self.fluid)
        v_4 = 1.0 / PropsSI("D", "T", T_t4, "P", P_t4, self.fluid)
        alpha_4 = PropsSI("isobaric_expansion_coefficient", "T", T_t4, "P", P_t4, self.fluid)

        dW_t_req = {x: 0.0 for x in self._INPUTS}
        for key in ("W_c", "W_lc", "W_gen", "W_acc"):
            dW_t_req[key] = 1.0 / eta_m
        dW_t_req["eta_m"] = -W_t_req / eta_m

        dh_t4_req = {x: dW_t_req[x] / m_4 for x in self._INPUTS}
        dh_t4_req["h_t5"] += 1.0
        dh_t4_req["m_4"] -= W_t_req / (m_4**2)

        dT_t4 = {x: dh_t4_req[x] / cp_4 for x in self._INPUTS}
        dT_t4["P_t4"] -= v_4 * (1.0 - alpha_4 * T_t4) / cp_4

        dres = {x: -dW_t_req[x] for x in self._INPUTS}
        dres["W_t"] += 1.0

        derivs = {
            "W_t_req": dW_t_req,
            "h_t4_req": dh_t4_req,
            "T_t4": dT_t4,
            "shaft_residual": dres,
        }
        fill_scalar_jacobian(
            self, derivs, self._INPUTS, self._OUTPUTS, input_names, output_names
        )


class CanteraShaftBalance(Discipline):
    """Single-shaft balance in the Cantera enthalpy scale."""

    _INPUTS = (
        "W_c", "W_lc", "W_gen", "W_acc", "eta_m",
        "h_t5", "m_4", "P_t4", "W_t", "f",
    )
    _OUTPUTS = ("W_t_req", "h_t4_req", "T_t4", "shaft_residual")

    def __init__(
        self,
        mix: JetAMixture,
        equilibrium: bool = True,
        name: str = "CanteraShaftBalance",
    ) -> None:
        super().__init__(name=name)
        self.mix = mix
        self.equilibrium = equilibrium
        h_t5_default = self.mix.eval_enthalpy(760.0, 104458.8, 0.015, equilibrium)
        self.io.input_grammar.update_from_names(self._INPUTS)
        self.io.output_grammar.update_from_names(self._OUTPUTS)
        self.io.input_grammar.defaults.update(
            {
                "W_c": np.array([470.0e3]),
                "W_lc": np.array([155.0e3]),
                "W_gen": np.array([100.0e3]),
                "W_acc": np.array([12.0e3]),
                "eta_m": np.array([0.98]),
                "h_t5": np.array([h_t5_default]),
                "m_4": np.array([2.03]),
                "P_t4": np.array([574877.5]),
                "W_t": np.array([752.0e3]),
                "f": np.array([0.015]),
            }
        )

    def _run(self, input_data: Mapping[str, Any]) -> dict[str, np.ndarray]:
        W_c = input_data["W_c"].item()
        W_lc = input_data["W_lc"].item()
        W_gen = input_data["W_gen"].item()
        W_acc = input_data["W_acc"].item()
        eta_m = input_data["eta_m"].item()
        h_t5 = input_data["h_t5"].item()
        m_4 = input_data["m_4"].item()
        P_t4 = input_data["P_t4"].item()
        W_t = input_data["W_t"].item()
        f = input_data["f"].item()

        W_t_req = (W_c + W_lc + W_gen + W_acc) / eta_m
        h_t4_req = h_t5 + W_t_req / m_4
        T_t4 = self.mix.temperature_from_hp(h_t4_req, P_t4, f, self.equilibrium)
        shaft_residual = W_t - W_t_req
        return {
            "W_t_req": np.array([W_t_req]),
            "h_t4_req": np.array([h_t4_req]),
            "T_t4": np.array([T_t4]),
            "shaft_residual": np.array([shaft_residual]),
        }

    def _compute_jacobian(
        self,
        input_names: Iterable[str] = (),
        output_names: Iterable[str] = (),
    ) -> None:
        data = self.io.data
        W_c = data["W_c"].item()
        W_lc = data["W_lc"].item()
        W_gen = data["W_gen"].item()
        W_acc = data["W_acc"].item()
        eta_m = data["eta_m"].item()
        h_t5 = data["h_t5"].item()
        m_4 = data["m_4"].item()
        P_t4 = data["P_t4"].item()
        f = data["f"].item()

        W_t_req = (W_c + W_lc + W_gen + W_acc) / eta_m
        h_t4_req = h_t5 + W_t_req / m_4
        T_t4 = self.mix.temperature_from_hp(h_t4_req, P_t4, f, self.equilibrium)
        if self.equilibrium:
            cp_4 = self.mix.equilibrium_cp(T_t4, P_t4, f)
            dh_dP = self.mix.equilibrium_dh_dp(T_t4, P_t4, f)
        else:
            cp_4 = self.mix.gas.cp_mass
            dh_dP = 0.0

        dW_t_req = {x: 0.0 for x in self._INPUTS}
        for key in ("W_c", "W_lc", "W_gen", "W_acc"):
            dW_t_req[key] = 1.0 / eta_m
        dW_t_req["eta_m"] = -W_t_req / eta_m

        dh_t4_req = {x: dW_t_req[x] / m_4 for x in self._INPUTS}
        dh_t4_req["h_t5"] += 1.0
        dh_t4_req["m_4"] -= W_t_req / (m_4**2)

        dT_t4 = {x: dh_t4_req[x] / cp_4 for x in self._INPUTS}
        dT_t4["P_t4"] -= dh_dP / cp_4
        if f > 1e-7:
            df_step = min(1e-5, 0.5 * f)
            Tp = self.mix.temperature_from_hp(h_t4_req, P_t4, f + df_step, self.equilibrium)
            Tm = self.mix.temperature_from_hp(h_t4_req, P_t4, f - df_step, self.equilibrium)
            dT_t4["f"] = (Tp - Tm) / (2.0 * df_step)
        else:
            df_step = 1e-5
            Tp = self.mix.temperature_from_hp(h_t4_req, P_t4, f + df_step, self.equilibrium)
            T0 = self.mix.temperature_from_hp(h_t4_req, P_t4, f, self.equilibrium)
            dT_t4["f"] = (Tp - T0) / df_step

        dres = {x: -dW_t_req[x] for x in self._INPUTS}
        dres["W_t"] += 1.0

        derivs = {
            "W_t_req": dW_t_req,
            "h_t4_req": dh_t4_req,
            "T_t4": dT_t4,
            "shaft_residual": dres,
        }
        fill_scalar_jacobian(
            self, derivs, self._INPUTS, self._OUTPUTS, input_names, output_names
        )
