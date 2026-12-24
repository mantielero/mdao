from __future__ import annotations

from collections.abc import Iterable, Mapping
from typing import Any

import cantera as ct
import numpy as np
from gemseo import create_mda
from gemseo.core.discipline import Discipline
from scipy.optimize import brentq
import threading

from fase1_apu import APUInlet
from fase1_jacobiano_doe import LoadCompressor
from fase2_apu_mda import (
    APUPerformance,
    CoreCompressor,
    ExhaustDuct,
    GeneratorLoad,
    construir_mda_apu,
)

# Aire seco estándar (suma exacta = 1.0)
AIR_COMPOSITION: dict[str, float] = {
    "O2": 0.20946,
    "N2": 0.78084,
    "AR": 0.00934,
    "CO2": 0.00036,
}


class JetAMixture:
    """Modelo termodinámico en Cantera para aire seco + Jet-A (C12H23)."""

    def __init__(
        self,
        mechanism: str = "gri30.yaml",
        n_c: float = 12.0,
        n_h: float = 23.0,
        t_ref: float = 298.15,
        p_ref: float = 101325.0,
    ) -> None:
        self.mechanism = mechanism
        self._local = threading.local()        
        base_gas = ct.Solution(mechanism)
        self.n_c = n_c
        self.n_h = n_h
        self.nu_o2 = n_c + n_h / 4.0
        self.nu_co2 = n_c
        self.nu_h2o = n_h / 2.0
        self.t_ref = t_ref
        self.p_ref = p_ref

        self.M_fuel = (
            n_c * self.gas.atomic_weight("C")
            + n_h * self.gas.atomic_weight("H")
        )

        # Moles por kg de aire seco y relación estequiométrica f_st
        self.gas.TPX = t_ref, p_ref, AIR_COMPOSITION
        self.M_air = self.gas.mean_molecular_weight  # kg/kmol
        n_air = 1.0 / self.M_air
        self.air_moles = {sp: x * n_air for sp, x in AIR_COMPOSITION.items()}
        self.air_moles["H2O"] = 0.0
        self.f_st = (self.air_moles["O2"] / self.nu_o2) * self.M_fuel

        # Término de productos estequiométricos a T_ref (J/kg fuel) para Ley de Hess
        h_molar: dict[str, float] = {}
        for sp in ("O2", "CO2", "H2O"):
            self.gas.TPX = t_ref, p_ref, {sp: 1.0}
            h_molar[sp] = self.gas.enthalpy_mole
        self._h_prod_ref_per_kg_fuel = (
            self.nu_co2 * h_molar["CO2"]
            + self.nu_h2o * h_molar["H2O"]
            - self.nu_o2 * h_molar["O2"]
        ) / self.M_fuel

    def effective_fuel_enthalpy(self, eta_b: float, lhv: float) -> float:
        """Entalpía efectiva del combustible en escala NASA-7 (J/kg fuel)."""
        return eta_b * lhv + self._h_prod_ref_per_kg_fuel

    def mixture_moles(self, f: float) -> dict[str, float]:
        """Moles equivalentes (kmol/kg aire) conservando C, H, O, N y Ar."""
        if f < 0.0 or f >= 0.999 * self.f_st:
            raise ValueError(
                f"f={f:.5f} fuera del rango pobre válido [0, {self.f_st:.5f})."
            )
        n_fuel = f / self.M_fuel
        return {
            "O2": self.air_moles["O2"] - self.nu_o2 * n_fuel,
            "N2": self.air_moles["N2"],
            "AR": self.air_moles["AR"],
            "CO2": self.air_moles["CO2"] + self.nu_co2 * n_fuel,
            "H2O": self.air_moles["H2O"] + self.nu_h2o * n_fuel,
        }

    @property
    def gas(self) -> ct.Solution:
        if not hasattr(self._local, "gas"):
            self._local.gas = ct.Solution(self.mechanism)
        return self._local.gas

    def set_state(
        self, T: float, P: float, f: float, equilibrium: bool = True
    ) -> ct.Solution:
        self.gas.TPX = T, P, self.mixture_moles(f)
        if equilibrium:
            self.gas.equilibrate("TP")
        return self.gas

    def eval_enthalpy(
        self, T: float, P: float, f: float, equilibrium: bool = True
    ) -> float:
        return self.set_state(T, P, f, equilibrium).enthalpy_mass

    def temperature_from_hp(
        self, h: float, P: float, f: float, equilibrium: bool = True
    ) -> float:
        # Inicializa en 1000 K (centro del rango NASA-7) antes de invertir HP
        self.gas.TPX = 1000.0, P, self.mixture_moles(f)
        self.gas.HP = h, P
        if equilibrium:
            self.gas.equilibrate("HP")
        return self.gas.T


class CanteraCombustor(Discipline):
    """Cámara de combustión en Cantera (Jet-A + aire -> gases en equilibrio)."""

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
        return brentq(residual, 0.0, f_max, xtol=1e-12)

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

        # Propiedades del aire a la entrada (t3)
        cp_3 = self.mix.set_state(T_t3, P_t3, 0.0, equilibrium=False).cp_mass

        # Entalpía y derivadas locales en la salida (t4)
        gas_4 = self.mix.set_state(T_t4, P_t4, f, self.equilibrium)
        h_t4 = gas_4.enthalpy_mass
        if self.equilibrium:
            dT = 0.05
            h4_p = self.mix.eval_enthalpy(T_t4 + dT, P_t4, f, True)
            h4_m = self.mix.eval_enthalpy(T_t4 - dT, P_t4, f, True)
            dh4_dT4 = (h4_p - h4_m) / (2.0 * dT)
        else:
            dh4_dT4 = gas_4.cp_mass

        if f > 1e-7:
            df_step = min(1e-5, 0.5 * f)
            hf_p = self.mix.eval_enthalpy(T_t4, P_t4, f + df_step, self.equilibrium)
            hf_m = self.mix.eval_enthalpy(T_t4, P_t4, f - df_step, self.equilibrium)
            dh4_df = (hf_p - hf_m) / (2.0 * df_step)
        else:
            df_step = 1e-5
            hf_p = self.mix.eval_enthalpy(T_t4, P_t4, f + df_step, self.equilibrium)
            dh4_df = (hf_p - h_t4) / df_step

        # Teorema de la función implícita sobre R(f, x) = 0
        dR_df = h_t4 + (1.0 + f) * dh4_df - h_f_eff
        dR = {x: 0.0 for x in self._INPUTS}
        dR["T_t3"] = -cp_3
        dR["T_t4"] = (1.0 + f) * dh4_dT4
        dR["eta_b"] = -f * lhv
        dR["LHV"] = -f * eta_b

        df = {x: -dR[x] / dR_df for x in self._INPUTS}
        dP_t4 = {x: 0.0 for x in self._INPUTS}
        dP_t4["P_t3"] = pi_b
        dP_t4["pi_b"] = P_t3

        dh_t4 = {x: dh4_df * df[x] for x in self._INPUTS}
        dh_t4["T_t4"] += dh4_dT4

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
        req_outputs = set(output_names) if output_names else set(self._OUTPUTS)
        req_inputs = set(input_names) if input_names else set(self._INPUTS)
        self._init_jacobian(input_names, output_names)
        for out_name in req_outputs:
            for in_name in req_inputs:
                self.jac[out_name][in_name] = np.array(
                    [[derivs[out_name][in_name]]], dtype=float
                )


class CanteraTurbine(Discipline):
    """Turbina expandiendo gases reales de combustión (t4 -> t5) con Cantera."""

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

        # Expansión isentrópica ideal (mantiene composición congelada o re-equilibra)
        gas.SP = s_t4, P_t5
        if self.equilibrium:
            gas.equilibrate("SP")
        h_t5_is = gas.enthalpy_mass
        T_t5_is = gas.T
        v_t5_is = 1.0 / gas.density_mass

        # Expansión real adiabática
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
            "T_t5": T_t5,
            "h_t5": h_t5,
            "s_t5": s_t5,
            "delta_s_t": s_t5 - s_t4,
            "W_t": W_t,
            "pi_t": pi_t,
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

        # Derivadas termodinámicas de gas ideal (exactas en frozen; muy precisas < 1400 K)
        dh_t4 = {x: 0.0 for x in self._INPUTS}
        dh_t4["T_t4"] = aux["cp_4"]
        ds_t4 = {x: 0.0 for x in self._INPUTS}
        ds_t4["T_t4"] = aux["cp_4"] / T_t4
        ds_t4["P_t4"] = -aux["v_4"] / T_t4

        dP_t5 = {x: 0.0 for x in self._INPUTS}
        dP_t5["P_t5"] = 1.0
        dpi_t = {x: 0.0 for x in self._INPUTS}
        dpi_t["P_t4"] = 1.0 / P_t5
        dpi_t["P_t5"] = -P_t4 / (P_t5**2)

        dh_t5_is = {
            x: aux["v_t5_is"] * dP_t5[x] + aux["T_t5_is"] * ds_t4[x]
            for x in self._INPUTS
        }
        ddelta_h = {x: eta_t * (dh_t4[x] - dh_t5_is[x]) for x in self._INPUTS}
        ddelta_h["eta_t"] += aux["delta_h_is"]
        dh_t5 = {x: dh_t4[x] - ddelta_h[x] for x in self._INPUTS}

        dT_t5 = {x: dh_t5[x] / aux["cp_5"] for x in self._INPUTS}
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

        # Sensibilidad exacta respecto a f (incluye salto de entalpía de formación)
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

        req_outputs = set(output_names) if output_names else set(self._OUTPUTS)
        req_inputs = set(input_names) if input_names else set(self._INPUTS)
        self._init_jacobian(input_names, output_names)
        for out_name in req_outputs:
            for in_name in req_inputs:
                self.jac[out_name][in_name] = np.array(
                    [[derivs[out_name][in_name]]], dtype=float
                )


class CanteraShaftBalance(Discipline):
    """Balance de eje actualizando T_t4 en la escala entálpica de Cantera."""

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
        self.mix.temperature_from_hp(h_t4_req, P_t4, f, self.equilibrium)
        cp_4 = self.mix.gas.cp_mass

        dW_t_req = {x: 0.0 for x in self._INPUTS}
        for key in ("W_c", "W_lc", "W_gen", "W_acc"):
            dW_t_req[key] = 1.0 / eta_m
        dW_t_req["eta_m"] = -W_t_req / eta_m

        dh_t4_req = {x: dW_t_req[x] / m_4 for x in self._INPUTS}
        dh_t4_req["h_t5"] += 1.0
        dh_t4_req["m_4"] -= W_t_req / (m_4**2)

        dT_t4 = {x: dh_t4_req[x] / cp_4 for x in self._INPUTS}
        if f > 1e-7:
            df_step = min(1e-5, 0.5 * f)
            Tp = self.mix.temperature_from_hp(
                h_t4_req, P_t4, f + df_step, self.equilibrium
            )
            Tm = self.mix.temperature_from_hp(
                h_t4_req, P_t4, f - df_step, self.equilibrium
            )
            dT_t4["f"] = (Tp - Tm) / (2.0 * df_step)
        else:
            df_step = 1e-5
            Tp = self.mix.temperature_from_hp(
                h_t4_req, P_t4, f + df_step, self.equilibrium
            )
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
        req_outputs = set(output_names) if output_names else set(self._OUTPUTS)
        req_inputs = set(input_names) if input_names else set(self._INPUTS)
        self._init_jacobian(input_names, output_names)
        for out_name in req_outputs:
            for in_name in req_inputs:
                self.jac[out_name][in_name] = np.array(
                    [[derivs[out_name][in_name]]], dtype=float
                )


def construir_mda_apu_cantera(mix: JetAMixture, equilibrium: bool = True):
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
    return mda, comb, turb, shaft


def verificar_jacobianos_cantera(
    comb: CanteraCombustor,
    turb: CanteraTurbine,
    shaft: CanteraShaftBalance,
) -> None:
    ok_comb = all(
        [
            comb.check_jacobian(
                input_names=["T_t3", "m_core", "T_t4", "pi_b", "eta_b"],
                derr_approx="centered_differences",
                step=1e-4,
                threshold=1e-5,
            ),
            comb.check_jacobian(
                input_names=["P_t3"],
                derr_approx="centered_differences",
                step=1.0,
                threshold=1e-5,
            ),
            comb.check_jacobian(
                input_names=["LHV"],
                derr_approx="centered_differences",
                step=100.0,
                threshold=1e-5,
            ),
        ]
    )
    ok_turb = all(
        [
            turb.check_jacobian(
                input_names=["T_t4", "m_4", "eta_t"],
                derr_approx="centered_differences",
                step=1e-4,
                threshold=1e-5,
            ),
            turb.check_jacobian(
                input_names=["f"],
                derr_approx="centered_differences",
                step=1e-5,
                threshold=1e-5,
            ),
            turb.check_jacobian(
                input_names=["P_t4", "P_t5"],
                derr_approx="centered_differences",
                step=1.0,
                threshold=1e-5,
            ),
        ]
    )
    ok_shaft = all(
        [
            shaft.check_jacobian(
                input_names=["eta_m", "m_4"],
                derr_approx="centered_differences",
                step=1e-4,
                threshold=1e-5,
            ),
            shaft.check_jacobian(
                input_names=["f"],
                derr_approx="centered_differences",
                step=1e-5,
                threshold=1e-5,
            ),
            shaft.check_jacobian(
                input_names=["W_c", "W_lc", "W_gen", "W_acc", "h_t5", "P_t4", "W_t"],
                derr_approx="centered_differences",
                step=1.0,
                threshold=1e-5,
            ),
        ]
    )
    print(
        f"Check jacobianos Cantera -> Combustor: {ok_comb} | "
        f"Turbine: {ok_turb} | ShaftBalance: {ok_shaft}"
    )


if __name__ == "__main__":
    mix = JetAMixture()
    mda_air = construir_mda_apu()
    mda_eq, comb_eq, turb_eq, shaft_eq = construir_mda_apu_cantera(mix, equilibrium=True)
    mda_fr, _, _, _ = construir_mda_apu_cantera(mix, equilibrium=False)

    print(f"Jet-A (C12H23) en gri30.yaml -> M_f = {mix.M_fuel:.2f} g/mol | f_st = {mix.f_st:.5f}")
    verificar_jacobianos_cantera(comb_eq, turb_eq, shaft_eq)

    casos = [
        (
            "No Bleed (90 kW, ISA)",
            {"T_0": 288.15, "P_0": 101325.0, "M_0": 0.0,
             "m_core": 2.0, "m_bleed": 0.0, "P_elec": 90.0e3},
        ),
        (
            "ECS nominal + 90 kW (ISA)",
            {"T_0": 288.15, "P_0": 101325.0, "M_0": 0.0,
             "m_core": 2.0, "m_bleed": 1.0, "P_elec": 90.0e3},
        ),
        (
            "MES ISA+35 C (1.3 kg/s + 40 kW)",
            {"T_0": 323.15, "P_0": 101325.0, "M_0": 0.0,
             "m_core": 2.0, "m_bleed": 1.3, "P_elec": 40.0e3},
        ),
    ]

    print(
        f"\n{'Caso':<32} | {'Tt4 air':>7} {'Tt4 CT':>7} {'dTt4':>6} | "
        f"{'EGT air':>7} {'EGT CT':>7} {'dEGT':>6} | "
        f"{'mf air':>7} {'mf CT':>7} {'dmf%':>6}"
    )
    print("-" * 116)
    for nombre, params in casos:
        inp = {k: np.array([v]) for k, v in params.items()}
        r_air = mda_air.execute(inp)
        r_ct = mda_eq.execute(inp)

        tt4_a = r_air["T_t4"].item() - 273.15
        tt4_c = r_ct["T_t4"].item() - 273.15
        egt_a = r_air["T_t5"].item() - 273.15
        egt_c = r_ct["T_t5"].item() - 273.15
        mf_a = r_air["m_f"].item() * 3600.0
        mf_c = r_ct["m_f"].item() * 3600.0
        dmf_pct = (mf_c - mf_a) / mf_a * 100.0

        print(
            f"{nombre:<32} | {tt4_a:7.1f} {tt4_c:7.1f} {tt4_c - tt4_a:+6.1f} | "
            f"{egt_a:7.1f} {egt_c:7.1f} {egt_c - egt_a:+6.1f} | "
            f"{mf_a:7.1f} {mf_c:7.1f} {dmf_pct:+5.2f}%"
        )

        # Inspección de propiedades y composición real en la entrada de turbina (t4)
        gas4 = mix.set_state(
            r_ct["T_t4"].item(), r_ct["P_t4"].item(), r_ct["f"].item(), equilibrium=True
        )
        gamma4 = gas4.cp_mass / gas4.cv_mass
        x_co2 = float(gas4.X[gas4.species_index("CO2")]) * 100.0
        x_h2o = float(gas4.X[gas4.species_index("H2O")]) * 100.0
        x_o2 = float(gas4.X[gas4.species_index("O2")]) * 100.0
        x_no_ppm = float(gas4.X[gas4.species_index("NO")]) * 1e6
        print(
            f"   -> phi={r_ct['phi'].item():.3f} | cp4={gas4.cp_mass:.0f} J/(kgK) | "
            f"gamma4={gamma4:.3f} | CO2={x_co2:.2f}% | H2O={x_h2o:.2f}% | "
            f"O2={x_o2:.2f}% | NO_eq={x_no_ppm:.0f} ppm"
        )

    # Comprobación rápida shifting vs frozen en el caso más caliente (MES ISA+35 C)
    inp_mes = {k: np.array([v]) for k, v in casos[-1][1].items()}
    r_eq = mda_eq.execute(inp_mes)
    r_fr = mda_fr.execute(inp_mes)
    print(
        "\nControl MES (shifting vs frozen) -> "
        f"dTt4 = {(r_eq['T_t4'] - r_fr['T_t4']).item():+.3f} K | "
        f"dEGT = {(r_eq['T_t5'] - r_fr['T_t5']).item():+.3f} K | "
        f"dmf = {(r_eq['m_f'] - r_fr['m_f']).item() * 3600.0:+.4f} kg/h"
    )
