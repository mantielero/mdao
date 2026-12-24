from __future__ import annotations

from collections.abc import Iterable, Mapping
from typing import Any

import numpy as np
from CoolProp.CoolProp import PropsSI
from gemseo import create_mda, generate_n2_plot
from gemseo.core.discipline import Discipline

from fase1_apu import APUInlet
from fase1_jacobiano_doe import LoadCompressor


class CoreCompressor(Discipline):
    """Compresor del núcleo de la APU (estaciones t2 -> t3)."""

    def __init__(self, name: str = "CoreCompressor", fluid: str = "Air") -> None:
        super().__init__(name=name)
        self.fluid = fluid

        self.io.input_grammar.update_from_names(
            ["T_t2", "P_t2", "m_core", "pi_c", "eta_c"]
        )
        self.io.output_grammar.update_from_names(
            ["T_t3", "P_t3", "h_t3", "s_t3", "delta_s_c", "W_c"]
        )
        self.io.input_grammar.defaults.update(
            {
                "T_t2": np.array([288.15]),     # K
                "P_t2": np.array([99805.125]),  # Pa
                "m_core": np.array([2.0]),      # kg/s
                "pi_c": np.array([6.0]),        # P_t3 / P_t2
                "eta_c": np.array([0.82]),      # rendimiento isentrópico
            }
        )

    def _run(self, input_data: Mapping[str, Any]) -> dict[str, np.ndarray]:
        T_t2 = input_data["T_t2"].item()
        P_t2 = input_data["P_t2"].item()
        m_core = input_data["m_core"].item()
        pi_c = input_data["pi_c"].item()
        eta_c = input_data["eta_c"].item()

        h_t2 = PropsSI("H", "T", T_t2, "P", P_t2, self.fluid)
        s_t2 = PropsSI("S", "T", T_t2, "P", P_t2, self.fluid)

        P_t3 = P_t2 * pi_c
        h_t3_is = PropsSI("H", "P", P_t3, "S", s_t2, self.fluid)
        h_t3 = h_t2 + (h_t3_is - h_t2) / eta_c

        T_t3 = PropsSI("T", "H", h_t3, "P", P_t3, self.fluid)
        s_t3 = PropsSI("S", "H", h_t3, "P", P_t3, self.fluid)
        W_c = m_core * (h_t3 - h_t2)

        return {
            "T_t3": np.array([T_t3]),
            "P_t3": np.array([P_t3]),
            "h_t3": np.array([h_t3]),
            "s_t3": np.array([s_t3]),
            "delta_s_c": np.array([s_t3 - s_t2]),
            "W_c": np.array([W_c]),
        }


class GeneratorLoad(Discipline):
    """Potencia mecánica en eje requerida por el generador y la caja de engranajes."""

    def __init__(self, name: str = "GeneratorLoad") -> None:
        super().__init__(name=name)
        self.io.input_grammar.update_from_names(["P_elec", "eta_gen", "eta_gb"])
        self.io.output_grammar.update_from_names(["W_gen"])
        self.io.input_grammar.defaults.update(
            {
                "P_elec": np.array([90.0e3]),  # W eléctricos entregados
                "eta_gen": np.array([0.92]),   # rendimiento del generador
                "eta_gb": np.array([0.97]),    # rendimiento de la caja de engranajes
            }
        )

    def _run(self, input_data: Mapping[str, Any]) -> dict[str, np.ndarray]:
        P_elec = input_data["P_elec"].item()
        eta_gen = input_data["eta_gen"].item()
        eta_gb = input_data["eta_gb"].item()
        return {"W_gen": np.array([P_elec / (eta_gen * eta_gb)])}


class ExhaustDuct(Discipline):
    """Conducto/difusor de escape: impone la contrapresión total a la salida de turbina."""

    def __init__(self, name: str = "ExhaustDuct") -> None:
        super().__init__(name=name)
        self.io.input_grammar.update_from_names(["P_0", "pi_exh"])
        self.io.output_grammar.update_from_names(["P_t5"])
        self.io.input_grammar.defaults.update(
            {
                "P_0": np.array([101325.0]),  # Pa
                "pi_exh": np.array([0.97]),   # P_t9 / P_t5
            }
        )

    def _run(self, input_data: Mapping[str, Any]) -> dict[str, np.ndarray]:
        P_0 = input_data["P_0"].item()
        pi_exh = input_data["pi_exh"].item()
        return {"P_t5": np.array([P_0 / pi_exh])}


class Combustor(Discipline):
    """Cámara de combustión 0D (t3 -> t4) con jacobiano analítico en CoolProp."""

    _INPUTS = ("T_t3", "P_t3", "m_core", "T_t4", "pi_b", "eta_b", "LHV")
    _OUTPUTS = ("P_t4", "h_t4", "f", "m_f", "m_4")

    def __init__(self, name: str = "Combustor", fluid: str = "Air") -> None:
        super().__init__(name=name)
        self.fluid = fluid
        # Referencia estándar (298.15 K, 1 atm) para cancelar el offset de CoolProp
        self.h_ref = PropsSI("H", "T", 298.15, "P", 101325.0, self.fluid)

        self.io.input_grammar.update_from_names(self._INPUTS)
        self.io.output_grammar.update_from_names(self._OUTPUTS)
        self.io.input_grammar.defaults.update(
            {
                "T_t3": np.array([520.0]),       # K
                "P_t3": np.array([598830.75]),   # Pa
                "m_core": np.array([2.0]),       # kg/s
                "T_t4": np.array([1100.0]),      # K (variable de acoplamiento)
                "pi_b": np.array([0.96]),        # P_t4 / P_t3
                "eta_b": np.array([0.985]),      # rendimiento de combustión
                "LHV": np.array([43.1e6]),       # J/kg (Jet-A representativo)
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
        alpha_3 = PropsSI(
            "isobaric_expansion_coefficient", "T", T_t3, "P", P_t3, self.fluid
        )

        P_t4 = pi_b * P_t3
        h_t4 = PropsSI("H", "T", T_t4, "P", P_t4, self.fluid)
        cp_4 = PropsSI("CPMASS", "T", T_t4, "P", P_t4, self.fluid)
        v_4 = 1.0 / PropsSI("D", "T", T_t4, "P", P_t4, self.fluid)
        alpha_4 = PropsSI(
            "isobaric_expansion_coefficient", "T", T_t4, "P", P_t4, self.fluid
        )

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

        req_outputs = set(output_names) if output_names else set(self._OUTPUTS)
        req_inputs = set(input_names) if input_names else set(self._INPUTS)
        self._init_jacobian(input_names, output_names)
        for out_name in req_outputs:
            for in_name in req_inputs:
                self.jac[out_name][in_name] = np.array(
                    [[derivs[out_name][in_name]]], dtype=float
                )


class Turbine(Discipline):
    """Turbina de la APU (estaciones t4 -> t5) con jacobiano analítico en CoolProp."""

    _INPUTS = ("T_t4", "P_t4", "m_4", "P_t5", "eta_t")
    _OUTPUTS = ("T_t5", "h_t5", "s_t5", "delta_s_t", "W_t", "pi_t")

    def __init__(self, name: str = "Turbine", fluid: str = "Air") -> None:
        super().__init__(name=name)
        self.fluid = fluid

        self.io.input_grammar.update_from_names(self._INPUTS)
        self.io.output_grammar.update_from_names(self._OUTPUTS)
        self.io.input_grammar.defaults.update(
            {
                "T_t4": np.array([1100.0]),     # K
                "P_t4": np.array([574877.5]),   # Pa
                "m_4": np.array([2.03]),        # kg/s
                "P_t5": np.array([104458.8]),   # Pa
                "eta_t": np.array([0.86]),      # rendimiento isentrópico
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
        alpha_4 = PropsSI(
            "isobaric_expansion_coefficient", "T", T_t4, "P", P_t4, self.fluid
        )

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
        alpha_5 = PropsSI(
            "isobaric_expansion_coefficient", "T", T_t5, "P", P_t5, self.fluid
        )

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

        req_outputs = set(output_names) if output_names else set(self._OUTPUTS)
        req_inputs = set(input_names) if input_names else set(self._INPUTS)
        self._init_jacobian(input_names, output_names)
        for out_name in req_outputs:
            for in_name in req_inputs:
                self.jac[out_name][in_name] = np.array(
                    [[derivs[out_name][in_name]]], dtype=float
                )


class ShaftBalance(Discipline):
    """Balance de potencia del eje único: actualiza T_t4 como punto fijo."""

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
                "W_c": np.array([470.0e3]),        # W
                "W_lc": np.array([155.0e3]),       # W
                "W_gen": np.array([100.0e3]),      # W
                "W_acc": np.array([12.0e3]),       # W (bombas aceite/comb., ventilador)
                "eta_m": np.array([0.98]),         # rendimiento mecánico del eje
                "h_t5": np.array([h_t5_default]),  # J/kg
                "m_4": np.array([2.03]),           # kg/s
                "P_t4": np.array([574877.5]),      # Pa
                "W_t": np.array([752.0e3]),        # W (solo para reportar residuo)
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
        alpha_4 = PropsSI(
            "isobaric_expansion_coefficient", "T", T_t4, "P", P_t4, self.fluid
        )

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

        req_outputs = set(output_names) if output_names else set(self._OUTPUTS)
        req_inputs = set(input_names) if input_names else set(self._INPUTS)
        self._init_jacobian(input_names, output_names)
        for out_name in req_outputs:
            for in_name in req_inputs:
                self.jac[out_name][in_name] = np.array(
                    [[derivs[out_name][in_name]]], dtype=float
                )


class APUPerformance(Discipline):
    """Métricas globales entregadas al avión (neumática + eléctrica neta)."""

    def __init__(self, name: str = "APUPerformance") -> None:
        super().__init__(name=name)
        self.io.input_grammar.update_from_names(
            ["W_lc", "P_elec", "m_f", "LHV"]
        )
        self.io.output_grammar.update_from_names(
            ["W_useful", "SFC_useful", "eta_th_useful"]
        )
        self.io.input_grammar.defaults.update(
            {
                "W_lc": np.array([155.0e3]),
                "P_elec": np.array([90.0e3]),
                "m_f": np.array([0.030]),
                "LHV": np.array([43.1e6]),
            }
        )

    def _run(self, input_data: Mapping[str, Any]) -> dict[str, np.ndarray]:
        W_lc = input_data["W_lc"].item()
        P_elec = input_data["P_elec"].item()
        m_f = input_data["m_f"].item()
        LHV = input_data["LHV"].item()

        W_useful = W_lc + P_elec
        SFC_useful = m_f / W_useful
        eta_th_useful = W_useful / (m_f * LHV)

        return {
            "W_useful": np.array([W_useful]),
            "SFC_useful": np.array([SFC_useful]),
            "eta_th_useful": np.array([eta_th_useful]),
        }


def verificar_jacobianos_acoplados(
    comb: Combustor, turb: Turbine, shaft: ShaftBalance
) -> None:
    # Separamos escalas: ~1e5 (P, W, h), ~4e7 (LHV) y ~O(1)-O(1e3) (T, m, eta)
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
                input_names=["W_c", "W_lc", "W_gen", "W_acc", "h_t5", "P_t4", "W_t"],
                derr_approx="centered_differences",
                step=1.0,
                threshold=1e-5,
            ),
        ]
    )
    print(
        f"Check jacobianos -> Combustor: {ok_comb} | "
        f"Turbine: {ok_turb} | ShaftBalance: {ok_shaft}"
    )


def construir_mda_apu():
    inlet = APUInlet()
    lc = LoadCompressor()
    cc = CoreCompressor()
    gen = GeneratorLoad()
    exh = ExhaustDuct()
    comb = Combustor()
    turb = Turbine()
    shaft = ShaftBalance()
    perf = APUPerformance()

    disciplines = [inlet, lc, cc, gen, exh, comb, turb, shaft, perf]
    verificar_jacobianos_acoplados(comb, turb, shaft)

    # Diagrama N2: muestra qué bloques quedan fuera y cuáles entran en el bucle Newton
    generate_n2_plot(
        disciplines, file_path="apu_n2_diagram.png", save=True, show=False
    )

    mda = create_mda(
        "MDAChain",
        disciplines=disciplines,
        inner_mda_name="MDANewtonRaphson",
        tolerance=1e-9,
        max_mda_iter=30,
    )
    return mda


if __name__ == "__main__":
    mda = construir_mda_apu()

    casos = [
        (
            "Tierra ISA - Solo eléctrico (No Bleed)",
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

    print(
        f"\n{'Caso':<41} {'Tt4 [C]':>8} {'EGT [C]':>8} {'mf [kg/h]':>10} "
        f"{'W_t [kW]':>9} {'SFC [kg/kWh]':>13} {'eta_th':>7}"
    )
    print("-" * 102)
    for nombre, params in casos:
        input_data = {k: np.array([v]) for k, v in params.items()}
        res = mda.execute(input_data)

        tt4_c = res["T_t4"].item() - 273.15
        egt_c = res["T_t5"].item() - 273.15
        mf_kgh = res["m_f"].item() * 3600.0
        wt_kw = res["W_t"].item() / 1e3
        sfc_kwh = res["SFC_useful"].item() * 3.6e6
        eta_th = res["eta_th_useful"].item() * 100.0
        residuo_w = res["shaft_residual"].item()

        print(
            f"{nombre:<41} {tt4_c:8.1f} {egt_c:8.1f} {mf_kgh:10.1f} "
            f"{wt_kw:9.1f} {sfc_kwh:13.3f} {eta_th:6.1f}%"
        )
        for sub_mda in mda.inner_mdas:
            hist = getattr(sub_mda, "residual_history", None)
            if hist:
                print(
                    f"   -> {sub_mda.name}: {len(hist)} iter | "
                    f"residuo MDA = {hist[-1]:.2e} | residuo eje = {residuo_w:.2e} W"
                )
            else:
                print(
                    f"   -> {sub_mda.name}: residuo eje = {residuo_w:.2e} W"
                )
