from __future__ import annotations

from collections.abc import Iterable, Mapping
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
from CoolProp.CoolProp import PropsSI
from gemseo import create_mda, generate_n2_plot
from gemseo.core.discipline import Discipline

from fase1_apu import APUInlet
from fase1_jacobiano_doe import LoadCompressor
from fase2_apu_mda import APUPerformance, ExhaustDuct, GeneratorLoad
from fase3_cantera_apu import (
    CanteraCombustor,
    CanteraShaftBalance,
    JetAMixture,
    construir_mda_apu_cantera,
)


def isa_atmosphere(altitude_m: float, dT_isa: float = 0.0) -> tuple[float, float]:
    """Atmósfera ISA troposférica (0–11 km) con desviación térmica dT_isa [K]."""
    T_isa = 288.15 - 0.0065 * altitude_m
    P_0 = 101325.0 * (T_isa / 288.15) ** 5.255877
    return T_isa + dT_isa, P_0


class CentrifugalCompressorMap(Discipline):
    """Mapa sintético de compresor centrífugo de APU con inversión exacta beta(pi_c, n_c)."""

    _INPUTS = ("T_t2", "P_t2", "N_rel", "pi_c")
    _OUTPUTS = (
        "m_core", "T_t3", "P_t3", "h_t3", "s_t3", "delta_s_c", "W_c",
        "eta_c", "beta_c", "n_c", "m_c_corr_rel", "SM",
    )

    def __init__(
        self,
        T_t2_d: float = 288.15,
        P_t2_d: float = 99805.125,
        m_core_d: float = 2.0,
        pi_c_d: float = 6.0,
        eta_c_d: float = 0.82,
        k_s: float = 0.10,
        fluid: str = "Air",
        name: str = "CentrifugalCompressorMap",
    ) -> None:
        super().__init__(name=name)
        self.T_t2_d = T_t2_d
        self.P_t2_d = P_t2_d
        self.m_core_d = m_core_d
        self.pi_c_d = pi_c_d
        self.eta_c_d = eta_c_d
        self.k_s = k_s
        self.fluid = fluid
        # Coeficiente de presión para que pi_ref(n_c = 1.0) == pi_c_d exacto
        self.C_pi = pi_c_d ** (1.0 / 3.5) - 1.0

        self.io.input_grammar.update_from_names(self._INPUTS)
        self.io.output_grammar.update_from_names(self._OUTPUTS)
        self.io.input_grammar.defaults.update(
            {
                "T_t2": np.array([T_t2_d]),
                "P_t2": np.array([P_t2_d]),
                "N_rel": np.array([1.0]),
                "pi_c": np.array([pi_c_d]),
            }
        )

    def evaluate_map_point(self, n_c: float, beta_c: float) -> tuple[float, float, float, float]:
        """Utilidad para graficar el mapa: devuelve (pi_c, m_c_corr_rel, eta_c, SM)."""
        pi_ref = (1.0 + self.C_pi * n_c**2) ** 3.5
        pi_min = 1.0 + 0.82 * (pi_ref - 1.0)
        pi_surge = 1.0 + 1.18 * (pi_ref - 1.0)
        pi_c = pi_min + beta_c * (pi_surge - pi_min)

        m_corr_rel = (n_c**1.25) * (1.0 - self.k_s * beta_c**2) / (1.0 - 0.25 * self.k_s)
        eta_raw = self.eta_c_d * (
            1.0 - 0.28 * (beta_c - 0.50) ** 2 - 1.20 * (n_c - 1.0) ** 2
        )
        eta_c = max(eta_raw, 0.35)
        sm = 100.0 * (
            (pi_surge / pi_c) * (1.0 - self.k_s * beta_c**2) / (1.0 - self.k_s) - 1.0
        )
        return pi_c, m_corr_rel, eta_c, sm

    def _run(self, input_data: Mapping[str, Any]) -> dict[str, np.ndarray]:
        T_t2 = input_data["T_t2"].item()
        P_t2 = input_data["P_t2"].item()
        N_rel = input_data["N_rel"].item()
        pi_c = input_data["pi_c"].item()

        theta_2 = T_t2 / self.T_t2_d
        delta_2 = P_t2 / self.P_t2_d
        sqrt_theta = np.sqrt(theta_2)
        n_c = N_rel / sqrt_theta

        pi_ref = (1.0 + self.C_pi * n_c**2) ** 3.5
        pi_min = 1.0 + 0.82 * (pi_ref - 1.0)
        pi_surge = 1.0 + 1.18 * (pi_ref - 1.0)
        beta_c = (pi_c - pi_min) / (pi_surge - pi_min)

        m_corr_rel = (n_c**1.25) * (1.0 - self.k_s * beta_c**2) / (1.0 - 0.25 * self.k_s)
        m_core = self.m_core_d * m_corr_rel * (delta_2 / sqrt_theta)

        eta_raw = self.eta_c_d * (
            1.0 - 0.28 * (beta_c - 0.50) ** 2 - 1.20 * (n_c - 1.0) ** 2
        )
        eta_c = max(eta_raw, 0.35)
        sm = 100.0 * (
            (pi_surge / pi_c) * (1.0 - self.k_s * beta_c**2) / (1.0 - self.k_s) - 1.0
        )

        # Compresión real con CoolProp
        h_t2 = PropsSI("H", "T", T_t2, "P", P_t2, self.fluid)
        s_t2 = PropsSI("S", "T", T_t2, "P", P_t2, self.fluid)
        P_t3 = P_t2 * pi_c
        h_t3_is = PropsSI("H", "P", P_t3, "S", s_t2, self.fluid)
        delta_h = (h_t3_is - h_t2) / eta_c
        h_t3 = h_t2 + delta_h
        T_t3 = PropsSI("T", "H", h_t3, "P", P_t3, self.fluid)
        s_t3 = PropsSI("S", "H", h_t3, "P", P_t3, self.fluid)
        W_c = m_core * delta_h

        return {
            "m_core": np.array([m_core]),
            "T_t3": np.array([T_t3]),
            "P_t3": np.array([P_t3]),
            "h_t3": np.array([h_t3]),
            "s_t3": np.array([s_t3]),
            "delta_s_c": np.array([s_t3 - s_t2]),
            "W_c": np.array([W_c]),
            "eta_c": np.array([eta_c]),
            "beta_c": np.array([beta_c]),
            "n_c": np.array([n_c]),
            "m_c_corr_rel": np.array([m_corr_rel]),
            "SM": np.array([sm]),
        }

    def _compute_jacobian(
        self,
        input_names: Iterable[str] = (),
        output_names: Iterable[str] = (),
    ) -> None:
        data = self.io.data
        T_t2 = data["T_t2"].item()
        P_t2 = data["P_t2"].item()
        N_rel = data["N_rel"].item()
        pi_c = data["pi_c"].item()

        theta_2 = T_t2 / self.T_t2_d
        delta_2 = P_t2 / self.P_t2_d
        sqrt_theta = np.sqrt(theta_2)
        n_c = N_rel / sqrt_theta

        dn_c = {x: 0.0 for x in self._INPUTS}
        dn_c["T_t2"] = -0.5 * n_c / T_t2
        dn_c["N_rel"] = 1.0 / sqrt_theta

        base = 1.0 + self.C_pi * n_c**2
        pi_ref = base**3.5
        dpi_ref_dn = 7.0 * self.C_pi * n_c * (base**2.5)
        pi_min = 1.0 + 0.82 * (pi_ref - 1.0)
        pi_surge = 1.0 + 1.18 * (pi_ref - 1.0)
        delta_pi = pi_surge - pi_min
        beta_c = (pi_c - pi_min) / delta_pi

        dpi_surge = {x: 1.18 * dpi_ref_dn * dn_c[x] for x in self._INPUTS}
        dbeta_c = {
            x: (-0.82 - 0.36 * beta_c) * dpi_ref_dn * dn_c[x] / delta_pi
            for x in self._INPUTS
        }
        dbeta_c["pi_c"] += 1.0 / delta_pi

        shape_num = 1.0 - self.k_s * beta_c**2
        shape_den = 1.0 - 0.25 * self.k_s
        m_corr_rel = (n_c**1.25) * shape_num / shape_den
        dm_corr_rel = {
            x: m_corr_rel
            * (1.25 * dn_c[x] / n_c - 2.0 * self.k_s * beta_c * dbeta_c[x] / shape_num)
            for x in self._INPUTS
        }

        m_core = self.m_core_d * m_corr_rel * (delta_2 / sqrt_theta)
        dm_core = {
            x: self.m_core_d * (delta_2 / sqrt_theta) * dm_corr_rel[x]
            for x in self._INPUTS
        }
        dm_core["T_t2"] -= 0.5 * m_core / T_t2
        dm_core["P_t2"] += m_core / P_t2

        eta_raw = self.eta_c_d * (
            1.0 - 0.28 * (beta_c - 0.50) ** 2 - 1.20 * (n_c - 1.0) ** 2
        )
        if eta_raw > 0.35:
            eta_c = eta_raw
            deta_c = {
                x: self.eta_c_d
                * (-0.56 * (beta_c - 0.50) * dbeta_c[x] - 2.40 * (n_c - 1.0) * dn_c[x])
                for x in self._INPUTS
            }
        else:
            eta_c = 0.35
            deta_c = {x: 0.0 for x in self._INPUTS}

        r_sm = (pi_surge / pi_c) * shape_num / (1.0 - self.k_s)
        dSM = {
            x: 100.0
            * r_sm
            * (
                dpi_surge[x] / pi_surge
                - (1.0 / pi_c if x == "pi_c" else 0.0)
                - 2.0 * self.k_s * beta_c * dbeta_c[x] / shape_num
            )
            for x in self._INPUTS
        }

        # Derivadas termodinámicas exactas en CoolProp (identidades de Gibbs/Maxwell)
        h_t2 = PropsSI("H", "T", T_t2, "P", P_t2, self.fluid)
        s_t2 = PropsSI("S", "T", T_t2, "P", P_t2, self.fluid)
        cp_t2 = PropsSI("CPMASS", "T", T_t2, "P", P_t2, self.fluid)
        v_t2 = 1.0 / PropsSI("D", "T", T_t2, "P", P_t2, self.fluid)
        alpha_t2 = PropsSI(
            "isobaric_expansion_coefficient", "T", T_t2, "P", P_t2, self.fluid
        )

        dh_t2 = {x: 0.0 for x in self._INPUTS}
        dh_t2["T_t2"] = cp_t2
        dh_t2["P_t2"] = v_t2 * (1.0 - alpha_t2 * T_t2)
        ds_t2 = {x: 0.0 for x in self._INPUTS}
        ds_t2["T_t2"] = cp_t2 / T_t2
        ds_t2["P_t2"] = -alpha_t2 * v_t2

        P_t3 = P_t2 * pi_c
        dP_t3 = {x: 0.0 for x in self._INPUTS}
        dP_t3["P_t2"] = pi_c
        dP_t3["pi_c"] = P_t2

        h_t3_is = PropsSI("H", "P", P_t3, "S", s_t2, self.fluid)
        T_t3_is = PropsSI("T", "P", P_t3, "S", s_t2, self.fluid)
        v_t3_is = 1.0 / PropsSI("D", "P", P_t3, "S", s_t2, self.fluid)
        dh_t3_is = {x: v_t3_is * dP_t3[x] + T_t3_is * ds_t2[x] for x in self._INPUTS}

        delta_h = (h_t3_is - h_t2) / eta_c
        ddelta_h = {
            x: (dh_t3_is[x] - dh_t2[x]) / eta_c - (delta_h / eta_c) * deta_c[x]
            for x in self._INPUTS
        }
        dh_t3 = {x: dh_t2[x] + ddelta_h[x] for x in self._INPUTS}

        h_t3 = h_t2 + delta_h
        T_t3 = PropsSI("T", "H", h_t3, "P", P_t3, self.fluid)
        cp_t3 = PropsSI("CPMASS", "T", T_t3, "P", P_t3, self.fluid)
        v_t3 = 1.0 / PropsSI("D", "T", T_t3, "P", P_t3, self.fluid)
        alpha_t3 = PropsSI(
            "isobaric_expansion_coefficient", "T", T_t3, "P", P_t3, self.fluid
        )

        dT_t3 = {
            x: (dh_t3[x] - v_t3 * (1.0 - alpha_t3 * T_t3) * dP_t3[x]) / cp_t3
            for x in self._INPUTS
        }
        ds_t3 = {x: (dh_t3[x] - v_t3 * dP_t3[x]) / T_t3 for x in self._INPUTS}
        ddelta_s_c = {x: ds_t3[x] - ds_t2[x] for x in self._INPUTS}
        dW_c = {x: delta_h * dm_core[x] + m_core * ddelta_h[x] for x in self._INPUTS}

        derivs = {
            "m_core": dm_core,
            "T_t3": dT_t3,
            "P_t3": dP_t3,
            "h_t3": dh_t3,
            "s_t3": ds_t3,
            "delta_s_c": ddelta_s_c,
            "W_c": dW_c,
            "eta_c": deta_c,
            "beta_c": dbeta_c,
            "n_c": dn_c,
            "m_c_corr_rel": dm_corr_rel,
            "SM": dSM,
        }
        req_outputs = set(output_names) if output_names else set(self._OUTPUTS)
        req_inputs = set(input_names) if input_names else set(self._INPUTS)
        self._init_jacobian(input_names, output_names)
        for out_name in req_outputs:
            for in_name in req_inputs:
                self.jac[out_name][in_name] = np.array(
                    [[derivs[out_name][in_name]]], dtype=float
                )


class CanteraTurbineMap(Discipline):
    """Turbina en Cantera con elipse de Stodola y mapa eta_t(nu_rel)."""

    _INPUTS = ("T_t4", "P_t4", "m_4", "P_t5", "f", "N_rel")
    _OUTPUTS = (
        "T_t5", "h_t5", "s_t5", "delta_s_t", "W_t",
        "pi_t", "eta_t", "m_4_map", "flow_residual",
    )

    def __init__(
        self,
        mix: JetAMixture,
        m_4_d: float,
        P_t4_d: float,
        T_t4_d: float,
        P_t5_d: float,
        eta_t_d: float = 0.86,
        equilibrium: bool = True,
        name: str = "CanteraTurbineMap",
    ) -> None:
        super().__init__(name=name)
        self.mix = mix
        self.m_4_d = m_4_d
        self.P_t4_d = P_t4_d
        self.T_t4_d = T_t4_d
        self.P_t5_d = P_t5_d
        self.pi_t_d = P_t4_d / P_t5_d
        self.eta_t_d = eta_t_d
        self.equilibrium = equilibrium
        self.w4_corr_d = m_4_d * np.sqrt(T_t4_d) / P_t4_d
        self._phi_d = np.sqrt(1.0 - self.pi_t_d**-2)
        self._q_d = 1.0 - self.pi_t_d**-0.25

        self.io.input_grammar.update_from_names(self._INPUTS)
        self.io.output_grammar.update_from_names(self._OUTPUTS)
        self.io.input_grammar.defaults.update(
            {
                "T_t4": np.array([T_t4_d]),
                "P_t4": np.array([P_t4_d]),
                "m_4": np.array([m_4_d]),
                "P_t5": np.array([P_t5_d]),
                "f": np.array([0.0154]),
                "N_rel": np.array([1.0]),
            }
        )

    def _eval_turbine_map(
        self,
        T_t4: float,
        P_t4: float,
        m_4: float,
        P_t5: float,
        f: float,
        N_rel: float,
    ) -> tuple[dict[str, float], dict[str, float]]:
        pi_t = P_t4 / P_t5
        pi_t_safe = max(pi_t, 1.05)

        # Capacidad de paso (elipse de Stodola)
        phi_rel = np.sqrt(1.0 - pi_t_safe**-2) / self._phi_d
        m_4_map = self.w4_corr_d * phi_rel * P_t4 / np.sqrt(T_t4)
        flow_residual = m_4 - m_4_map

        # Rendimiento en función de la relación de velocidades de álabe
        n_t = N_rel / np.sqrt(T_t4 / self.T_t4_d)
        q_val = 1.0 - pi_t_safe**-0.25
        nu_rel = n_t * np.sqrt(self._q_d / q_val)
        eta_raw = self.eta_t_d * (1.0 - 0.55 * (nu_rel - 1.0) ** 2)
        eta_t = max(eta_raw, 0.45)

        # Expansión real en Cantera
        gas = self.mix.set_state(T_t4, P_t4, f, self.equilibrium)
        h_t4 = gas.enthalpy_mass
        s_t4 = gas.entropy_mass
        cp_4 = gas.cp_mass
        v_4 = 1.0 / gas.density_mass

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
            "T_t5": T_t5,
            "h_t5": h_t5,
            "s_t5": s_t5,
            "delta_s_t": s_t5 - s_t4,
            "W_t": W_t,
            "pi_t": pi_t,
            "eta_t": eta_t,
            "m_4_map": m_4_map,
            "flow_residual": flow_residual,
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
            "pi_t_safe": pi_t_safe,
            "q_val": q_val,
            "nu_rel": nu_rel,
            "eta_raw": eta_raw,
        }
        return outputs, aux

    def _run(self, input_data: Mapping[str, Any]) -> dict[str, np.ndarray]:
        outs, _ = self._eval_turbine_map(
            input_data["T_t4"].item(),
            input_data["P_t4"].item(),
            input_data["m_4"].item(),
            input_data["P_t5"].item(),
            input_data["f"].item(),
            input_data["N_rel"].item(),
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
        f = data["f"].item()
        N_rel = data["N_rel"].item()

        outs, aux = self._eval_turbine_map(T_t4, P_t4, m_4, P_t5, f, N_rel)
        pi_t = aux["pi_t_safe"]
        m_4_map = outs["m_4_map"]
        eta_t = outs["eta_t"]
        T_t5 = outs["T_t5"]

        dpi_t = {x: 0.0 for x in self._INPUTS}
        dpi_t["P_t4"] = 1.0 / P_t5
        dpi_t["P_t5"] = -P_t4 / (P_t5**2)

        dm_4_map = {x: 0.0 for x in self._INPUTS}
        dm_4_map["P_t4"] = m_4_map * (pi_t**2) / (P_t4 * (pi_t**2 - 1.0))
        dm_4_map["P_t5"] = -m_4_map / (P_t5 * (pi_t**2 - 1.0))
        dm_4_map["T_t4"] = -0.5 * m_4_map / T_t4
        dflow_res = {x: -dm_4_map[x] for x in self._INPUTS}
        dflow_res["m_4"] += 1.0

        deta_t = {x: 0.0 for x in self._INPUTS}
        if aux["eta_raw"] > 0.45:
            q_val = aux["q_val"]
            nu_rel = aux["nu_rel"]
            dln_q = (0.25 * (pi_t**-1.25) / q_val)
            dln_nu = {x: -0.5 * dln_q * dpi_t[x] for x in self._INPUTS}
            dln_nu["N_rel"] += 1.0 / N_rel
            dln_nu["T_t4"] -= 0.5 / T_t4
            factor = -1.10 * self.eta_t_d * (nu_rel - 1.0) * nu_rel
            deta_t = {x: factor * dln_nu[x] for x in self._INPUTS}

        dh_t4 = {x: 0.0 for x in self._INPUTS}
        dh_t4["T_t4"] = aux["cp_4"]
        ds_t4 = {x: 0.0 for x in self._INPUTS}
        ds_t4["T_t4"] = aux["cp_4"] / T_t4
        ds_t4["P_t4"] = -aux["v_4"] / T_t4

        dP_t5 = {x: 0.0 for x in self._INPUTS}
        dP_t5["P_t5"] = 1.0
        dh_t5_is = {
            x: aux["v_t5_is"] * dP_t5[x] + aux["T_t5_is"] * ds_t4[x]
            for x in self._INPUTS
        }
        ddelta_h = {
            x: eta_t * (dh_t4[x] - dh_t5_is[x]) + aux["delta_h_is"] * deta_t[x]
            for x in self._INPUTS
        }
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
            "eta_t": deta_t,
            "m_4_map": dm_4_map,
            "flow_residual": dflow_res,
        }

        # Sensibilidad exacta respecto a f (salto de entalpía de formación en Cantera)
        df_step = min(1e-5, 0.5 * f) if f > 1e-7 else 1e-5
        if f > 1e-7:
            out_p, _ = self._eval_turbine_map(T_t4, P_t4, m_4, P_t5, f + df_step, N_rel)
            out_m, _ = self._eval_turbine_map(T_t4, P_t4, m_4, P_t5, f - df_step, N_rel)
            for out_name in self._OUTPUTS:
                derivs[out_name]["f"] = (out_p[out_name] - out_m[out_name]) / (2.0 * df_step)
        else:
            out_p, _ = self._eval_turbine_map(T_t4, P_t4, m_4, P_t5, f + df_step, N_rel)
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


class FlowBalance(Discipline):
    """Continuidad compresor <-> turbina actualizando pi_c (sin autodependencia)."""

    _INPUTS = ("m_4", "m_4_map", "P_t4", "pi_b", "P_t2")
    _OUTPUTS = ("pi_c", "flow_error_rel")

    def __init__(self, name: str = "FlowBalance") -> None:
        super().__init__(name=name)
        self.io.input_grammar.update_from_names(self._INPUTS)
        self.io.output_grammar.update_from_names(self._OUTPUTS)
        self.io.input_grammar.defaults.update(
            {
                "m_4": np.array([2.03]),
                "m_4_map": np.array([2.03]),
                "P_t4": np.array([574877.5]),
                "pi_b": np.array([0.96]),
                "P_t2": np.array([99805.125]),
            }
        )

    def _run(self, input_data: Mapping[str, Any]) -> dict[str, np.ndarray]:
        m_4 = input_data["m_4"].item()
        m_4_map = input_data["m_4_map"].item()
        P_t4 = input_data["P_t4"].item()
        pi_b = input_data["pi_b"].item()
        P_t2 = input_data["P_t2"].item()

        pi_c = (P_t4 / (pi_b * P_t2)) * (m_4 / m_4_map)
        flow_error_rel = (m_4 - m_4_map) / m_4_map

        return {
            "pi_c": np.array([pi_c]),
            "flow_error_rel": np.array([flow_error_rel]),
        }

    def _compute_jacobian(
        self,
        input_names: Iterable[str] = (),
        output_names: Iterable[str] = (),
    ) -> None:
        data = self.io.data
        m_4 = data["m_4"].item()
        m_4_map = data["m_4_map"].item()
        P_t4 = data["P_t4"].item()
        pi_b = data["pi_b"].item()
        P_t2 = data["P_t2"].item()

        pi_c = (P_t4 / (pi_b * P_t2)) * (m_4 / m_4_map)
        derivs = {
            "pi_c": {
                "m_4": pi_c / m_4,
                "m_4_map": -pi_c / m_4_map,
                "P_t4": pi_c / P_t4,
                "pi_b": -pi_c / pi_b,
                "P_t2": -pi_c / P_t2,
            },
            "flow_error_rel": {
                "m_4": 1.0 / m_4_map,
                "m_4_map": -m_4 / (m_4_map**2),
                "P_t4": 0.0,
                "pi_b": 0.0,
                "P_t2": 0.0,
            },
        }
        req_outputs = set(output_names) if output_names else set(self._OUTPUTS)
        req_inputs = set(input_names) if input_names else set(self._INPUTS)
        self._init_jacobian(input_names, output_names)
        for out_name in req_outputs:
            for in_name in req_inputs:
                self.jac[out_name][in_name] = np.array(
                    [[derivs[out_name][in_name]]], dtype=float
                )


def verificar_jacobianos_offdesign(
    cc: CentrifugalCompressorMap,
    turb: CanteraTurbineMap,
    fb: FlowBalance,
) -> None:
    ok_cc = all(
        [
            cc.check_jacobian(
                input_names=["T_t2", "N_rel", "pi_c"],
                derr_approx="centered_differences",
                step=1e-4,
                threshold=1e-5,
            ),
            cc.check_jacobian(
                input_names=["P_t2"],
                derr_approx="centered_differences",
                step=1.0,
                threshold=1e-5,
            ),
        ]
    )
    ok_turb = all(
        [
            turb.check_jacobian(
                input_names=["T_t4", "m_4", "N_rel"],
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
    ok_fb = all(
        [
            fb.check_jacobian(
                input_names=["m_4", "m_4_map", "pi_b"],
                derr_approx="centered_differences",
                step=1e-4,
                threshold=1e-5,
            ),
            fb.check_jacobian(
                input_names=["P_t4", "P_t2"],
                derr_approx="centered_differences",
                step=1.0,
                threshold=1e-5,
            ),
        ]
    )
    print(
        f"Check jacobianos Off-Design -> CompMap: {ok_cc} | "
        f"TurbMap: {ok_turb} | FlowBalance: {ok_fb}"
    )


def graficar_mapa_offdesign(
    cc: CentrifugalCompressorMap, resultados: list[dict[str, float]]
) -> None:
    fig, ax = plt.subplots(figsize=(9.5, 6.2))

    # Malla de contornos de rendimiento iso-eta_c
    n_grid = np.linspace(0.90, 1.10, 80)
    b_grid = np.linspace(0.0, 1.0, 60)
    m_mat = np.zeros((len(n_grid), len(b_grid)))
    pi_mat = np.zeros_like(m_mat)
    eta_mat = np.zeros_like(m_mat)
    for i, nc in enumerate(n_grid):
        for j, bc in enumerate(b_grid):
            pi_mat[i, j], m_mat[i, j], eta_mat[i, j], _ = cc.evaluate_map_point(nc, bc)

    cf = ax.contourf(m_mat, pi_mat, eta_mat * 100.0, levels=14, cmap="viridis", alpha=0.35)
    cbar = fig.colorbar(cf, ax=ax)
    cbar.set_label(r"Rendimiento isentrópico  [%]")

    # Líneas de velocidad corregida fija
    betas = np.linspace(0.0, 1.0, 40)
    for nc in (0.90, 0.944, 1.00, 1.05, 1.07, 1.10):
        pts = [cc.evaluate_map_point(nc, b) for b in betas]
        pi_l = [p[0] for p in pts]
        m_l = [p[1] for p in pts]
        lw = 1.8 if abs(nc - 1.00) < 1e-3 else 1.1
        ax.plot(m_l, pi_l, color="black", linewidth=lw, alpha=0.75)
        ax.text(m_l[0] + 0.006, pi_l[0] - 0.05, f"{nc*100:.1f}%", fontsize=7.5)

    # Líneas límite: bombeo (beta=1) y bloqueo (beta=0)
    surge_pts = [cc.evaluate_map_point(nc, 1.0) for nc in n_grid]
    choke_pts = [cc.evaluate_map_point(nc, 0.0) for nc in n_grid]
    ax.plot(
        [p[1] for p in surge_pts], [p[0] for p in surge_pts],
        color="crimson", linestyle="--", linewidth=2.0, label=r"Línea de bombeo ()",
    )
    ax.plot(
        [p[1] for p in choke_pts], [p[0] for p in choke_pts],
        color="navy", linestyle=":", linewidth=1.6, label=r"Bloqueo / Choke ()",
    )

    # Puntos convergidos en GEMSEO + Cantera
    colores = ["#1f77b4", "#2ca02c", "#d62728", "#9467bd", "#ff7f0e"]
    offsets = [(-0.075, 0.16), (0.012, -0.18), (-0.085, 0.18), (0.012, -0.18), (-0.085, 0.18)]
    for idx, res in enumerate(resultados):
        marker = "*" if "DP:" in res["etiqueta"] else "o"
        size = 150 if marker == "*" else 75
        ax.scatter(
            res["m_c_corr_rel"], res["pi_c"],
            s=size, color=colores[idx % len(colores)], edgecolor="black",
            zorder=5, marker=marker,
        )
        dx, dy = offsets[idx % len(offsets)]
        ax.annotate(
            res["corto"],
            xy=(res["m_c_corr_rel"], res["pi_c"]),
            xytext=(res["m_c_corr_rel"] + dx, res["pi_c"] + dy),
            fontsize=8, fontweight="bold",
            arrowprops={"arrowstyle": "->", "lw": 0.7, "color": "0.35"},
        )

    ax.set_xlabel(r"Gasto másico corregido relativo  [-]")
    ax.set_ylabel(r"Relación de compresión  [-]")
    ax.set_title("Mapa Off-Design del compresor del núcleo (APU monoeje, GEMSEO + Cantera)")
    ax.legend(loc="upper left", fontsize=8.5)
    ax.grid(True, alpha=0.25)
    fig.tight_layout()
    fig.savefig("mapa_apu_offdesign.png", dpi=150)
    plt.show()


if __name__ == "__main__":
    # 1. Anclaje exacto al punto de diseño de la Fase 3 (Tierra ISA, ECS nominal + 90 kW)
    mix = JetAMixture()
    mda_dp, _, _, _ = construir_mda_apu_cantera(mix, equilibrium=True)
    dp_in = {
        "T_0": np.array([288.15]), "P_0": np.array([101325.0]), "M_0": np.array([0.0]),
        "m_core": np.array([2.0]), "m_bleed": np.array([1.0]), "P_elec": np.array([90.0e3]),
    }
    res_dp = mda_dp.execute(dp_in)

    # 2. Construcción de la MDA Off-Design (sin m_core ni pi_c fijos)
    cc_map = CentrifugalCompressorMap(
        T_t2_d=res_dp["T_t2"].item(),
        P_t2_d=res_dp["P_t2"].item(),
        m_core_d=2.0,
        pi_c_d=6.0,
        eta_c_d=0.82,
    )
    turb_map = CanteraTurbineMap(
        mix=mix,
        m_4_d=res_dp["m_4"].item(),
        P_t4_d=res_dp["P_t4"].item(),
        T_t4_d=res_dp["T_t4"].item(),
        P_t5_d=res_dp["P_t5"].item(),
        eta_t_d=0.86,
        equilibrium=True,
    )
    fb = FlowBalance()
    verificar_jacobianos_offdesign(cc_map, turb_map, fb)

    disciplines = [
        APUInlet(),
        LoadCompressor(),
        GeneratorLoad(),
        ExhaustDuct(),
        cc_map,
        CanteraCombustor(mix=mix, equilibrium=True),
        turb_map,
        fb,
        CanteraShaftBalance(mix=mix, equilibrium=True),
        APUPerformance(),
    ]
    generate_n2_plot(disciplines, file_path="apu_offdesign_n2.png", save=True, show=False)

    mda_od = create_mda(
        "MDAChain",
        disciplines=disciplines,
        inner_mda_name="MDANewtonRaphson",
        tolerance=1e-9,
        max_mda_iter=40,
    )

    # 3. Envolvente de casos Off-Design (N_rel = 1.0 constante en APU monoeje)
    # Nota: el LoadCompressor mantiene demanda (m_bleed, pi_lc=3.5); en vuelo alto se reduce bleed.
    casos = [
        ("DP: Tierra ISA ECS + 90 kW", "DP ISA", 0.0, 0.0, 0.0, 1.0, 90.0e3),
        ("Tierra ISA No Bleed + 90 kW", "No Bleed", 0.0, 0.0, 0.0, 0.0, 90.0e3),
        ("Tierra ISA+35 C MES (1.3+40kW)", "MES +35 C", 0.0, 35.0, 0.0, 1.3, 40.0e3),
        ("Vuelo 6 km ISA M=0.5 (0.5+60kW)", "6 km M=0.5", 6000.0, 0.0, 0.5, 0.5, 60.0e3),
        ("Vuelo 9 km ISA M=0.7 (0.35+60kW)", "9 km M=0.7", 9000.0, 0.0, 0.7, 0.35, 60.0e3),
    ]

    print(
        f"\n{'Caso':<33} {'n_c%':>6} {'mc':>5} {'pi_c':>5} {'beta':>5} {'SM%':>5} "
        f"{'Tt4[C]':>7} {'EGT[C]':>7} {'mf[kg/h]':>8} {'it':>3}"
    )
    print("-" * 98)

    resultados: list[dict[str, float]] = []
    for nombre, corto, alt, dt, mach, mb, pe in casos:
        T_0, P_0 = isa_atmosphere(alt, dT_isa=dt)
        inp = {
            "T_0": np.array([T_0]),
            "P_0": np.array([P_0]),
            "M_0": np.array([mach]),
            "N_rel": np.array([1.0]),
            "m_bleed": np.array([mb]),
            "P_elec": np.array([pe]),
            "pi_c": np.array([6.0]),
            "T_t4": np.array([res_dp["T_t4"].item()]),
        }
        r = mda_od.execute(inp)
        n_iter = sum(
            len(getattr(sm, "residual_history", ())) for sm in mda_od.inner_mdas
        )

        row = {
            "etiqueta": nombre,
            "corto": corto,
            "n_c": r["n_c"].item(),
            "m_core": r["m_core"].item(),
            "m_c_corr_rel": r["m_c_corr_rel"].item(),
            "pi_c": r["pi_c"].item(),
            "beta_c": r["beta_c"].item(),
            "SM": r["SM"].item(),
            "T_t4_C": r["T_t4"].item() - 273.15,
            "EGT_C": r["T_t5"].item() - 273.15,
            "mf_kgh": r["m_f"].item() * 3600.0,
            "flow_err": r["flow_error_rel"].item(),
        }
        resultados.append(row)
        print(
            f"{nombre:<33} {row['n_c']*100:6.1f} {row['m_core']:5.2f} {row['pi_c']:5.2f} "
            f"{row['beta_c']:5.2f} {row['SM']:5.1f} {row['T_t4_C']:7.1f} {row['EGT_C']:7.1f} "
            f"{row['mf_kgh']:8.1f} {n_iter:3d}"
        )

    # Comparación directa MES ISA+35 C: Fase 3 (caudal fijo) vs Fase 4 (Off-Design)
    T_mes, P_mes = isa_atmosphere(0.0, dT_isa=35.0)
    r_f3_mes = mda_dp.execute({
        "T_0": np.array([T_mes]), "P_0": np.array([P_mes]), "M_0": np.array([0.0]),
        "m_core": np.array([2.0]), "m_bleed": np.array([1.3]), "P_elec": np.array([40.0e3]),
    })
    r_f4_mes = resultados[2]
    print(
        "\nImpacto real Off-Design en MES ISA+35 C (Fase 4 vs Fase 3 con m_core=2.0 fijo):"
        f"\n  m_core: {2.0:.2f} -> {r_f4_mes['m_core']:.2f} kg/s | pi_c: 6.00 -> {r_f4_mes['pi_c']:.2f}"
        f"\n  T_t4:   {r_f3_mes['T_t4'].item()-273.15:.1f} -> {r_f4_mes['T_t4_C']:.1f} C "
        f"({r_f4_mes['T_t4_C'] - (r_f3_mes['T_t4'].item()-273.15):+.1f} K)"
        f"\n  EGT:    {r_f3_mes['T_t5'].item()-273.15:.1f} -> {r_f4_mes['EGT_C']:.1f} C "
        f"({r_f4_mes['EGT_C'] - (r_f3_mes['T_t5'].item()-273.15):+.1f} K)"
        f"\n  mf:     {r_f3_mes['m_f'].item()*3600:.1f} -> {r_f4_mes['mf_kgh']:.1f} kg/h"
    )

    graficar_mapa_offdesign(cc_map, resultados)
