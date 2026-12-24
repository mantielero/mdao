"""Off-design maps and flow-matching discipline (anchored at the design point)."""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from typing import Any

import numpy as np
from CoolProp.CoolProp import PropsSI
from gemseo.core.discipline import Discipline

from apu_mdao.disciplines._common import fill_scalar_jacobian
from apu_mdao.thermo.cantera_mixture import JetAMixture


class CentrifugalCompressorMap(Discipline):
    """Synthetic centrifugal APU compressor map with exact beta(pi_c, n_c).

    The map coefficients are a conceptual synthetic representation: there was no
    manufacturer map in the tutorial material. They are anchored so that
    ``pi_c(n_c=1, beta=0.5)`` equals the design pressure ratio and mass flow.
    """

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

    def evaluate_map_point(
        self, n_c: float, beta_c: float
    ) -> tuple[float, float, float, float]:
        """Utility for plotting: return ``(pi_c, m_c_corr_rel, eta_c, SM)``."""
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
        dh_t3_is = {
            x: v_t3_is * dP_t3[x] + T_t3_is * ds_t2[x] for x in self._INPUTS
        }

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
        fill_scalar_jacobian(
            self, derivs, self._INPUTS, self._OUTPUTS, input_names, output_names
        )


class CanteraTurbineMap(Discipline):
    """Cantera turbine with Stodola ellipse and ``eta_t(nu_rel)`` map."""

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

        phi_rel = np.sqrt(1.0 - pi_t_safe**-2) / self._phi_d
        m_4_map = self.w4_corr_d * phi_rel * P_t4 / np.sqrt(T_t4)
        flow_residual = m_4 - m_4_map

        n_t = N_rel / np.sqrt(T_t4 / self.T_t4_d)
        q_val = 1.0 - pi_t_safe**-0.25
        nu_rel = n_t * np.sqrt(self._q_d / q_val)
        eta_raw = self.eta_t_d * (1.0 - 0.55 * (nu_rel - 1.0) ** 2)
        eta_t = max(eta_raw, 0.45)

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
            "T_t5": float(T_t5),
            "h_t5": float(h_t5),
            "s_t5": float(s_t5),
            "delta_s_t": float(s_t5 - s_t4),
            "W_t": float(W_t),
            "pi_t": float(pi_t),
            "eta_t": float(eta_t),
            "m_4_map": float(m_4_map),
            "flow_residual": float(flow_residual),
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
            dln_q = 0.25 * (pi_t**-1.25) / q_val
            dln_nu = {x: -0.5 * dln_q * dpi_t[x] for x in self._INPUTS}
            dln_nu["N_rel"] += 1.0 / N_rel
            dln_nu["T_t4"] -= 0.5 / T_t4
            factor = -1.10 * self.eta_t_d * (nu_rel - 1.0) * nu_rel
            deta_t = {x: factor * dln_nu[x] for x in self._INPUTS}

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
        dP_t4 = {x: 0.0 for x in self._INPUTS}
        dP_t4["P_t4"] = 1.0
        ds_t4 = {
            x: (dh_t4[x] - aux["v_4"] * dP_t4[x]) / T_t4 for x in self._INPUTS
        }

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
            "eta_t": deta_t,
            "m_4_map": dm_4_map,
            "flow_residual": dflow_res,
        }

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

        fill_scalar_jacobian(
            self, derivs, self._INPUTS, self._OUTPUTS, input_names, output_names
        )


class FlowBalance(Discipline):
    """Continuity compressor <-> turbine updating ``pi_c``."""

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
        fill_scalar_jacobian(
            self, derivs, self._INPUTS, self._OUTPUTS, input_names, output_names
        )
