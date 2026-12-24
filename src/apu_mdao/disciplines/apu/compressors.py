"""Load and core compressors (CoolProp real-gas, optional IGV and stages)."""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from typing import Any

import numpy as np
from gemseo.core.discipline import Discipline

from apu_mdao.disciplines._common import (
    fill_scalar_jacobian,
    finite_difference_jacobian,
)
from apu_mdao.disciplines.apu.igv import IGVMap
from apu_mdao.thermo.coolprop_gas import CoolPropMedium


# ---------------------------------------------------------------------------
# Shared analytic compressor kernel
# ---------------------------------------------------------------------------
def _compression_values_and_derivs(
    medium: CoolPropMedium,
    T_in: float,
    P_in: float,
    m_dot: float,
    pi: float,
    eta: float,
    pi_name: str = "pi",
    eta_name: str = "eta",
) -> tuple[dict[str, float], dict[str, dict[str, float]]]:
    """Real-gas compression with analytic sensitivities.

    Implements the same equations as the tutorial ``LoadCompressor`` /
    ``CoreCompressor`` and returns derivatives with respect to
    ``T_in, P_in, m_dot, pi, eta`` (the last two keyed by ``pi_name``,
    ``eta_name`` so callers can map them to their public input names).
    """
    fluid = medium.fluid
    st_in = medium.state_TP(T_in, P_in)
    h_in, s_in = st_in.h, st_in.s
    cp_in = st_in.cp
    v_in = st_in.v
    alpha_in = st_in.alpha

    dh_in = {
        "T_in": cp_in,
        "P_in": v_in * (1.0 - alpha_in * T_in),
        pi_name: 0.0,
        eta_name: 0.0,
    }
    ds_in = {
        "T_in": cp_in / T_in,
        "P_in": -alpha_in * v_in,
        pi_name: 0.0,
        eta_name: 0.0,
    }

    P_out = P_in * pi
    dP_out = {"T_in": 0.0, "P_in": pi, pi_name: P_in, eta_name: 0.0}

    h_out_is = medium.h_from_SP(s_in, P_out)
    T_out_is = medium.T_from_SP(s_in, P_out)
    v_out_is = 1.0 / medium.rho_TP(T_out_is, P_out)
    dh_out_is = {
        k: v_out_is * dP_out[k] + T_out_is * ds_in[k] for k in dh_in
    }

    delta_h = (h_out_is - h_in) / eta
    ddelta_h = {
        k: (dh_out_is[k] - dh_in[k]) / eta for k in dh_in
    }
    ddelta_h[eta_name] -= delta_h / eta

    h_out = h_in + delta_h
    dh_out = {k: dh_in[k] + ddelta_h[k] for k in dh_in}

    T_out = medium.T_from_HP(h_out, P_out)
    cp_out = medium.cp_TP(T_out, P_out)
    v_out = 1.0 / medium.rho_TP(T_out, P_out)
    alpha_out = medium.alpha_TP(T_out, P_out)

    dT_out = {
        k: (dh_out[k] - v_out * (1.0 - alpha_out * T_out) * dP_out[k]) / cp_out
        for k in dh_in
    }
    ds_out = {
        k: (dh_out[k] - v_out * dP_out[k]) / T_out for k in dh_in
    }
    ddelta_s = {k: ds_out[k] - ds_in[k] for k in dh_in}
    dW = {k: m_dot * ddelta_h[k] for k in dh_in}
    # m_dot derivative added by caller (delta_h * m_dot is linear in m_dot)
    dW["m_dot"] = delta_h
    # All thermodynamic derivatives with respect to m_dot are zero
    for mapping in (dh_in, ds_in, dP_out, dh_out_is, ddelta_h, dh_out, dT_out, ds_out, ddelta_s):
        mapping["m_dot"] = 0.0

    s_out = medium.s_from_HP(h_out, P_out)
    values = {
        "T_out": T_out,
        "P_out": P_out,
        "h_out": h_out,
        "s_out": s_out,
        "delta_s": s_out - s_in,
        "W": m_dot * delta_h,
    }

    derivs = {
        "T_out": dT_out,
        "P_out": dP_out,
        "h_out": dh_out,
        "s_out": ds_out,
        "delta_s": ddelta_s,
        "W": dW,
    }
    return values, derivs


def staged_compression(
    T_in: float,
    P_in: float,
    m_dot: float,
    pi_overall: float,
    eta_stage: float,
    n_stages: int,
    fluid: str = "Air",
    interstage_pressure_ratio: float = 1.0,
) -> dict[str, float]:
    """Real-gas compression split into ``n_stages`` equal-ratio stages.

    Each stage uses the same isentropic efficiency ``eta_stage``. Interstage
    total-pressure losses are represented by ``interstage_pressure_ratio``
    (<=1, applied isenthalpically between stages, with the stage pressure ratio
    solved so that the final ``P_out = P_in * pi_overall``).

    Explicit conceptual assumption: equal pressure ratio per stage and no
    interstage cooling (intercooling can be represented separately by the
    cooling subsystem / duct loss flags).
    """
    medium = CoolPropMedium(fluid)
    n = max(int(n_stages), 1)
    if n == 1:
        T = T_in
        P = P_in
        h0 = medium.h_TP(T_in, P_in)
        s0 = medium.s_TP(T_in, P_in)
        h1 = medium.h_TP(T, P)
        P_out = P_in * pi_overall
        h_s = medium.h_from_SP(s0, P_out)
        h = h0 + (h_s - h0) / eta_stage
        Tout = medium.T_from_HP(h, P_out)
        sout = medium.s_from_HP(h, P_out)
        W = m_dot * (h - h0)
        return {
            "T_out": Tout,
            "P_out": P_out,
            "h_out": h,
            "s_out": sout,
            "delta_s": sout - s0,
            "W": W,
            "eta_overall": eta_stage,
            "n_stages": 1,
        }

    pi_s = (pi_overall / max(interstage_pressure_ratio ** (n - 1), 1e-6)) ** (1.0 / n)
    h0 = medium.h_TP(T_in, P_in)
    s0 = medium.s_TP(T_in, P_in)
    T, P = T_in, P_in
    h = h0
    for stage in range(n):
        st = medium.state_TP(T, P)
        P_next = P * pi_s
        h_s = medium.h_from_SP(st.s, P_next)
        h = st.h + (h_s - st.h) / eta_stage
        T = medium.T_from_HP(h, P_next)
        P = P_next
        if stage < n - 1 and interstage_pressure_ratio != 1.0:
            P *= interstage_pressure_ratio
            T = medium.T_from_HP(h, P)
    s_out = medium.s_from_HP(h, P)
    P_out = P
    h_out_is_total = medium.h_from_SP(s0, P_out)
    eta_overall = (h_out_is_total - h0) / (h - h0)
    return {
        "T_out": T,
        "P_out": P_out,
        "h_out": h,
        "s_out": s_out,
        "delta_s": s_out - s0,
        "W": m_dot * (h - h0),
        "eta_overall": eta_overall,
        "n_stages": n,
    }


# ---------------------------------------------------------------------------
# Load compressor (dedicated bleed compressor, optional IGV)
# ---------------------------------------------------------------------------
class LoadCompressor(Discipline):
    """APU load compressor (t2 -> bleed discharge tb).

    Base mode (``enable_igv=False``) is numerically identical to the tutorial
    ``LoadCompressor``. With ``enable_igv=True`` the extra input ``igv_deg``
    modulates pressure ratio and efficiency through :class:`IGVMap`; at the
    design angle ``igv_deg == 0`` the result still equals the base case.
    """

    _INPUTS_BASE = ("T_t2", "P_t2", "m_bleed", "pi_lc", "eta_lc")
    _OUTPUTS_BASE = ("T_tb", "P_tb", "h_tb", "s_tb", "delta_s_lc", "W_lc")
    _OUTPUTS_IGV = _OUTPUTS_BASE + (
        "pi_lc_eff",
        "eta_lc_eff",
        "m_bleed_corr_rel",
        "SM_lc",
    )

    def __init__(
        self,
        name: str = "LoadCompressor",
        fluid: str = "Air",
        enable_igv: bool = False,
        igv_map: IGVMap | None = None,
    ) -> None:
        super().__init__(name=name)
        self.fluid = fluid
        self.medium = CoolPropMedium(fluid)
        self.enable_igv = bool(enable_igv)
        self.igv_map = igv_map or IGVMap()
        self._INPUTS = self._INPUTS_BASE + (("igv_deg",) if self.enable_igv else ())
        self._OUTPUTS = self._OUTPUTS_IGV if self.enable_igv else self._OUTPUTS_BASE

        self.io.input_grammar.update_from_names(self._INPUTS)
        self.io.output_grammar.update_from_names(self._OUTPUTS)
        defaults = {
            "T_t2": np.array([288.15]),
            "P_t2": np.array([99805.125]),
            "m_bleed": np.array([1.0]),
            "pi_lc": np.array([3.5]),
            "eta_lc": np.array([0.80]),
        }
        if self.enable_igv:
            defaults["igv_deg"] = np.array([0.0])
        self.io.input_grammar.defaults.update(defaults)

    def _evaluate_flat(self, x: Mapping[str, float]) -> dict[str, float]:
        T_t2 = float(x["T_t2"])
        P_t2 = float(x["P_t2"])
        m_bleed = float(x["m_bleed"])
        pi_lc = float(x["pi_lc"])
        eta_lc = float(x["eta_lc"])

        if self.enable_igv:
            igv_deg = float(x["igv_deg"])
            fac = self.igv_map.evaluate(igv_deg)
            pi_eff = pi_lc * fac["pi_factor"]
            eta_eff = min(max(eta_lc * fac["eta_factor"], 0.05), 0.98)
        else:
            fac = None
            pi_eff, eta_eff = pi_lc, eta_lc

        vals, _ = _compression_values_and_derivs(
            self.medium, T_t2, P_t2, m_bleed, pi_eff, eta_eff, "pi_eff", "eta_eff"
        )
        out = {
            "T_tb": vals["T_out"],
            "P_tb": vals["P_out"],
            "h_tb": vals["h_out"],
            "s_tb": vals["s_out"],
            "delta_s_lc": vals["delta_s"],
            "W_lc": vals["W"],
        }
        if self.enable_igv and fac is not None:
            out["pi_lc_eff"] = pi_eff
            out["eta_lc_eff"] = eta_eff
            out["m_bleed_corr_rel"] = fac["mass_factor"]
            out["SM_lc"] = fac["surge_margin_pct"]
        return out

    def _run(self, input_data: Mapping[str, Any]) -> dict[str, np.ndarray]:
        flat = {name: float(input_data[name].item()) for name in self._INPUTS}
        out = self._evaluate_flat(flat)
        return {k: np.array([v]) for k, v in out.items()}

    def _compute_jacobian(
        self,
        input_names: Iterable[str] = (),
        output_names: Iterable[str] = (),
    ) -> None:
        data = self.io.data
        T_t2 = data["T_t2"].item()
        P_t2 = data["P_t2"].item()
        m_bleed = data["m_bleed"].item()
        pi_lc = data["pi_lc"].item()
        eta_lc = data["eta_lc"].item()

        if not self.enable_igv:
            _, derivs_eff = _compression_values_and_derivs(
                self.medium, T_t2, P_t2, m_bleed, pi_lc, eta_lc, "pi_lc", "eta_lc"
            )
            keymap = {"T_in": "T_t2", "P_in": "P_t2", "m_dot": "m_bleed"}
            derivs = {
                out_key: {keymap.get(k, k): v for k, v in derivs_eff[field].items()}
                for out_key, field in (
                    ("T_tb", "T_out"),
                    ("P_tb", "P_out"),
                    ("h_tb", "h_out"),
                    ("s_tb", "s_out"),
                    ("delta_s_lc", "delta_s"),
                    ("W_lc", "W"),
                )
            }
            fill_scalar_jacobian(
                self, derivs, self._INPUTS, self._OUTPUTS, input_names, output_names
            )
            return

        # IGV mode: chain rule on effective pi/eta plus direct factor derivatives
        igv_deg = data["igv_deg"].item()
        fac = self.igv_map.evaluate(igv_deg)
        dfac = self.igv_map.derivatives(igv_deg)
        pi_eff = pi_lc * fac["pi_factor"]
        eta_raw = eta_lc * fac["eta_factor"]
        eta_eff = min(max(eta_raw, 0.05), 0.98)
        eta_unclipped = 0.05 < eta_raw < 0.98

        vals, d = _compression_values_and_derivs(
            self.medium, T_t2, P_t2, m_bleed, pi_eff, eta_eff, "pi_eff", "eta_eff"
        )
        keymap = {"T_in": "T_t2", "P_in": "P_t2", "m_dot": "m_bleed",
                  "pi_eff": "pi_lc", "eta_eff": "eta_lc"}

        def map_deriv(field: str) -> dict[str, float]:
            src = d[field]
            cur = {keymap[k]: v for k, v in src.items()}
            # Chain through effective pi/eta
            cur["pi_lc"] = src["pi_eff"] * fac["pi_factor"]
            cur["eta_lc"] = src["eta_eff"] * fac["eta_factor"] if eta_unclipped else 0.0
            cur["igv_deg"] = (
                src["pi_eff"] * pi_lc * dfac["pi_factor"]
                + (src["eta_eff"] * eta_lc * dfac["eta_factor"] if eta_unclipped else 0.0)
            )
            return cur

        derivs = {
            "T_tb": map_deriv("T_out"),
            "P_tb": map_deriv("P_out"),
            "h_tb": map_deriv("h_out"),
            "s_tb": map_deriv("s_out"),
            "delta_s_lc": map_deriv("delta_s"),
            "W_lc": map_deriv("W"),
            "pi_lc_eff": {
                "T_t2": 0.0, "P_t2": 0.0, "m_bleed": 0.0,
                "pi_lc": fac["pi_factor"],
                "eta_lc": 0.0,
                "igv_deg": pi_lc * dfac["pi_factor"],
            },
            "eta_lc_eff": {
                "T_t2": 0.0, "P_t2": 0.0, "m_bleed": 0.0,
                "pi_lc": 0.0,
                "eta_lc": fac["eta_factor"] if eta_unclipped else 0.0,
                "igv_deg": eta_lc * dfac["eta_factor"] if eta_unclipped else 0.0,
            },
            "m_bleed_corr_rel": {
                "T_t2": 0.0, "P_t2": 0.0, "m_bleed": 0.0,
                "pi_lc": 0.0, "eta_lc": 0.0,
                "igv_deg": dfac["mass_factor"],
            },
            "SM_lc": {
                "T_t2": 0.0, "P_t2": 0.0, "m_bleed": 0.0,
                "pi_lc": 0.0, "eta_lc": 0.0,
                "igv_deg": dfac["surge_margin_pct"],
            },
        }
        fill_scalar_jacobian(
            self, derivs, self._INPUTS, self._OUTPUTS, input_names, output_names
        )


# ---------------------------------------------------------------------------
# Core compressor (optional per-stage efficiency)
# ---------------------------------------------------------------------------
class CoreCompressor(Discipline):
    """APU core compressor (t2 -> t3).

    ``n_stages == 1`` (default) reproduces the tutorial analytical model and
    Jacobian exactly. For ``n_stages > 1`` the compression is split into equal
    pressure-ratio stages using :func:`staged_compression`; the input ``eta_c``
    is then interpreted as per-stage isentropic efficiency unless the
    constructor argument ``eta_stage`` fixes it.
    """

    _INPUTS = ("T_t2", "P_t2", "m_core", "pi_c", "eta_c")
    _OUTPUTS_BASE = ("T_t3", "P_t3", "h_t3", "s_t3", "delta_s_c", "W_c")
    _OUTPUTS_STAGED = _OUTPUTS_BASE + ("eta_c_overall",)

    def __init__(
        self,
        name: str = "CoreCompressor",
        fluid: str = "Air",
        n_stages: int = 1,
        eta_stage: float | None = None,
        interstage_pressure_ratio: float = 1.0,
    ) -> None:
        super().__init__(name=name)
        self.fluid = fluid
        self.medium = CoolPropMedium(fluid)
        self.n_stages = int(n_stages)
        self.eta_stage = eta_stage
        self.interstage_pressure_ratio = float(interstage_pressure_ratio)
        self._staged = self.n_stages > 1 or self.eta_stage is not None
        self._OUTPUTS = self._OUTPUTS_STAGED if self._staged else self._OUTPUTS_BASE

        self.io.input_grammar.update_from_names(self._INPUTS)
        self.io.output_grammar.update_from_names(self._OUTPUTS)
        self.io.input_grammar.defaults.update(
            {
                "T_t2": np.array([288.15]),
                "P_t2": np.array([99805.125]),
                "m_core": np.array([2.0]),
                "pi_c": np.array([6.0]),
                "eta_c": np.array([0.82]),
            }
        )

    def _evaluate_flat(self, x: Mapping[str, float]) -> dict[str, float]:
        T_t2 = float(x["T_t2"])
        P_t2 = float(x["P_t2"])
        m_core = float(x["m_core"])
        pi_c = float(x["pi_c"])
        eta_c = float(x["eta_c"])
        if not self._staged:
            vals, _ = _compression_values_and_derivs(
                self.medium, T_t2, P_t2, m_core, pi_c, eta_c, "pi_c", "eta_c"
            )
            return {
                "T_t3": vals["T_out"],
                "P_t3": vals["P_out"],
                "h_t3": vals["h_out"],
                "s_t3": vals["s_out"],
                "delta_s_c": vals["delta_s"],
                "W_c": vals["W"],
            }
        eta_per_stage = self.eta_stage if self.eta_stage is not None else eta_c
        res = staged_compression(
            T_t2, P_t2, m_core, pi_c, eta_per_stage, self.n_stages,
            self.fluid, self.interstage_pressure_ratio,
        )
        return {
            "T_t3": res["T_out"],
            "P_t3": res["P_out"],
            "h_t3": res["h_out"],
            "s_t3": res["s_out"],
            "delta_s_c": res["delta_s"],
            "W_c": res["W"],
            "eta_c_overall": res["eta_overall"],
        }

    def _run(self, input_data: Mapping[str, Any]) -> dict[str, np.ndarray]:
        flat = {name: float(input_data[name].item()) for name in self._INPUTS}
        out = self._evaluate_flat(flat)
        return {k: np.array([v]) for k, v in out.items()}

    def _compute_jacobian(
        self,
        input_names: Iterable[str] = (),
        output_names: Iterable[str] = (),
    ) -> None:
        if self._staged:
            data = self.io.data
            base = {name: float(data[name].item()) for name in self._INPUTS}
            steps = {"T_t2": 5e-2, "P_t2": 1.0, "m_core": 1e-4,
                     "pi_c": 1e-4, "eta_c": 1e-4}
            derivs = finite_difference_jacobian(
                self._evaluate_flat, base, self._INPUTS, self._OUTPUTS, steps
            )
            fill_scalar_jacobian(
                self, derivs, self._INPUTS, self._OUTPUTS, input_names, output_names
            )
            return

        data = self.io.data
        T_t2 = data["T_t2"].item()
        P_t2 = data["P_t2"].item()
        m_core = data["m_core"].item()
        pi_c = data["pi_c"].item()
        eta_c = data["eta_c"].item()
        _, d = _compression_values_and_derivs(
            self.medium, T_t2, P_t2, m_core, pi_c, eta_c, "pi_c", "eta_c"
        )
        keymap = {"T_in": "T_t2", "P_in": "P_t2", "m_dot": "m_core"}
        derivs = {}
        for out_key, field in (
            ("T_t3", "T_out"), ("P_t3", "P_out"), ("h_t3", "h_out"),
            ("s_t3", "s_out"), ("delta_s_c", "delta_s"), ("W_c", "W"),
        ):
            cur = {}
            for k, v in d[field].items():
                cur[keymap.get(k, k)] = v
            derivs[out_key] = cur
        fill_scalar_jacobian(
            self, derivs, self._INPUTS, self._OUTPUTS, input_names, output_names
        )
