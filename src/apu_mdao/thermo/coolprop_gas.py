"""CoolProp wrappers for real-gas air properties and ideal-gas utilities.

The wrappers isolate CoolProp's string-based API and provide the derivative
quantities required by analytic Jacobians:

* ``cp``: isobaric heat capacity [J/(kg*K)]
* ``v``: specific volume [m^3/kg]
* ``alpha``: isobaric thermal expansion coefficient [1/K]

Thermodynamic identities used throughout the disciplines:
``dh = cp dT + v (1 - alpha T) dP`` and ``ds = (dh - v dP) / T``.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from CoolProp.CoolProp import PropsSI


@dataclass(frozen=True)
class ThermoState:
    """A single real-fluid state in SI units."""

    T: float
    P: float
    h: float
    s: float
    cp: float
    rho: float
    v: float
    alpha: float
    a: float

    def as_dict(self) -> dict[str, float]:
        return {
            "T": self.T,
            "P": self.P,
            "h": self.h,
            "s": self.s,
            "cp": self.cp,
            "rho": self.rho,
            "v": self.v,
            "alpha": self.alpha,
            "a": self.a,
        }


class CoolPropMedium:
    """Real-fluid property backend for one CoolProp fluid (default ``Air``)."""

    def __init__(self, fluid: str = "Air") -> None:
        self.fluid = fluid

    # -- low-level properties -------------------------------------------------
    def _prop(self, name: str, **kwargs: float) -> float:
        return float(PropsSI(name, *[x for pair in kwargs.items() for x in pair], self.fluid))

    def h_TP(self, T: float, P: float) -> float:
        return self._prop("H", T=T, P=P)

    def s_TP(self, T: float, P: float) -> float:
        return self._prop("S", T=T, P=P)

    def cp_TP(self, T: float, P: float) -> float:
        return self._prop("CPMASS", T=T, P=P)

    def rho_TP(self, T: float, P: float) -> float:
        return self._prop("D", T=T, P=P)

    def v_TP(self, T: float, P: float) -> float:
        return 1.0 / self.rho_TP(T, P)

    def alpha_TP(self, T: float, P: float) -> float:
        return self._prop("isobaric_expansion_coefficient", T=T, P=P)

    def sound_speed_TP(self, T: float, P: float) -> float:
        return self._prop("A", T=T, P=P)

    def T_from_HP(self, h: float, P: float) -> float:
        return self._prop("T", H=h, P=P)

    def T_from_SP(self, s: float, P: float) -> float:
        return self._prop("T", S=s, P=P)

    def P_from_HS(self, h: float, s: float) -> float:
        return self._prop("P", H=h, S=s)

    def h_from_SP(self, s: float, P: float) -> float:
        return self._prop("H", S=s, P=P)

    def s_from_HP(self, h: float, P: float) -> float:
        return self._prop("S", H=h, P=P)

    # -- composite states -----------------------------------------------------
    def state_TP(self, T: float, P: float) -> ThermoState:
        T = float(T)
        P = float(P)
        h = self.h_TP(T, P)
        s = self.s_TP(T, P)
        cp = self.cp_TP(T, P)
        rho = self.rho_TP(T, P)
        alpha = self.alpha_TP(T, P)
        a = self.sound_speed_TP(T, P)
        return ThermoState(T, P, h, s, cp, rho, 1.0 / rho, alpha, a)

    def total_from_static(self, T: float, P: float, velocity: float) -> ThermoState:
        """Adiabatic stagnation state (constant entropy) from static ``T, P, V``."""
        st = self.state_TP(T, P)
        h_t = st.h + 0.5 * velocity**2
        P_t = self._prop("P", H=h_t, S=st.s)
        T_t = self.T_from_HP(h_t, P_t)
        return self.state_TP(T_t, P_t)

    def total_from_mach(self, T: float, P: float, mach: float) -> tuple[ThermoState, float]:
        """Return stagnation state and flight speed for a static Mach number."""
        st = self.state_TP(T, P)
        velocity = mach * st.a
        return self.total_from_static(T, P, velocity), velocity

    def isentropic_compression(
        self, T_in: float, P_in: float, pressure_ratio: float, eta_is: float
    ) -> dict[str, float]:
        """Real-gas adiabatic compression with constant isentropic efficiency."""
        st_in = self.state_TP(T_in, P_in)
        P_out = P_in * pressure_ratio
        h_out_s = self.h_from_SP(st_in.s, P_out)
        h_out = st_in.h + (h_out_s - st_in.h) / eta_is
        T_out = self.T_from_HP(h_out, P_out)
        s_out = self.s_from_HP(h_out, P_out)
        return {
            "T_in": T_in,
            "P_in": P_in,
            "h_in": st_in.h,
            "s_in": st_in.s,
            "P_out": P_out,
            "h_out_is": h_out_s,
            "h_out": h_out,
            "T_out": T_out,
            "s_out": s_out,
            "delta_h": h_out - st_in.h,
            "delta_s": s_out - st_in.s,
        }

    def isentropic_expansion(
        self, T_in: float, P_in: float, P_out: float, eta_is: float
    ) -> dict[str, float]:
        """Real-gas adiabatic expansion with constant isentropic efficiency."""
        st_in = self.state_TP(T_in, P_in)
        h_out_s = self.h_from_SP(st_in.s, P_out)
        delta_h_is = st_in.h - h_out_s
        delta_h = eta_is * delta_h_is
        h_out = st_in.h - delta_h
        T_out = self.T_from_HP(h_out, P_out)
        s_out = self.s_from_HP(h_out, P_out)
        return {
            "T_in": T_in,
            "P_in": P_in,
            "h_in": st_in.h,
            "s_in": st_in.s,
            "P_out": P_out,
            "h_out_is": h_out_s,
            "h_out": h_out,
            "T_out": T_out,
            "s_out": s_out,
            "delta_h_is": delta_h_is,
            "delta_h": delta_h,
            "delta_s": s_out - st_in.s,
        }

    def derivatives_TP(self, T: float, P: float) -> dict[str, float]:
        """Partial derivatives ``dh/dT, dh/dP, ds/dT, ds/dP`` at constant other variable."""
        st = self.state_TP(T, P)
        dh_dp = st.v * (1.0 - st.alpha * st.T)
        return {
            "dh_dT": st.cp,
            "dh_dP": dh_dp,
            "ds_dT": st.cp / st.T,
            "ds_dP": -st.alpha * st.v,
        }


def properties_TP(T: float, P: float, fluid: str = "Air") -> dict[str, float]:
    """Lightweight dictionary wrapper around :class:`CoolPropMedium`."""
    return CoolPropMedium(fluid).state_TP(T, P).as_dict()


def total_from_static(
    T: float, P: float, velocity: float, fluid: str = "Air"
) -> dict[str, float]:
    """Stagnation state dictionary from static state and velocity [m/s]."""
    return CoolPropMedium(fluid).total_from_static(T, P, velocity).as_dict()


def total_from_velocity(T: float, P: float, V: float, fluid: str = "Air") -> dict[str, float]:
    """Alias of :func:`total_from_static` kept for readability in workflows."""
    return total_from_static(T, P, V, fluid)


def stagnation_temperature_ratio(T: float, P: float, V: float, fluid: str = "Air") -> float:
    """Return ``T_t / T`` for a given velocity (useful for reporting)."""
    st = CoolPropMedium(fluid).total_from_static(T, P, V)
    return st.T / T


def build_derivative_dict(
    h: float, s: float, cp: float, v: float, alpha: float, T: float, P: float
) -> tuple[dict[str, float], dict[str, float]]:
    """Helper producing derivative dicts keyed by variable name.

    The caller maps the returned sensitivity to its own input names. This is
    kept for consistency with the tutorial's analytic Jacobian derivations.
    """
    del P
    return (
        {"h": h, "s": s, "cp": cp, "v": v, "alpha": alpha, "T": T,
         "dh_dT": cp, "dh_dP": v * (1.0 - alpha * T),
         "ds_dT": cp / T, "ds_dP": -alpha * v},
        {},
    )
