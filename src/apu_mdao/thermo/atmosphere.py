"""International Standard Atmosphere (ISA) used as common boundary condition.

The tropospheric formulation reproduces the original tutorial prototype
(``fase4_offdesign_apu.isa_atmosphere``) exactly for 0--11 km:
``T = 288.15 - 0.0065 h`` and ``P = 101325 (T/288.15) ** 5.255877``.
Above 11 km the isothermal lower stratosphere is used. A constant temperature
offset ``dT_isa`` models hot-day / cold-day deviations without changing pressure,
consistent with the tutorial's ISA+35 degC MES case.
"""

from __future__ import annotations

import math

R_AIR = 287.05287  # J/(kg*K)
G0 = 9.80665  # m/s^2
T0_ISA = 288.15  # K
P0_ISA = 101325.0  # Pa
LAPSE = 0.0065  # K/m
T_TROPOPAUSE = 216.65  # K
H_TROPOPAUSE = 11000.0  # m


def isa_temperature(altitude_m: float) -> float:
    """ISA static temperature [K] at geopotential altitude ``altitude_m`` [m]."""
    h = max(float(altitude_m), 0.0)
    if h <= H_TROPOPAUSE:
        return T0_ISA - LAPSE * h
    return T_TROPOPAUSE


def isa_pressure(altitude_m: float) -> float:
    """ISA static pressure [Pa] at geopotential altitude ``altitude_m`` [m]."""
    h = max(float(altitude_m), 0.0)
    if h <= H_TROPOPAUSE:
        t_isa = T0_ISA - LAPSE * h
        return P0_ISA * (t_isa / T0_ISA) ** 5.255877
    p_tropopause = P0_ISA * (T_TROPOPAUSE / T0_ISA) ** 5.255877
    dh = h - H_TROPOPAUSE
    return p_tropopause * math.exp(-G0 * dh / (R_AIR * T_TROPOPAUSE))


def isa_atmosphere(altitude_m: float, dT_isa: float = 0.0) -> tuple[float, float]:
    """Return ``(T_static, P_static)`` in K and Pa at ``altitude_m`` [m].

    Parameters
    ----------
    altitude_m:
        Geopotential altitude above mean sea level [m].
    dT_isa:
        Uniform temperature deviation from ISA [K] (e.g. ``35.0`` for ISA+35).
    """
    t_base = isa_temperature(altitude_m)
    return t_base + float(dT_isa), isa_pressure(altitude_m)
