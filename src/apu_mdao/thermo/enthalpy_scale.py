"""Conversions between enthalpy reference scales.

CoolProp and Cantera/NASA-7 use different zero-enthalpy references.  Mixing
both libraries without shifting the reference produces a spurious heat release
(the "enthalpy scale jump" observed in the Fase 3 tutorial).  This module
centralizes the conversion.
"""

from __future__ import annotations

from CoolProp.CoolProp import PropsSI

DEFAULT_REFERENCE_T = 298.15  # K
DEFAULT_REFERENCE_P = 101325.0  # Pa


def coolprop_reference_enthalpy(
    fluid: str = "Air",
    T_ref: float = DEFAULT_REFERENCE_T,
    P_ref: float = DEFAULT_REFERENCE_P,
) -> float:
    """CoolProp enthalpy [J/kg] at the standard reference state."""
    return float(PropsSI("H", "T", T_ref, "P", P_ref, fluid))


def enthalpy_shift(h: float, h_ref_source: float, h_ref_target: float) -> float:
    """Re-base an enthalpy from one reference offset to another."""
    return h - h_ref_source + h_ref_target


def nasa_to_coolprop_enthalpy(
    h_nasa: float,
    fluid: str = "Air",
    T_ref: float = DEFAULT_REFERENCE_T,
    P_ref: float = DEFAULT_REFERENCE_P,
) -> float:
    """Convert a NASA/Cantera enthalpy [J/kg] to CoolProp's absolute scale."""
    return h_nasa + coolprop_reference_enthalpy(fluid, T_ref, P_ref)


def coolprop_to_nasa_enthalpy(
    h_coolprop: float,
    fluid: str = "Air",
    T_ref: float = DEFAULT_REFERENCE_T,
    P_ref: float = DEFAULT_REFERENCE_P,
) -> float:
    """Convert a CoolProp enthalpy [J/kg] to the NASA/Cantera offset scale."""
    return h_coolprop - coolprop_reference_enthalpy(fluid, T_ref, P_ref)
