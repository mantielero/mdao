"""Thermodynamic property backends and reference-state utilities.

All values returned by this package are in strict SI units: K, Pa, kg/s,
J/kg, J/(kg*K), W and m^3/kg unless explicitly converted in a reporting helper.
"""

from .atmosphere import isa_atmosphere, isa_pressure, isa_temperature
from .cantera_mixture import AIR_COMPOSITION, JetAMixture
from .coolprop_gas import (
    CoolPropMedium,
    properties_TP,
    total_from_static,
    total_from_velocity,
)
from .enthalpy_scale import (
    coolprop_reference_enthalpy,
    enthalpy_shift,
    nasa_to_coolprop_enthalpy,
)

__all__ = [
    "AIR_COMPOSITION",
    "CoolPropMedium",
    "JetAMixture",
    "coolprop_reference_enthalpy",
    "enthalpy_shift",
    "isa_atmosphere",
    "isa_pressure",
    "isa_temperature",
    "nasa_to_coolprop_enthalpy",
    "properties_TP",
    "total_from_static",
    "total_from_velocity",
]
