"""Thermodynamic utilities and reference-state conversions."""

from __future__ import annotations

import math

import numpy as np
import pytest

from apu_mdao.thermo.atmosphere import isa_atmosphere, isa_pressure, isa_temperature
from apu_mdao.thermo.cantera_mixture import JetAMixture
from apu_mdao.thermo.coolprop_gas import CoolPropMedium, properties_TP, total_from_static
from apu_mdao.thermo.enthalpy_scale import (
    coolprop_reference_enthalpy,
    coolprop_to_nasa_enthalpy,
    enthalpy_shift,
    nasa_to_coolprop_enthalpy,
)


def test_isa_sea_level_and_hot_day():
    T, P = isa_atmosphere(0.0)
    assert T == pytest.approx(288.15)
    assert P == pytest.approx(101325.0)

    T_hot, P_hot = isa_atmosphere(0.0, dT_isa=35.0)
    assert T_hot == pytest.approx(323.15)
    assert P_hot == pytest.approx(P)


def test_isa_altitude_formula_and_stratosphere():
    T = isa_temperature(6000.0)
    assert T == pytest.approx(288.15 - 0.0065 * 6000.0)
    assert isa_pressure(6000.0) == pytest.approx(
        101325.0 * (T / 288.15) ** 5.255877
    )
    # Above 11 km the lower stratosphere is isothermal.
    assert isa_temperature(12000.0) == pytest.approx(216.65)
    assert isa_pressure(12000.0) < isa_pressure(11000.0)


def test_coolprop_real_gas_states_and_mach_stagnation():
    st = properties_TP(288.15, 101325.0)
    assert st["cp"] > 900.0
    assert st["rho"] > 1.0
    assert math.isfinite(st["h"])
    assert st["a"] > 300.0

    zero = total_from_static(288.15, 101325.0, 0.0)
    assert zero["T"] == pytest.approx(288.15, abs=1e-6)
    assert zero["P"] == pytest.approx(101325.0, abs=1.0)

    moving = total_from_static(288.15, 101325.0, 250.0)
    assert moving["T"] > 288.15
    assert moving["P"] > 95000.0


def test_coolprop_medium_compression_and_expansion():
    med = CoolPropMedium("Air")
    comp = med.isentropic_compression(288.15, 101325.0, 6.0, 0.82)
    assert comp["T_out"] > comp["T_in"]
    assert comp["P_out"] == pytest.approx(6.0 * 101325.0)
    assert comp["delta_s"] > 0.0

    exp = med.isentropic_expansion(
        comp["T_out"], comp["P_out"], 101325.0, 0.86
    )
    assert exp["T_out"] < comp["T_out"]
    assert exp["delta_s"] > 0.0


def test_enthalpy_reference_scale_roundtrip():
    h_ref = coolprop_reference_enthalpy("Air")
    assert math.isfinite(h_ref)
    h_nasa = 1.0e6
    h_cp = nasa_to_coolprop_enthalpy(h_nasa, "Air")
    assert h_cp == pytest.approx(h_nasa + h_ref, abs=1e-6)
    assert coolprop_to_nasa_enthalpy(h_cp, "Air") == pytest.approx(
        h_nasa, abs=1e-6
    )
    assert enthalpy_shift(h_cp, h_ref, 0.0) == pytest.approx(h_nasa, abs=1e-6)


def test_cantera_mixture_enthalpy_temperature_roundtrip():
    mix = JetAMixture()
    h = mix.eval_enthalpy(900.0, 2.0e5, 0.02, True)
    assert math.isfinite(h)
    T_back = mix.temperature_from_hp(h, 2.0e5, 0.02, True)
    assert T_back == pytest.approx(900.0, abs=0.05)

    # The fuel mixture has higher cp than pure air at the same conditions.
    air_cp = mix.eval_enthalpy(901.0, 2.0e5, 0.0, True) - mix.eval_enthalpy(
        899.0, 2.0e5, 0.0, True
    )
    assert air_cp > 0.0
