"""Optional IGV, staging, cooling, eductor and rotary-engine features."""

from __future__ import annotations

import numpy as np
import pytest

from apu_mdao.disciplines.apu import CoreCompressor, ExhaustDuct, LoadCompressor
from apu_mdao.disciplines.rotary import (
    RotaryEngineConfig,
    RotaryEngineDiscipline,
    RotaryEngineModel,
)
from apu_mdao.disciplines.subsystems import (
    CoolingConfig,
    CoolingSystemDiscipline,
    CoolingSystemModel,
    EductorConfig,
    EductorDiscipline,
    EductorModel,
)


def test_cooling_system_energy_balance_and_feasibility():
    model = CoolingSystemModel(CoolingConfig())
    out = model.evaluate(150.0e3, 288.15, 2.0)
    assert out["Q_rejected"] == pytest.approx(150.0e3 * 1.018)
    assert out["W_cool_aux"] == pytest.approx(0.018 * 150.0e3)
    assert out["T_coolant_out_C"] == pytest.approx(288.15 + 40.0 - 273.15)
    assert out["T_margin_K"] > 0.0
    assert out["feasible"] == 1.0

    hot = model.evaluate(400.0e3, 323.15, 2.0)
    assert hot["T_margin_K"] < out["T_margin_K"]

    bleed = model.evaluate(150.0e3, 288.15, 2.0, bleed_fraction=0.1)
    assert bleed["m_bleed_cool"] == pytest.approx(0.2)
    assert bleed["m_core_effective"] == pytest.approx(1.8)


def test_cooling_discipline_execute_and_jacobian():
    disc = CoolingSystemDiscipline()
    res = disc.execute(
        {
            "Q_heat": np.array([150.0e3]),
            "T_0": np.array([288.15]),
            "m_core": np.array([2.0]),
            "bleed_fraction": np.array([0.0]),
        }
    )
    assert float(res["Q_rejected"].item()) == pytest.approx(152.7e3)
    assert disc.check_jacobian(
        derr_approx="centered_differences", threshold=1e-4
    )


def test_eductor_disabled_and_enabled():
    model = EductorModel(EductorConfig())
    off = model.evaluate(2.0, 104458.8, 760.0, 101325.0, 310.0, enabled=False)
    assert off["m_secondary"] == 0.0
    assert off["backpressure_delta"] == 0.0
    assert model.effective_backpressure_ratio(False) == 1.0

    P_primary = 104458.8
    on = model.evaluate(2.0, P_primary, 760.0, 101325.0, 310.0, enabled=True)
    assert on["m_secondary"] > 0.0
    assert on["m_mixed"] == pytest.approx(2.0 + on["m_secondary"])
    assert on["secondary_ventilation_gain"] == pytest.approx(on["m_secondary"])
    assert on["P_t5_required"] < P_primary
    assert on["backpressure_delta"] > 0.0
    assert model.effective_backpressure_ratio(True) == pytest.approx(0.96)


def test_eductor_discipline_jacobian():
    disc = EductorDiscipline()
    res = disc.execute(
        {
            "m_primary": np.array([2.0]),
            "P_primary": np.array([104458.8]),
            "T_primary": np.array([760.0]),
            "P_secondary": np.array([101325.0]),
            "T_secondary": np.array([310.0]),
        }
    )
    assert float(res["m_secondary"].item()) > 0.0
    assert disc.check_jacobian(
        derr_approx="centered_differences", threshold=1e-4
    )


def test_rotary_engine_model_and_discipline():
    model = RotaryEngineModel(RotaryEngineConfig())
    base = model.evaluate(90.0e3, 288.15, 101325.0, 1.0)
    assert base["P_shaft"] == pytest.approx(90.0e3, rel=1e-6)
    assert base["m_f"] > 0.0
    assert base["Q_cooling"] > 0.0
    assert base["EGT_K"] > 288.15
    assert base["feasible"] == 1.0
    assert base["eta_otto"] == pytest.approx(
        1.0 - 8.5 ** (1.0 - 1.35)
    )

    double = model.evaluate(180.0e3, 288.15, 101325.0, 1.0)
    assert double["m_f"] > 1.5 * base["m_f"]
    assert double["Q_cooling"] > base["Q_cooling"]
    assert double["Q_exhaust"] > base["Q_exhaust"]
    assert double["EGT_K"] > 288.15

    # Air-limited tiny engine cannot meet a large shaft load.
    tiny = RotaryEngineModel(
        RotaryEngineConfig(displacement_m3_per_rev=5.0e-5)
    )
    overload = tiny.evaluate(250.0e3, 288.15, 101325.0, 1.0)
    assert overload["load_frac"] == pytest.approx(1.2, abs=1e-6)
    assert overload["feasible"] == 0.0
    assert overload["P_shaft"] < 250.0e3

    disc = RotaryEngineDiscipline()
    res = disc.execute(
        {
            "P_shaft": np.array([90.0e3]),
            "T_0": np.array([288.15]),
            "P_0": np.array([101325.0]),
            "N_rel": np.array([1.0]),
        }
    )
    assert float(res["m_f"].item()) == pytest.approx(base["m_f"])
    assert disc.check_jacobian(
        derr_approx="centered_differences", threshold=1e-3
    )


def test_load_compressor_igv_is_optional_and_changes_work():
    base = LoadCompressor()
    res_base = base.execute(
        {
            "T_t2": np.array([288.15]),
            "P_t2": np.array([99805.125]),
            "m_bleed": np.array([1.0]),
            "pi_lc": np.array([3.5]),
            "eta_lc": np.array([0.8]),
        }
    )
    assert "igv_deg" not in res_base

    igv = LoadCompressor(enable_igv=True)
    assert "igv_deg" in igv.io.input_grammar.defaults
    inp = {
        "T_t2": np.array([288.15]),
        "P_t2": np.array([99805.125]),
        "m_bleed": np.array([1.0]),
        "pi_lc": np.array([3.5]),
        "eta_lc": np.array([0.8]),
        "igv_deg": np.array([0.0]),
    }
    r0 = igv.execute(inp)
    r10 = igv.execute({**inp, "igv_deg": np.array([10.0])})
    assert float(r0["W_lc"].item()) == pytest.approx(
        float(res_base["W_lc"].item()), rel=1e-9
    )
    assert float(r10["W_lc"].item()) > float(r0["W_lc"].item())
    assert "SM_lc" in r0
    assert igv.check_jacobian(
        input_names=["igv_deg"],
        derr_approx="centered_differences",
        step=1e-3,
        threshold=1e-4,
    )


def test_staged_core_compressor_option():
    single = CoreCompressor()
    staged = CoreCompressor(n_stages=2)
    inp_single = {
        "T_t2": np.array([288.15]),
        "P_t2": np.array([99805.125]),
        "m_core": np.array([2.0]),
        "pi_c": np.array([6.0]),
        "eta_c": np.array([0.82]),
    }
    inp_staged = {**inp_single, "T_t3_guess": np.array([520.0])}
    rs = single.execute(inp_single)
    rt = staged.execute(inp_staged)
    assert "eta_c_overall" in rt
    assert float(rt["P_t3"].item()) == pytest.approx(float(rs["P_t3"].item()))
    assert float(rt["T_t3"].item()) > float(rs["T_t3"].item())
    assert staged.check_jacobian(
        input_names=["T_t2"],
        derr_approx="centered_differences",
        step=5e-2,
        threshold=1e-5,
    )


def test_duct_loss_models_are_optional():
    from apu_mdao.disciplines.apu import (
        bleed_line_pressure_ratio,
        pressure_loss_pi,
    )

    clean = ExhaustDuct()
    inp = {"P_0": np.array([101325.0]), "pi_exh": np.array([0.97])}
    r_clean = clean.execute(inp)
    # ExhaustDuct sets P_t5 = P_0 / pi_exh so the turbine expands to the
    # required exhaust total pressure (tutorial Fase 2 convention).
    assert float(r_clean["P_t5"].item()) == pytest.approx(101325.0 / 0.97)

    assert pressure_loss_pi(pi_duct=0.97) == pytest.approx(0.97)
    lossy = pressure_loss_pi(
        pi_duct=0.97, loss_coeff_flow=0.2, mass_flow_rel=1.0
    )
    mach_lossy = pressure_loss_pi(
        pi_duct=0.97, loss_coeff_mach=0.1, mach=0.5
    )
    assert lossy < 0.97
    assert mach_lossy < 0.97
    assert bleed_line_pressure_ratio(2.0) < bleed_line_pressure_ratio(0.5)
