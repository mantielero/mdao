"""On-design APU MDA baselines and Jacobian checks."""

from __future__ import annotations

import numpy as np
import pytest

from apu_mdao.workflows.on_design import (
    build_on_design_mda_cantera,
    build_on_design_mda_coolprop,
    run_on_design_cases,
    save_n2_diagram,
    verify_jacobians_cantera,
    verify_jacobians_coolprop,
)

# Tutorial Fase 2 baseline (CoolProp)
COOLPROP_BASELINE = {
    "Tierra ISA - Solo electrico (No Bleed)": (598.1, 325.3, 64.9),
    "Tierra ISA - ECS nominal + 90 kW": (815.2, 484.5, 108.0),
    "Tierra ISA+35 C - MES (1.3 kg/s + 40 kW)": (915.9, 559.0, 117.6),
}


@pytest.fixture(scope="module")
def coolprop_mda():
    return build_on_design_mda_coolprop()


def test_coolprop_on_design_cases_match_tutorial_baseline(coolprop_mda):
    records = run_on_design_cases(coolprop_mda)
    assert len(records) == 3
    for rec in records:
        ref_T4, ref_EGT, ref_mf = COOLPROP_BASELINE[rec["case"]]
        assert rec["T_t4_C"] == pytest.approx(ref_T4, abs=0.15)
        assert rec["EGT_C"] == pytest.approx(ref_EGT, abs=0.15)
        assert rec["mf_kgh"] == pytest.approx(ref_mf, abs=0.15)
        assert rec["W_t_kW"] > 0.0
        assert rec["shaft_residual_W"] == pytest.approx(0.0, abs=1.0)


def test_coolprop_jacobian_verification(coolprop_mda):
    result = verify_jacobians_coolprop()
    assert result == {
        "Combustor": True,
        "Turbine": True,
        "ShaftBalance": True,
        "LoadCompressor": True,
        "CoreCompressor": True,
    }


def test_cantera_on_design_regression():
    mda, mix = build_on_design_mda_cantera()
    res = mda.execute(
        {
            "T_0": np.array([288.15]),
            "P_0": np.array([101325.0]),
            "M_0": np.array([0.0]),
            "m_core": np.array([2.0]),
            "m_bleed": np.array([1.0]),
            "P_elec": np.array([90000.0]),
        }
    )
    assert float(res["T_t4"].item()) == pytest.approx(1083.574, abs=0.05)
    assert float(res["T_t5"].item()) == pytest.approx(760.887, abs=0.05)
    assert float(res["m_f"].item()) == pytest.approx(0.0305845, rel=2e-4)
    assert "shaft_residual" in res
    assert abs(float(res["shaft_residual"].item())) < 1.0


def test_cantera_jacobian_verification():
    mda, _ = build_on_design_mda_cantera()
    by_name = {d.name: d for d in mda.disciplines}
    result = verify_jacobians_cantera(
        by_name["CanteraCombustor"],
        by_name["CanteraTurbine"],
        by_name["CanteraShaftBalance"],
    )
    assert result == {
        "CanteraCombustor": True,
        "CanteraTurbine": True,
        "CanteraShaftBalance": True,
    }


def test_save_n2_diagram(coolprop_mda, tmp_path):
    path = tmp_path / "n2.png"
    save_n2_diagram(coolprop_mda, str(path))
    assert path.exists()
    assert path.stat().st_size > 1000
