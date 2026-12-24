"""Off-design envelope, map and Jacobian verification."""

from __future__ import annotations

import numpy as np
import pytest

from apu_mdao.workflows.off_design import (
    mapping_arrays,
    run_off_design_cases,
    verify_jacobians_off_design,
)

EXPECTED_ENVELOPE = {
    "DP ISA": (810.42, 487.74, 110.10),
    "No Bleed": (607.62, 349.09, 71.00),
    "MES +35 C": (1003.45, 649.57, 120.87),
    "6 km M=0.5": (660.60, 346.09, 53.37),
    "9 km M=0.7": (621.80, 296.67, 39.40),
}


@pytest.fixture(scope="module")
def od_run():
    return run_off_design_cases(include_mes_fase3_comparison=True)


def test_off_design_envelope_matches_baseline(od_run):
    results = od_run["results"]
    assert len(results) == 5
    for rec in results:
        T4, EGT, mf = EXPECTED_ENVELOPE[rec["corto"]]
        assert rec["T_t4_C"] == pytest.approx(T4, abs=0.25)
        assert rec["EGT_C"] == pytest.approx(EGT, abs=0.25)
        assert rec["mf_kgh"] == pytest.approx(mf, abs=0.25)
        assert rec["SM_pct"] > 0.0
        assert abs(rec["flow_err"]) < 1e-4

    dp = results[0]
    assert dp["m_core"] == pytest.approx(2.0, abs=1e-4)
    assert dp["pi_c"] == pytest.approx(6.0, abs=1e-4)
    mes = results[2]
    assert mes["m_core"] == pytest.approx(1.6933, abs=2e-3)
    assert mes["pi_c"] == pytest.approx(5.5544, abs=2e-3)
    assert mes["SM_pct"] == pytest.approx(10.5, abs=0.05)


def test_phase3_phase4_mes_comparison(od_run):
    comp = od_run["comparison_f3_f4_mes"]
    assert comp["m_core_f3"] == pytest.approx(2.0)
    assert comp["m_core_f4"] == pytest.approx(1.6933, abs=2e-3)
    assert comp["pi_c_f3"] == pytest.approx(6.0)
    assert comp["pi_c_f4"] == pytest.approx(5.5544, abs=2e-3)
    assert comp["T_t4_f3_C"] == pytest.approx(909.85, abs=0.3)
    assert comp["T_t4_f4_C"] == pytest.approx(1003.45, abs=0.3)
    assert comp["mf_f3_kgh"] == pytest.approx(120.40, abs=0.2)
    assert comp["mf_f4_kgh"] == pytest.approx(120.87, abs=0.2)


def test_off_design_jacobian_verification(od_run):
    bundle = od_run["bundle"]
    result = verify_jacobians_off_design(
        bundle["cc_map"], bundle["turb_map"], bundle["flow_balance"]
    )
    assert result == {
        "CompressorMap": True,
        "TurbineMap": True,
        "FlowBalance": True,
    }


def test_compressor_map_arrays(od_run):
    arrs = mapping_arrays(od_run["bundle"]["cc_map"])
    assert arrs["n_grid"].shape == (60,)
    assert arrs["beta_grid"].shape == (45,)
    for key in ("m_corr_rel", "pi_c", "eta_c"):
        assert arrs[key].shape == (60, 45)
        assert np.all(np.isfinite(arrs[key]))
    assert np.all(arrs["eta_c"] > 0.0)
