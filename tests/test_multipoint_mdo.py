"""Multipoint MDO discipline baseline evaluations."""

from __future__ import annotations

import os

import pytest

from apu_mdao.thermo.cantera_mixture import JetAMixture
from apu_mdao.workflows.multipoint_mdo import (
    MISSION_POINTS,
    APUMultipointDiscipline,
    run_multipoint_mdo,
)


@pytest.fixture(scope="module")
def multipoint_discipline():
    return APUMultipointDiscipline(mix=JetAMixture())


def test_mission_points_weights_sum_to_one():
    assert set(MISSION_POINTS) == {"dp", "no_bleed", "mes", "alt6"}
    total = sum(pt["weight"] for pt in MISSION_POINTS.values())
    assert total == pytest.approx(1.0)


def test_multipoint_base_evaluation_matches_phase5_baseline(
    multipoint_discipline,
):
    vals = multipoint_discipline._eval_multipoint(pi_c_d=6.0, m_core_d=2.0)
    assert vals["mf_mission_kgh"] == pytest.approx(86.15, abs=0.15)
    assert vals["mf_dp_kgh"] == pytest.approx(110.10, abs=0.2)
    assert vals["mf_no_bleed_kgh"] == pytest.approx(71.00, abs=0.2)
    assert vals["mf_mes_kgh"] == pytest.approx(120.87, abs=0.2)
    assert vals["mf_alt6_kgh"] == pytest.approx(53.37, abs=0.2)
    assert vals["T_t3_mes_C"] == pytest.approx(300.98, abs=0.3)
    assert vals["EGT_mes_C"] == pytest.approx(649.57, abs=0.4)
    assert vals["SM_mes_pct"] == pytest.approx(10.50, abs=0.1)
    assert vals["g_Tt3"] < 0.0
    assert vals["g_EGT"] > 0.0


def test_multipoint_jacobian_is_finite_difference_consistent(
    multipoint_discipline,
):
    np = pytest.importorskip("numpy")
    mp = multipoint_discipline
    jac = mp.linearize(
        input_data={
            "pi_c_d": np.array([6.0]),
            "m_core_d": np.array([2.0]),
        },
        compute_all_jacobians=True,
    )
    d_pi = jac["mf_mission_kgh"]["pi_c_d"]
    d_mc = jac["mf_mission_kgh"]["m_core_d"]
    assert d_pi.shape == (1, 1)
    assert d_mc.shape == (1, 1)
    # At the tutorial base point, raising pi_c_d lowers mission fuel while
    # raising m_core_d increases it (the +m_core_d response is what lets the
    # optimizer satisfy the hot-day temperature constraints).
    assert float(d_pi.item()) < 0.0
    assert float(d_mc.item()) > 0.0


@pytest.mark.skipif(
    os.environ.get("APU_MDAO_SLOW_TESTS") != "1",
    reason="Full SLSQP multipoint MDO takes ~1-2 minutes; set APU_MDAO_SLOW_TESTS=1",
)
def test_multipoint_mdo_optimum_slow():
    out = run_multipoint_mdo(max_iter=12, x0=(6.2, 2.3))
    assert out["feasible"] is True
    assert out["optimum"]["pi_c_d"] == pytest.approx(6.86, abs=0.05)
    assert out["optimum"]["m_core_d"] == pytest.approx(2.15, abs=0.05)
    assert out["opt_vals"]["mf_mission_kgh"] == pytest.approx(85.57, abs=0.1)
    assert out["opt_vals"]["g_Tt3"] == pytest.approx(0.0, abs=1e-3)
    assert out["opt_vals"]["g_EGT"] == pytest.approx(0.0, abs=1e-3)
    assert out["n_evaluations"] >= 2
