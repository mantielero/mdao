"""Trade-off study (APU vs rotary) and mission envelope outputs."""

from __future__ import annotations

from apu_mdao.io import load_records
from apu_mdao.workflows.tradeoff import estimate_mass_volume, run_tradeoff_study


def test_tradeoff_study_with_sweeps_plots_and_data(tmp_path):
    plot_dir = tmp_path / "plots"
    data_dir = tmp_path / "data"
    out = run_tradeoff_study(
        plot_dir=plot_dir,
        data_dir=data_dir,
        include_sweeps=True,
        include_eductor_variants=True,
    )
    summary = out["summary"]
    assert set(summary) >= {"apu", "rotary", "delta_pct", "sizing"}
    assert summary["apu"]["all_feasible"] is True
    assert len(out["mission_records"]) == 8
    assert len(out["sweep_records"]) == 24
    assert len(out["feasibility_records"]) == 60
    assert len(out["eductor_records"]) == 4
    assert out["figures"]
    for key, path in out["figures"].items():
        assert path.startswith(str(plot_dir))
        assert (plot_dir / path.split("/")[-1]).exists()
        assert (plot_dir / path.split("/")[-1]).stat().st_size > 1000

    assert (data_dir / "tradeoff_mission.json").exists()
    assert (data_dir / "tradeoff_mission.csv").exists()
    assert (data_dir / "tradeoff_sweeps.json").exists()
    assert (data_dir / "tradeoff_feasibility.json").exists()
    assert (data_dir / "tradeoff_eductor.json").exists()
    assert (data_dir / "tradeoff_summary.json").exists()
    assert len(load_records(data_dir / "tradeoff_mission.json")) == 8

    # Weighted summary: APU consumes more fuel but delivers same useful load.
    assert summary["apu"]["weighted_mf_kgh"] > summary["rotary"]["weighted_mf_kgh"]
    assert summary["delta_pct"]["weighted_mf_kgh"] > 0.0
    assert summary["apu"]["weighted_useful_kW"] > 0.0


def test_eductor_variants_are_explicit_flags(tmp_path):
    out = run_tradeoff_study(
        plot_dir=tmp_path / "plots",
        include_sweeps=False,
        include_eductor_variants=True,
    )
    rows = out["eductor_records"]
    off = [r for r in rows if r["eductor_enabled"] < 0.5]
    on = [r for r in rows if r["eductor_enabled"] > 0.5]
    assert len(off) == 2 and len(on) == 2
    assert all(r["eductor_m_secondary_kgs"] == 0.0 for r in off)
    assert all(r["eductor_m_secondary_kgs"] > 0.0 for r in on)
    assert all(r["eductor_ventilation_gain_kgs"] > 0.0 for r in on)


def test_mass_volume_correlation():
    from apu_mdao.io import default_tradeoff_config

    cfg = default_tradeoff_config()
    apu = estimate_mass_volume("apu", 200.0, 150.0, cfg, eductor_enabled=False)
    apu_edu = estimate_mass_volume("apu", 200.0, 150.0, cfg, eductor_enabled=True)
    rotary = estimate_mass_volume("rotary", 200.0, 150.0, cfg, eductor_enabled=False)
    assert apu_edu["mass_kg"] > apu["mass_kg"]
    assert apu_edu["volume_m3"] > apu["volume_m3"]
    assert apu["mass_kg"] > rotary["mass_kg"]
