"""Configuration and dataset I/O (YAML/JSON/CSV)."""

from __future__ import annotations

from apu_mdao.io import (
    MissionPoint,
    TradeoffConfig,
    default_tradeoff_config,
    load_config,
    load_records,
    save_config,
    save_records,
)


def test_default_tradeoff_config_values():
    cfg = default_tradeoff_config()
    assert isinstance(cfg, TradeoffConfig)
    assert len(cfg.mission) == 4
    assert cfg.mission[0] == MissionPoint("dp", 0.0, 0.0, 0.0, 1.0, 90.0e3, 0.35)
    assert cfg.apu.enable_igv is False
    assert cfg.apu.enable_eductor is False
    assert sum(p.weight for p in cfg.mission) == 1.0


def test_config_yaml_and_json_roundtrip(tmp_path):
    from dataclasses import replace

    cfg = default_tradeoff_config()
    cfg.apu.enable_igv = True
    cfg.apu.n_stages = 2
    cfg.apu.enable_cooling = True
    cfg = replace(
        cfg,
        cooling=replace(cfg.cooling, coolant_design_dt=35.0),
        eductor=replace(cfg.eductor, backpressure_reduction=0.05),
        rotary=replace(cfg.rotary, compression_ratio=9.0),
    )
    cfg.mission[2].dT_isa = 36.0

    for suffix in (".json", ".yaml"):
        path = tmp_path / f"case{suffix}"
        save_config(cfg, path)
        assert path.exists()
        loaded = load_config(path)
        assert loaded.apu.enable_igv is True
        assert loaded.apu.n_stages == 2
        assert loaded.apu.enable_cooling is True
        assert loaded.cooling.coolant_design_dt == 35.0
        assert loaded.eductor.backpressure_reduction == 0.05
        assert loaded.rotary.compression_ratio == 9.0
        assert loaded.mission[2].dT_isa == 36.0
        assert len(loaded.mission) == 4


def test_records_json_and_csv_roundtrip(tmp_path):
    rows = [
        {"architecture": "apu", "point": "dp", "mf_kgh": 110.1, "feasible": 1.0},
        {"architecture": "rotary", "point": "dp", "mf_kgh": 35.2, "feasible": 1.0},
    ]
    json_path = tmp_path / "records.json"
    csv_path = tmp_path / "records.csv"
    save_records(rows, json_path)
    save_records(rows, csv_path)
    from_json = load_records(json_path)
    assert from_json == rows
    from_csv = load_records(csv_path)
    assert len(from_csv) == 2
    assert from_csv[0]["architecture"] == "apu"
    assert float(from_csv[0]["mf_kgh"]) == 110.1
