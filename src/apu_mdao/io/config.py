"""Configuration schemas (YAML/JSON) and shared study dataclasses."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field, fields, is_dataclass
from pathlib import Path
from typing import Any

from apu_mdao.disciplines.subsystems.cooling import CoolingConfig
from apu_mdao.disciplines.subsystems.eductor import EductorConfig
from apu_mdao.disciplines.rotary.engine import RotaryEngineConfig


@dataclass
class MissionPoint:
    """One boundary-condition point of a weighted mission."""

    name: str = "dp"
    altitude_m: float = 0.0
    dT_isa: float = 0.0
    mach: float = 0.0
    m_bleed: float = 1.0
    P_elec: float = 90.0e3
    weight: float = 1.0


@dataclass
class APUConfig:
    """Design and boundary parameters for the APU architecture."""

    m_core: float = 2.0
    m_bleed: float = 1.0
    pi_c: float = 6.0
    eta_c: float = 0.82
    pi_lc: float = 3.5
    eta_lc: float = 0.80
    pi_b: float = 0.96
    eta_b: float = 0.985
    eta_t: float = 0.86
    eta_m: float = 0.98
    pi_d: float = 0.985
    pi_exh: float = 0.97
    P_elec: float = 90.0e3
    W_acc: float = 12.0e3
    eta_gen: float = 0.92
    eta_gb: float = 0.97
    LHV: float = 43.1e6
    T_t4_guess: float = 1080.0
    enable_igv: bool = False
    n_stages: int = 1
    enable_cooling: bool = False
    enable_eductor: bool = False
    cooling: CoolingConfig = field(default_factory=CoolingConfig)
    eductor: EductorConfig = field(default_factory=EductorConfig)


@dataclass
class TradeoffConfig:
    """Full study configuration for APU vs rotary trade-off."""

    mission: list[MissionPoint] = field(
        default_factory=lambda: [
            MissionPoint("dp", 0.0, 0.0, 0.0, 1.0, 90.0e3, 0.35),
            MissionPoint("no_bleed", 0.0, 0.0, 0.0, 0.0, 90.0e3, 0.35),
            MissionPoint("mes", 0.0, 35.0, 0.0, 1.3, 40.0e3, 0.10),
            MissionPoint("alt6", 6000.0, 0.0, 0.5, 0.5, 60.0e3, 0.20),
        ]
    )
    apu: APUConfig = field(default_factory=APUConfig)
    rotary: RotaryEngineConfig = field(default_factory=RotaryEngineConfig)
    cooling: CoolingConfig = field(default_factory=CoolingConfig)
    eductor: EductorConfig = field(default_factory=EductorConfig)
    # Declared conceptual mass/volume correlations (not weight databases)
    apu_mass_per_kw_kg: float = 3.2
    apu_volume_per_kw_m3: float = 4.5e-3
    cooling_mass_per_kw_kg: float = 1.8
    cooling_volume_per_kw_m3: float = 2.5e-3
    # Conceptual thermal-load shares for the trade-off boundary conditions
    apu_heat_fraction_fuel: float = 0.16
    apu_heat_fraction_elec: float = 0.08
    rotary_heat_fraction_elec: float = 0.08
    max_EGT_C: float = 650.0
    max_EGT_rotary_C: float = 900.0


def _to_plain(obj: Any) -> Any:
    if is_dataclass(obj):
        return {k: _to_plain(v) for k, v in asdict(obj).items()}
    if isinstance(obj, (list, tuple)):
        return [_to_plain(v) for v in obj]
    if isinstance(obj, dict):
        return {str(k): _to_plain(v) for k, v in obj.items()}
    return obj


def _from_plain(cls: type, data: Any) -> Any:
    if data is None:
        return None
    if not is_dataclass(cls):
        return data
    if isinstance(data, cls):
        return data
    kwargs: dict[str, Any] = {}
    hints = {f.name: f for f in fields(cls)}
    for name, f in hints.items():
        if name not in data:
            continue
        val = data[name]
        ftype = f.type
        if isinstance(val, dict):
            if ftype is CoolingConfig or ftype == "CoolingConfig":
                kwargs[name] = _from_plain(CoolingConfig, val)
                continue
            if ftype is EductorConfig or ftype == "EductorConfig":
                kwargs[name] = _from_plain(EductorConfig, val)
                continue
            if ftype is APUConfig or ftype == "APUConfig":
                kwargs[name] = _from_plain(APUConfig, val)
                continue
            if ftype is RotaryEngineConfig or ftype == "RotaryEngineConfig":
                kwargs[name] = _from_plain(RotaryEngineConfig, val)
                continue
        if name == "mission" and isinstance(val, list):
            kwargs[name] = [_from_plain(MissionPoint, item) for item in val]
            continue
        kwargs[name] = val
    return cls(**kwargs)


def default_tradeoff_config() -> TradeoffConfig:
    return TradeoffConfig()


def load_config(path: str | Path) -> TradeoffConfig:
    """Load a YAML or JSON trade-off configuration file."""
    path = Path(path)
    text = path.read_text(encoding="utf-8")
    if path.suffix.lower() in {".yaml", ".yml"}:
        try:
            from ruamel.yaml import YAML

            yaml = YAML(typ="safe")
            data = yaml.load(text)
        except Exception as exc:  # pragma: no cover - dependency/environment error
            raise RuntimeError(
                f"No se pudo leer YAML con ruamel.yaml ({exc}). "
                "Instala ruamel.yaml o usa un archivo JSON."
            ) from exc
    else:
        data = json.loads(text)
    return _from_plain(TradeoffConfig, data)


def save_config(config: TradeoffConfig, path: str | Path) -> Path:
    """Persist a trade-off configuration as YAML or JSON (by suffix)."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    plain = _to_plain(config)
    if path.suffix.lower() in {".yaml", ".yml"}:
        from ruamel.yaml import YAML

        yaml = YAML()
        yaml.default_flow_style = False
        with path.open("w", encoding="utf-8") as stream:
            yaml.dump(plain, stream)
    else:
        path.write_text(json.dumps(plain, indent=2, ensure_ascii=False), encoding="utf-8")
    return path
