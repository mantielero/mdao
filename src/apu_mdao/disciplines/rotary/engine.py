"""Equivalent 0D / mean-value model of a rotary (Wankel-type) engine.

No rotary-engine map or geometry was supplied in the tutorial material.  The
defaults below are an explicitly declared *conceptual* model for trade-off
studies, not a validated engine deck:

* ideal Otto-like cycle efficiency ``1 - CR^(1-gamma)`` for the thermodynamic
  reference, corrected by combustion and mechanical efficiencies;
* swept-volume air flow with speed-dependent volumetric efficiency;
* part-load brake-efficiency map and pumping/leakage penalty;
* energy split of fuel input into brake power, cooling heat rejected to the
  shared cooling subsystem, exhaust heat and unaccounted losses.

The discipline returns strict SI units and is therefore directly comparable
with the APU disciplines under identical ambient / load boundary conditions.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from typing import Any

import numpy as np
from gemseo.core.discipline import Discipline

from apu_mdao.disciplines._common import fill_scalar_jacobian, finite_difference_jacobian
from apu_mdao.thermo.atmosphere import R_AIR


@dataclass(frozen=True)
class RotaryEngineConfig:
    """Conceptual rotary-engine parameters (explicit assumptions)."""

    displacement_m3_per_rev: float = 2.6e-3  # total swept volume per eccentric rev
    rpm_design: float = 6000.0
    compression_ratio: float = 8.5
    gamma: float = 1.35
    eta_combustion: float = 0.97
    eta_mechanical: float = 0.88
    eta_volumetric_design: float = 0.90
    pumping_loss_fraction: float = 0.06  # fraction of indicated work
    cooling_heat_fraction: float = 0.27  # share of fuel power rejected to coolant
    exhaust_heat_fraction: float = 0.33  # share of fuel power leaving with exhaust
    lhv: float = 43.1e6
    afr_stoich: float = 14.7
    cp_exhaust: float = 1150.0
    T_ref: float = 288.15
    P_ref: float = 101325.0
    mass_per_kw_kg: float = 1.6
    volume_per_kw_m3: float = 2.2e-3


class RotaryEngineModel:
    """Mean-value rotary engine calculation in SI units."""

    def __init__(self, config: RotaryEngineConfig | None = None) -> None:
        self.cfg = config or RotaryEngineConfig()

    # -- cycle / map helpers --------------------------------------------------
    def ideal_otto_efficiency(self) -> float:
        cfg = self.cfg
        return 1.0 - cfg.compression_ratio ** (1.0 - cfg.gamma)

    def volumetric_efficiency(self, T_0: float, P_0: float, N_rel: float) -> float:
        # Intake density already enters ``air_mass_flow`` through rho_0; the
        # volumetric efficiency only accounts for speed and hot-day breathing.
        cfg = self.cfg
        base = cfg.eta_volumetric_design
        base *= 1.0 - 0.35 * (N_rel - 1.0) ** 2
        base *= 1.0 - 0.15 * (T_0 - cfg.T_ref) / cfg.T_ref
        return float(np.clip(base, 0.15, 1.15))

    def air_mass_flow(self, T_0: float, P_0: float, N_rel: float) -> float:
        cfg = self.cfg
        rho_0 = P_0 / (R_AIR * T_0)
        rpm = cfg.rpm_design * max(N_rel, 0.0)
        swept_flow = cfg.displacement_m3_per_rev * rpm / 60.0
        return rho_0 * swept_flow * self.volumetric_efficiency(T_0, P_0, N_rel)

    def brake_efficiency(self, load_frac: float, N_rel: float) -> float:
        cfg = self.cfg
        eta_ideal = self.ideal_otto_efficiency()
        eta_ref = eta_ideal * cfg.eta_combustion * cfg.eta_mechanical
        eta_ref *= 1.0 - cfg.pumping_loss_fraction
        # part-load and speed penalties (conceptual parabolic map)
        eta_load = 1.0 - 0.30 * (np.clip(load_frac, 0.05, 1.2) - 0.80) ** 2
        eta_speed = 1.0 - 0.05 * (N_rel - 1.0) ** 2
        return float(np.clip(eta_ref * eta_load * eta_speed, 0.05, 0.50))

    def evaluate(
        self, P_shaft: float, T_0: float, P_0: float, N_rel: float
    ) -> dict[str, float]:
        """Evaluate fuel flow, thermal balance and EGT for a shaft load."""
        cfg = self.cfg
        P_shaft = max(float(P_shaft), 0.0)
        T_0 = float(T_0)
        P_0 = float(P_0)
        N_rel = max(float(N_rel), 0.05)

        m_air_avail = self.air_mass_flow(T_0, P_0, N_rel)
        m_f_max = m_air_avail / cfg.afr_stoich
        eta_at_max = self.brake_efficiency(1.0, N_rel)
        P_max = m_f_max * cfg.lhv * eta_at_max
        load_request = P_shaft / max(P_max, 1.0)
        load_frac = float(np.clip(load_request, 0.0, 1.2))

        eta_b = self.brake_efficiency(max(load_frac, 0.05), N_rel)
        m_f = P_shaft / max(eta_b * cfg.lhv, 1.0)
        m_air_req = m_f * cfg.afr_stoich
        # If air-limited, fuel is capped and the engine cannot meet the load
        air_excess = m_air_avail / max(m_air_req, 1e-12) if m_f > 0 else 1.0
        m_f_effective = min(m_f, m_f_max) if load_frac > 1.0 else m_f
        P_actual = m_f_effective * cfg.lhv * eta_b

        fuel_power = m_f_effective * cfg.lhv
        Q_cooling = cfg.cooling_heat_fraction * fuel_power
        Q_exhaust = cfg.exhaust_heat_fraction * fuel_power
        Q_other = max(fuel_power - P_actual - Q_cooling - Q_exhaust, 0.0)

        # Compression temperature and adiabatic peak temperature estimate
        T_comp = T_0 * cfg.compression_ratio ** (cfg.gamma - 1.0)
        m_exh = m_air_req + m_f_effective
        T_peak = T_comp + (
            cfg.eta_combustion * m_f_effective * cfg.lhv
        ) / max(m_exh * cfg.cp_exhaust, 1.0)
        # Exhaust temperature from exhaust enthalpy share + ambient inlet reference
        T_exh = T_0 + Q_exhaust / max(m_exh * cfg.cp_exhaust, 1.0)
        SFC = m_f_effective / max(P_actual, 1.0) if P_actual > 0 else 0.0

        return {
            "P_shaft": P_actual,
            "P_load_request": P_shaft,
            "P_max": P_max,
            "load_frac": load_frac,
            "m_f": m_f_effective,
            "SFC": SFC,
            "eta_brake": eta_b,
            "T_0": T_0,
            "P_0": P_0,
            "EGT_K": T_exh,
            "T_peak_K": T_peak,
            "Q_cooling": Q_cooling,
            "Q_exhaust": Q_exhaust,
            "Q_other": Q_other,
            "m_air": m_air_req,
            "m_exh": m_exh,
            "air_excess": air_excess,
            "feasible": 1.0 if (air_excess >= 1.0 - 1e-9 and load_request <= 1.2) else 0.0,
            "eta_otto": self.ideal_otto_efficiency(),
        }


class RotaryEngineDiscipline(Discipline):
    """GEMSEO discipline wrapper around :class:`RotaryEngineModel`."""

    _INPUTS = ("P_shaft", "T_0", "P_0", "N_rel")
    _OUTPUTS = (
        "P_shaft_actual", "P_max", "load_frac", "m_f", "SFC", "eta_brake",
        "EGT_K", "T_peak_K", "Q_cooling", "Q_exhaust", "Q_other",
        "m_air", "m_exh", "air_excess", "feasible",
    )

    def __init__(
        self,
        config: RotaryEngineConfig | None = None,
        name: str = "RotaryEngine",
    ) -> None:
        super().__init__(name=name)
        self.config = config or RotaryEngineConfig()
        self.model = RotaryEngineModel(self.config)
        self.io.input_grammar.update_from_names(self._INPUTS)
        self.io.output_grammar.update_from_names(self._OUTPUTS)
        self.io.input_grammar.defaults.update(
            {
                "P_shaft": np.array([90.0e3]),
                "T_0": np.array([288.15]),
                "P_0": np.array([101325.0]),
                "N_rel": np.array([1.0]),
            }
        )

    def _evaluate_flat(self, x: Mapping[str, float]) -> dict[str, float]:
        r = self.model.evaluate(x["P_shaft"], x["T_0"], x["P_0"], x["N_rel"])
        return {
            "P_shaft_actual": r["P_shaft"],
            "P_max": r["P_max"],
            "load_frac": r["load_frac"],
            "m_f": r["m_f"],
            "SFC": r["SFC"],
            "eta_brake": r["eta_brake"],
            "EGT_K": r["EGT_K"],
            "T_peak_K": r["T_peak_K"],
            "Q_cooling": r["Q_cooling"],
            "Q_exhaust": r["Q_exhaust"],
            "Q_other": r["Q_other"],
            "m_air": r["m_air"],
            "m_exh": r["m_exh"],
            "air_excess": r["air_excess"],
            "feasible": r["feasible"],
        }

    def _run(self, input_data: Mapping[str, Any]) -> dict[str, np.ndarray]:
        flat = {name: float(input_data[name].item()) for name in self._INPUTS}
        out = self._evaluate_flat(flat)
        return {k: np.array([v]) for k, v in out.items()}

    def _compute_jacobian(
        self,
        input_names: Iterable[str] = (),
        output_names: Iterable[str] = (),
    ) -> None:
        data = self.io.data
        base = {name: float(data[name].item()) for name in self._INPUTS}
        steps = {"P_shaft": 1.0, "T_0": 1e-3, "P_0": 1.0, "N_rel": 1e-4}
        derivs = finite_difference_jacobian(
            self._evaluate_flat, base, self._INPUTS, self._OUTPUTS, steps
        )
        fill_scalar_jacobian(
            self, derivs, self._INPUTS, self._OUTPUTS, input_names, output_names
        )
