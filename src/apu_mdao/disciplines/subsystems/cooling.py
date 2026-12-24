"""Cooling system shared by the APU and the rotary-engine architecture.

The model is intentionally explicit and conceptual because no radiator /
heat-exchanger geometry was supplied:

* a heat load ``Q_heat`` [W] (turbine cooling bleed, oil/electronics, rotary
  housing coolant) is rejected to ambient through a coolant loop;
* coolant outlet temperature is estimated with a specified coolant capacity
  rate and checked against ``T_coolant_max``;
* auxiliary shaft/electrical power for pumps and fan is ``W_cool_aux``;
* pressure penalties on the main gas path are represented by explicit total
  pressure ratios (``pi_cooler``) and cooling bleed fractions;
* optional bleed extraction fraction reduces the core mass flow and adds its
  own pressure-loss factor.

No geometry is assumed; all coefficients are declared defaults and can be
overridden through :class:`CoolingConfig`.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from typing import Any

import numpy as np
from gemseo.core.discipline import Discipline

from apu_mdao.disciplines._common import fill_scalar_jacobian, finite_difference_jacobian


@dataclass(frozen=True)
class CoolingConfig:
    """Conceptual cooling-system parameters (explicit assumptions)."""

    coolant_cp: float = 3500.0  # J/(kg*K), oil/water-glycol equivalent
    coolant_mass_flow: float = 0.0  # 0 -> derived from heat load
    coolant_design_dt: float = 40.0  # K coolant temperature rise at design
    T_coolant_max_C: float = 115.0
    pump_efficiency: float = 0.70
    fan_efficiency: float = 0.65
    radiator_pressure_drop_pa: float = 800.0
    aux_power_fraction: float = 0.018  # fan+pump electric power / heat rejected
    pi_cooler: float = 0.985  # total pressure ratio of cooled main-flow path
    bleed_cooling_fraction: float = 0.0  # fraction of core flow diverted to cooling
    bleed_duct_pi: float = 0.97
    mass_per_kw_kg: float = 2.0
    volume_per_kw_m3: float = 3.0e-3


class CoolingSystemModel:
    """Shared cooling/thermal-management model."""

    def __init__(self, config: CoolingConfig | None = None) -> None:
        self.cfg = config or CoolingConfig()

    def evaluate(
        self,
        Q_heat: float,
        T_0: float,
        m_core: float = 2.0,
        bleed_fraction: float | None = None,
    ) -> dict[str, float]:
        cfg = self.cfg
        Q = max(float(Q_heat), 0.0)
        T_0 = float(T_0)
        m_core = max(float(m_core), 1e-6)
        frac = cfg.bleed_cooling_fraction if bleed_fraction is None else float(bleed_fraction)
        frac = float(np.clip(frac, 0.0, 0.35))

        # Coolant flow from energy balance if not fixed
        m_coolant = cfg.coolant_mass_flow
        if m_coolant <= 0.0:
            m_coolant = Q / max(cfg.coolant_cp * cfg.coolant_design_dt, 1.0)
        dT_coolant = Q / max(m_coolant * cfg.coolant_cp, 1.0)
        T_coolant_out_K = T_0 + dT_coolant
        T_coolant_out_C = T_coolant_out_K - 273.15
        T_margin_K = (cfg.T_coolant_max_C + 273.15) - T_coolant_out_K

        # Auxiliary power and pressure penalties
        W_aux = cfg.aux_power_fraction * Q
        # cooled main path pressure ratio and cooling bleed removal
        m_bleed_cool = frac * m_core
        m_core_effective = m_core - m_bleed_cool
        pi_cooler = float(np.clip(cfg.pi_cooler, 0.5, 1.0))
        Q_rejected = Q + W_aux
        thermal_eff = Q / max(Q + W_aux, 1.0)
        feasible = 1.0 if T_margin_K >= 0.0 else 0.0
        return {
            "Q_rejected": Q_rejected,
            "Q_heat": Q,
            "m_coolant": m_coolant,
            "T_coolant_out_K": T_coolant_out_K,
            "T_coolant_out_C": T_coolant_out_C,
            "T_margin_K": T_margin_K,
            "W_cool_aux": W_aux,
            "m_bleed_cool": m_bleed_cool,
            "m_core_effective": m_core_effective,
            "pi_cooler": pi_cooler,
            "bleed_fraction": frac,
            "thermal_efficiency_cooling": thermal_eff,
            "feasible": feasible,
        }


class CoolingSystemDiscipline(Discipline):
    """GEMSEO discipline for the shared cooling/thermal-management model."""

    _INPUTS = ("Q_heat", "T_0", "m_core", "bleed_fraction")
    _OUTPUTS = (
        "Q_rejected", "m_coolant", "T_coolant_out_K", "T_coolant_out_C",
        "T_margin_K", "W_cool_aux", "m_bleed_cool", "m_core_effective",
        "pi_cooler", "thermal_efficiency_cooling", "feasible",
    )

    def __init__(
        self,
        config: CoolingConfig | None = None,
        name: str = "CoolingSystem",
    ) -> None:
        super().__init__(name=name)
        self.config = config or CoolingConfig()
        self.model = CoolingSystemModel(self.config)
        self.io.input_grammar.update_from_names(self._INPUTS)
        self.io.output_grammar.update_from_names(self._OUTPUTS)
        self.io.input_grammar.defaults.update(
            {
                "Q_heat": np.array([150.0e3]),
                "T_0": np.array([288.15]),
                "m_core": np.array([2.0]),
                "bleed_fraction": np.array([self.config.bleed_cooling_fraction]),
            }
        )

    def _evaluate_flat(self, x: Mapping[str, float]) -> dict[str, float]:
        r = self.model.evaluate(
            x["Q_heat"], x["T_0"], x["m_core"], x["bleed_fraction"]
        )
        return {
            "Q_rejected": r["Q_rejected"],
            "m_coolant": r["m_coolant"],
            "T_coolant_out_K": r["T_coolant_out_K"],
            "T_coolant_out_C": r["T_coolant_out_C"],
            "T_margin_K": r["T_margin_K"],
            "W_cool_aux": r["W_cool_aux"],
            "m_bleed_cool": r["m_bleed_cool"],
            "m_core_effective": r["m_core_effective"],
            "pi_cooler": r["pi_cooler"],
            "thermal_efficiency_cooling": r["thermal_efficiency_cooling"],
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
        steps = {"Q_heat": 1.0, "T_0": 1e-3, "m_core": 1e-4, "bleed_fraction": 1e-4}
        derivs = finite_difference_jacobian(
            self._evaluate_flat, base, self._INPUTS, self._OUTPUTS, steps
        )
        fill_scalar_jacobian(
            self, derivs, self._INPUTS, self._OUTPUTS, input_names, output_names
        )
