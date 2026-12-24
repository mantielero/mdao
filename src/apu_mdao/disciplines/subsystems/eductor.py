"""Optional eductor (jet pump) model for ventilation / back-pressure control.

No ejector geometry (throat area, nozzle CD, diffuser recovery) was supplied in
the tutorial. This module therefore exposes a compact, explicit 0D model with
declared coefficients:

* primary flow ``m_p`` at total pressure ``P_p`` drives a secondary stream
  (cooling-air ventilation / exhaust augmentation) ``m_s``;
* entrainment ratio ``mu = m_s/m_p`` follows a simple area-ratio and pressure
  ratio curve, capped by a design entrainment ratio;
* mixed flow and exit total pressure are obtained from momentum/energy mixing
  with a pressure-recovery coefficient;
* activating the eductor reduces back-pressure seen by the exhaust / increases
  ventilation flow, at the cost of additional pressure loss in the primary path
  (``delta_P_primary``) and added mass flow to the exhaust.

Set ``enabled=False`` (default) to leave the baseline tutorial MDAs untouched.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from typing import Any

import numpy as np
from gemseo.core.discipline import Discipline

from apu_mdao.disciplines._common import fill_scalar_jacobian, finite_difference_jacobian


@dataclass(frozen=True)
class EductorConfig:
    """Declared conceptual eductor parameters."""

    enabled: bool = False
    area_ratio: float = 0.25  # secondary/throat area ratio (conceptual)
    entrainment_design: float = 0.35  # max secondary/primary mass-flow ratio
    pressure_recovery: float = 0.78  # mixed total pressure / primary total pressure
    primary_loss_coeff: float = 0.03  # primary total-pressure loss fraction
    secondary_loss_coeff: float = 0.05
    backpressure_reduction: float = 0.04  # fraction reduction in P_t5 requirement
    cooling_air_gain_per_secondary: float = 1.0  # thermal dilution factor
    mass_kg: float = 4.5
    volume_m3: float = 0.012


class EductorModel:
    """0D jet-pump / eductor model."""

    def __init__(self, config: EductorConfig | None = None) -> None:
        self.cfg = config or EductorConfig()

    def evaluate(
        self,
        m_primary: float,
        P_primary: float,
        T_primary: float,
        P_secondary: float,
        T_secondary: float,
        enabled: bool | None = None,
    ) -> dict[str, float]:
        cfg = self.cfg
        on = cfg.enabled if enabled is None else bool(enabled)
        m_p = max(float(m_primary), 1e-9)
        P_p = max(float(P_primary), 1.0)
        P_s = max(float(P_secondary), 1.0)
        if not on:
            return {
                "m_primary": m_p,
                "m_secondary": 0.0,
                "m_mixed": m_p,
                "entrainment_ratio": 0.0,
                "P_mixed": P_p,
                "T_mixed": float(T_primary),
                "P_t5_required": P_p,
                "backpressure_delta": 0.0,
                "delta_P_primary": 0.0,
                "secondary_ventilation_gain": 0.0,
                "thermal_signature_reduction": 0.0,
                "enabled": 0.0,
            }

        # Pressure ratio available to entrain secondary flow (bounded)
        pr = max(P_p / P_s, 1.0)
        drive = np.clip((pr - 1.0) / (pr + 1.0), 0.0, 0.95)
        mu = cfg.entrainment_design * min(1.0, cfg.area_ratio * 4.0) * (
            0.4 + 0.6 * drive
        )
        # Exponential approach to design entrainment avoids a hard discontinuity
        mu = float(np.clip(mu, 0.0, cfg.entrainment_design))
        m_s = mu * m_p
        m_mix = m_p + m_s
        T_mix = (m_p * T_primary + m_s * T_secondary) / max(m_mix, 1e-9)
        P_mix = cfg.pressure_recovery * P_p
        # Momentum-based recovery cap: mixed pressure cannot exceed secondary
        # stagnation pressure plus recovery of primary dynamic head (simplified)
        P_mix = min(P_mix, P_s + 0.5 * (P_p - P_s))
        delta_P_primary = cfg.primary_loss_coeff * P_p
        P_t5_required = P_mix * (1.0 - cfg.backpressure_reduction)
        backpressure_delta = P_p - P_t5_required
        vent_gain = m_s * cfg.cooling_air_gain_per_secondary
        thermal_sig_red = 1.0 - T_mix / max(float(T_primary), 1.0)

        return {
            "m_primary": m_p,
            "m_secondary": m_s,
            "m_mixed": m_mix,
            "entrainment_ratio": mu,
            "P_mixed": P_mix,
            "T_mixed": T_mix,
            "P_t5_required": P_t5_required,
            "backpressure_delta": backpressure_delta,
            "delta_P_primary": delta_P_primary,
            "secondary_ventilation_gain": vent_gain,
            "thermal_signature_reduction": float(np.clip(thermal_sig_red, 0.0, 1.0)),
            "enabled": 1.0,
        }

    def effective_backpressure_ratio(self, enabled: bool | None = None) -> float:
        """Multiplier on exhaust back-pressure when the eductor is active."""
        cfg = self.cfg
        on = cfg.enabled if enabled is None else bool(enabled)
        if not on:
            return 1.0
        return 1.0 - cfg.backpressure_reduction


class EductorDiscipline(Discipline):
    """GEMSEO discipline wrapper for :class:`EductorModel`."""

    _INPUTS = ("m_primary", "P_primary", "T_primary", "P_secondary", "T_secondary")
    _OUTPUTS = (
        "m_secondary", "m_mixed", "entrainment_ratio", "P_mixed", "T_mixed",
        "P_t5_required", "backpressure_delta", "delta_P_primary",
        "secondary_ventilation_gain", "thermal_signature_reduction",
    )

    def __init__(
        self,
        config: EductorConfig | None = None,
        name: str = "Eductor",
    ) -> None:
        super().__init__(name=name)
        self.config = config or EductorConfig()
        self.model = EductorModel(self.config)
        self.io.input_grammar.update_from_names(self._INPUTS)
        self.io.output_grammar.update_from_names(self._OUTPUTS)
        self.io.input_grammar.defaults.update(
            {
                "m_primary": np.array([2.0]),
                "P_primary": np.array([104458.8]),
                "T_primary": np.array([760.0]),
                "P_secondary": np.array([101325.0]),
                "T_secondary": np.array([320.0]),
            }
        )

    def _evaluate_flat(self, x: Mapping[str, float]) -> dict[str, float]:
        r = self.model.evaluate(
            x["m_primary"], x["P_primary"], x["T_primary"],
            x["P_secondary"], x["T_secondary"], enabled=True,
        )
        return {k: r[k] for k in self._OUTPUTS}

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
        steps = {"m_primary": 1e-4, "P_primary": 1.0, "T_primary": 1e-3,
                 "P_secondary": 1.0, "T_secondary": 1e-3}
        derivs = finite_difference_jacobian(
            self._evaluate_flat, base, self._INPUTS, self._OUTPUTS, steps
        )
        fill_scalar_jacobian(
            self, derivs, self._INPUTS, self._OUTPUTS, input_names, output_names
        )
