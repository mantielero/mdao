"""Inlet guide vane (IGV) concept model for load/core compressors.

No manufacturer IGV schedule is supplied in the tutorial material, so this
module declares a simple, explicit linear perturbation around the design IGV
angle (0 deg). Positive ``igv_deg`` opens the vanes: corrected flow and pressure
ratio increase while efficiency and surge margin decrease slightly. The factors
are exactly ``1.0`` at ``igv_deg == 0`` so enabling the option at the design
angle reproduces the base (no-IGV) tutorials bit-for-bit.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class IGVMap:
    """Conceptual linear IGV map around a design angle of 0 deg."""

    mass_gain_per_deg: float = 0.008
    pi_gain_per_deg: float = 0.004
    eta_loss_per_deg: float = 0.0004
    surge_margin_base_pct: float = 15.0
    surge_margin_loss_per_deg: float = 0.30
    angle_min_deg: float = -20.0
    angle_max_deg: float = 30.0

    def clamp(self, igv_deg: float) -> float:
        return min(max(float(igv_deg), self.angle_min_deg), self.angle_max_deg)

    def evaluate(self, igv_deg: float) -> dict[str, float]:
        theta = self.clamp(igv_deg)
        return {
            "igv_deg": theta,
            "mass_factor": max(1.0 + self.mass_gain_per_deg * theta, 0.2),
            "pi_factor": max(1.0 + self.pi_gain_per_deg * theta, 0.2),
            "eta_factor": max(1.0 - self.eta_loss_per_deg * abs(theta), 0.5),
            "surge_margin_pct": self.surge_margin_base_pct
            - self.surge_margin_loss_per_deg * theta,
        }

    def derivatives(self, igv_deg: float) -> dict[str, float]:
        """Analytic derivative of the factors with respect to IGV angle.

        Outside the clamp range the returned derivative is zero, matching the
        saturating map used in ``evaluate``.
        """
        if igv_deg < self.angle_min_deg or igv_deg > self.angle_max_deg:
            return {"mass_factor": 0.0, "pi_factor": 0.0, "eta_factor": 0.0, "surge_margin_pct": 0.0}
        sign = 1.0 if igv_deg > 0.0 else (-1.0 if igv_deg < 0.0 else 0.0)
        return {
            "mass_factor": self.mass_gain_per_deg,
            "pi_factor": self.pi_gain_per_deg,
            "eta_factor": -self.eta_loss_per_deg * sign,
            "surge_margin_pct": -self.surge_margin_loss_per_deg,
        }
