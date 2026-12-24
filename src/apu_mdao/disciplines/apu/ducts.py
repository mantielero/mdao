"""Parametric duct-loss models shared by inlet, bleed lines and exhaust."""

from __future__ import annotations


def pressure_loss_pi(
    pi_duct: float = 1.0,
    loss_coeff_mach: float = 0.0,
    mach: float = 0.0,
    loss_coeff_flow: float = 0.0,
    mass_flow_rel: float = 1.0,
    loss_coeff_heat: float = 0.0,
    heat_load_rel: float = 0.0,
) -> float:
    """Return total-pressure ratio ``P_out/P_in`` for a duct element.

    ``pi_duct`` is the baseline total-pressure ratio (``1.0`` = ideal duct),
    e.g. ``0.985`` for a 1.5 % intake loss. Optional corrections are explicit
    and multiplicative:

    * ``1 - loss_coeff_mach * M**2`` for ram-dependent intake/exhaust losses,
    * ``1 - loss_coeff_flow * (max(m_rel,0)**2)`` for bleed/heat-exchanger
      pressure drop growing with flow,
    * ``1 - loss_coeff_heat * heat_load_rel`` for intercooler/radiator losses.

    Default coefficients are zero, reproducing the constant ``pi_d`` of the
    original tutorials exactly.
    """
    pi = float(pi_duct)
    pi *= max(1.0 - float(loss_coeff_mach) * max(float(mach), 0.0) ** 2, 0.05)
    pi *= max(
        1.0 - float(loss_coeff_flow) * max(float(mass_flow_rel), 0.0) ** 2, 0.05
    )
    pi *= max(1.0 - float(loss_coeff_heat) * max(float(heat_load_rel), 0.0), 0.05)
    return max(pi, 0.05)


def bleed_line_pressure_ratio(mass_flow_rel: float, base_pi: float = 0.97, k_flow: float = 0.02) -> float:
    """Pressure ratio along a bleed/cooling duct as a function of flow."""
    return pressure_loss_pi(
        pi_duct=base_pi, loss_coeff_flow=k_flow, mass_flow_rel=mass_flow_rel
    )
