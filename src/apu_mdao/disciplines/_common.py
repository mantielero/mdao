"""Shared helpers for GEMSEO disciplines in this package."""

from __future__ import annotations

from collections.abc import Callable, Iterable, Mapping
from typing import Any

import numpy as np


def fill_scalar_jacobian(
    discipline: Any,
    derivs: Mapping[str, Mapping[str, float]],
    all_inputs: tuple[str, ...],
    all_outputs: tuple[str, ...],
    input_names: Iterable[str] | None,
    output_names: Iterable[str] | None,
) -> None:
    """Fill a GEMSEO scalar Jacobian as 2D ``(dim_out, dim_in)`` blocks.

    The tutorial prototypes constructed 1x1 arrays by name. This helper keeps
    that behaviour while guaranteeing the 2D convention required by GEMSEO 6.x.
    """
    input_names = tuple(input_names or ())
    output_names = tuple(output_names or ())
    req_outputs = set(output_names) if output_names else set(all_outputs)
    req_inputs = set(input_names) if input_names else set(all_inputs)

    discipline._init_jacobian(input_names, output_names)
    for out_name in req_outputs:
        for in_name in req_inputs:
            discipline.jac[out_name][in_name] = np.array(
                [[float(derivs[out_name][in_name])]], dtype=float
            )


def get_scalar(data: Mapping[str, Any], name: str) -> float:
    """Extract a Python float from a GEMSEO 1D array or scalar."""
    value = data[name]
    if hasattr(value, "item"):
        return float(value.item())
    return float(np.asarray(value).ravel()[0])


def default_steps(all_inputs: Iterable[str]) -> dict[str, float]:
    """Perturbation steps grouped by physical magnitude (~SI scales)."""
    steps: dict[str, float] = {}
    for name in all_inputs:
        if name in {"P_t2", "P_t3", "P_t4", "P_t5", "P_0", "P_elec", "Q_heat"}:
            steps[name] = 1.0
        elif name in {"W_c", "W_lc", "W_gen", "W_acc", "W_t", "h_t5"}:
            steps[name] = 1.0
        elif name in {"LHV", "h_t2", "h_t3", "h_t4", "h_t5"}:
            steps[name] = 100.0
        elif name in {"T_0", "T_t2", "T_t3", "T_t4"}:
            steps[name] = 1e-3
        elif name in {"pi_c", "pi_lc", "pi_b", "eta_c", "eta_lc", "eta_b", "eta_t", "eta_m"}:
            steps[name] = 1e-4
        else:
            steps[name] = 1e-4
    return steps


def finite_difference_jacobian(
    eval_fn: Callable[[Mapping[str, float]], Mapping[str, float]],
    base_data: Mapping[str, float],
    all_inputs: tuple[str, ...],
    all_outputs: tuple[str, ...],
    steps: Mapping[str, float] | None = None,
) -> dict[str, dict[str, float]]:
    """Central-difference Jacobian for small scalar disciplines.

    ``eval_fn`` receives a flat ``{name: float}`` mapping and returns the same
    for outputs. Perturbation steps are explicit and scale-aware, matching the
    convention used by ``check_jacobian`` (e.g. 1 Pa for pressure, 1e-4 for
    efficiencies).
    """
    base = {k: float(base_data[k]) for k in all_inputs}
    step_map = dict(steps or {})
    defaults = default_steps(all_inputs)
    for k in all_inputs:
        step_map.setdefault(k, defaults[k])

    derivs = {out: {inp: 0.0 for inp in all_inputs} for out in all_outputs}
    for in_name in all_inputs:
        h = step_map[in_name]
        xp = dict(base)
        xm = dict(base)
        xp[in_name] = base[in_name] + h
        xm[in_name] = base[in_name] - h
        rp = eval_fn(xp)
        rm = eval_fn(xm)
        for out_name in all_outputs:
            derivs[out_name][in_name] = (rp[out_name] - rm[out_name]) / (2.0 * h)
    return derivs
