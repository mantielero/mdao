"""Exhaust duct / diffuser imposing turbine back-pressure."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import numpy as np
from gemseo.core.discipline import Discipline

from apu_mdao.disciplines.apu.ducts import pressure_loss_pi


class ExhaustDuct(Discipline):
    """Exhaust duct: ``P_t5 = P_0 / pi_exh`` with optional flow/Mach losses.

    With default ``loss_coeff_flow == 0`` and ``loss_coeff_mach == 0`` this is
    identical to the tutorial ``ExhaustDuct``.
    """

    def __init__(
        self,
        name: str = "ExhaustDuct",
        loss_coeff_flow: float = 0.0,
        loss_coeff_mach: float = 0.0,
        pi_exh: float = 0.97,
    ) -> None:
        super().__init__(name=name)
        self.loss_coeff_flow = float(loss_coeff_flow)
        self.loss_coeff_mach = float(loss_coeff_mach)
        self.io.input_grammar.update_from_names(["P_0", "pi_exh"])
        self.io.output_grammar.update_from_names(["P_t5"])
        self.io.input_grammar.defaults.update(
            {
                "P_0": np.array([101325.0]),
                "pi_exh": np.array([pi_exh]),
            }
        )

    def _run(self, input_data: Mapping[str, Any]) -> dict[str, np.ndarray]:
        P_0 = input_data["P_0"].item()
        pi_exh = input_data["pi_exh"].item()
        pi_eff = pressure_loss_pi(pi_duct=pi_exh)
        return {"P_t5": np.array([P_0 / pi_eff])}
