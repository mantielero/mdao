"""Global APU performance metrics."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import numpy as np
from gemseo.core.discipline import Discipline


class APUPerformance(Discipline):
    """Useful power (pneumatic bleed + electric) and equivalent SFC.

    Outputs are SI: ``W_useful`` [W], ``SFC_useful`` [kg/J] and
    ``eta_th_useful`` [-]. Reporting helpers convert SFC to kg/kWh.
    """

    def __init__(self, name: str = "APUPerformance") -> None:
        super().__init__(name=name)
        self.io.input_grammar.update_from_names(["W_lc", "P_elec", "m_f", "LHV"])
        self.io.output_grammar.update_from_names(
            ["W_useful", "SFC_useful", "eta_th_useful"]
        )
        self.io.input_grammar.defaults.update(
            {
                "W_lc": np.array([155.0e3]),
                "P_elec": np.array([90.0e3]),
                "m_f": np.array([0.030]),
                "LHV": np.array([43.1e6]),
            }
        )

    def _run(self, input_data: Mapping[str, Any]) -> dict[str, np.ndarray]:
        W_lc = input_data["W_lc"].item()
        P_elec = input_data["P_elec"].item()
        m_f = input_data["m_f"].item()
        LHV = input_data["LHV"].item()

        W_useful = W_lc + P_elec
        SFC_useful = m_f / W_useful
        eta_th_useful = W_useful / (m_f * LHV)
        return {
            "W_useful": np.array([W_useful]),
            "SFC_useful": np.array([SFC_useful]),
            "eta_th_useful": np.array([eta_th_useful]),
        }

    @staticmethod
    def sfc_to_kwh(sfc_kg_per_j: float) -> float:
        """Convert SFC from kg/J to kg/kWh (multiply by 3.6e6)."""
        return sfc_kg_per_j * 3.6e6
