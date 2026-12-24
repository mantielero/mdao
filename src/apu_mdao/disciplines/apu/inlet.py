"""APU intake: static ambient state (0) -> stagnation (t0) -> duct outlet (t2)."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import numpy as np
from gemseo.core.discipline import Discipline

from apu_mdao.thermo.coolprop_gas import CoolPropMedium
from apu_mdao.disciplines.apu.ducts import pressure_loss_pi


class APUInlet(Discipline):
    """Adiabatic APU intake with total-pressure duct loss ``pi_d``."""

    def __init__(
        self,
        name: str = "APUInlet",
        fluid: str = "Air",
        mach_loss_coeff: float = 0.0,
    ) -> None:
        super().__init__(name=name)
        self.fluid = fluid
        self.mach_loss_coeff = float(mach_loss_coeff)
        self.medium = CoolPropMedium(fluid)

        self.io.input_grammar.update_from_names(["T_0", "P_0", "M_0", "pi_d"])
        self.io.output_grammar.update_from_names(
            ["V_0", "a_0", "T_t0", "P_t0", "T_t2", "P_t2", "h_t2", "s_t2"]
        )
        self.io.input_grammar.defaults.update(
            {
                "T_0": np.array([288.15]),
                "P_0": np.array([101325.0]),
                "M_0": np.array([0.0]),
                "pi_d": np.array([0.985]),
            }
        )

    def _run(self, input_data: Mapping[str, Any]) -> dict[str, np.ndarray]:
        T_0 = input_data["T_0"].item()
        P_0 = input_data["P_0"].item()
        M_0 = input_data["M_0"].item()
        pi_d = input_data["pi_d"].item()

        st0 = self.medium.state_TP(T_0, P_0)
        V_0 = M_0 * st0.a
        h_t0 = st0.h + 0.5 * V_0**2
        s_t0 = st0.s
        P_t0 = self.medium.P_from_HS(h_t0, s_t0)
        T_t0 = self.medium.T_from_HP(h_t0, P_t0)

        # Duct total-pressure loss; optional Mach term is zero by default
        pi_eff = pressure_loss_pi(
            pi_duct=pi_d,
            loss_coeff_mach=self.mach_loss_coeff,
            mach=M_0,
        )
        h_t2 = h_t0
        P_t2 = pi_eff * P_t0
        T_t2 = self.medium.T_from_HP(h_t2, P_t2)
        s_t2 = self.medium.s_from_HP(h_t2, P_t2)

        return {
            "V_0": np.array([V_0]),
            "a_0": np.array([st0.a]),
            "T_t0": np.array([T_t0]),
            "P_t0": np.array([P_t0]),
            "T_t2": np.array([T_t2]),
            "P_t2": np.array([P_t2]),
            "h_t2": np.array([h_t2]),
            "s_t2": np.array([s_t2]),
        }
