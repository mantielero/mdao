"""Thread-safe Cantera equilibrium/frozen mixture model.

Ported from ``tutorial/fase3_cantera_apu.py`` (``JetAMixture``). A separate
``cantera.Solution`` is stored in ``threading.local()`` so GEMSEO / SLSQP can
call the same mixture instance from different threads without sharing mutable
Cantera state.

Conceptual assumptions kept explicit:

* Air is dry with composition O2/N2/AR/CO2 summing exactly to 1.
* Jet-A is represented as C12H23 with GRI-Mech 3.0 (``gri30.yaml``).
* ``equilibrium=True`` re-equilibrates at constant ``T,P`` (shifting) while
  ``equilibrium=False`` keeps the composition computed from the C/H/O balance
  (frozen chemistry).
"""

from __future__ import annotations

import threading

import cantera as ct

AIR_COMPOSITION: dict[str, float] = {
    "O2": 0.20946,
    "N2": 0.78084,
    "AR": 0.00934,
    "CO2": 0.00036,
}


class JetAMixture:
    """Cantera model for dry air + Jet-A (C12H23) combustion products."""

    def __init__(
        self,
        mechanism: str = "gri30.yaml",
        n_c: float = 12.0,
        n_h: float = 23.0,
        t_ref: float = 298.15,
        p_ref: float = 101325.0,
    ) -> None:
        self.mechanism = mechanism
        self._local = threading.local()
        self.n_c = n_c
        self.n_h = n_h
        self.nu_o2 = n_c + n_h / 4.0
        self.nu_co2 = n_c
        self.nu_h2o = n_h / 2.0
        self.t_ref = t_ref
        self.p_ref = p_ref

        gas = self.gas
        self.M_fuel = n_c * gas.atomic_weight("C") + n_h * gas.atomic_weight("H")

        # Moles per kg of dry air and stoichiometric fuel-air ratio
        gas.TPX = t_ref, p_ref, AIR_COMPOSITION
        self.M_air = gas.mean_molecular_weight  # kg/kmol
        n_air = 1.0 / self.M_air
        self.air_moles = {sp: x * n_air for sp, x in AIR_COMPOSITION.items()}
        self.air_moles["H2O"] = 0.0
        self.f_st = (self.air_moles["O2"] / self.nu_o2) * self.M_fuel

        # Stoichiometric product enthalpy at T_ref (for Hess's law)
        h_molar: dict[str, float] = {}
        for sp in ("O2", "CO2", "H2O"):
            gas.TPX = t_ref, p_ref, {sp: 1.0}
            h_molar[sp] = gas.enthalpy_mole
        self._h_prod_ref_per_kg_fuel = (
            self.nu_co2 * h_molar["CO2"]
            + self.nu_h2o * h_molar["H2O"]
            - self.nu_o2 * h_molar["O2"]
        ) / self.M_fuel

    @property
    def h_prod_ref_per_kg_fuel(self) -> float:
        """Stoichiometric product enthalpy at the reference state [J/kg_fuel]."""
        return self._h_prod_ref_per_kg_fuel

    def effective_fuel_enthalpy(self, eta_b: float, lhv: float) -> float:
        """Effective fuel enthalpy in the NASA-7 scale [J/kg fuel]."""
        return eta_b * lhv + self._h_prod_ref_per_kg_fuel

    def mixture_moles(self, f: float) -> dict[str, float]:
        """Equivalent moles (kmol/kg air) conserving C, H, O, N and Ar."""
        if f < 0.0 or f >= 0.999 * self.f_st:
            raise ValueError(
                f"f={f:.5f} fuera del rango pobre valido [0, {self.f_st:.5f})."
            )
        n_fuel = f / self.M_fuel
        return {
            "O2": self.air_moles["O2"] - self.nu_o2 * n_fuel,
            "N2": self.air_moles["N2"],
            "AR": self.air_moles["AR"],
            "CO2": self.air_moles["CO2"] + self.nu_co2 * n_fuel,
            "H2O": self.air_moles["H2O"] + self.nu_h2o * n_fuel,
        }

    @property
    def gas(self) -> ct.Solution:
        """Thread-local Cantera ``Solution`` instance."""
        if not hasattr(self._local, "gas"):
            self._local.gas = ct.Solution(self.mechanism)
        return self._local.gas

    def set_state(
        self, T: float, P: float, f: float, equilibrium: bool = True
    ) -> ct.Solution:
        self.gas.TPX = T, P, self.mixture_moles(f)
        if equilibrium:
            self.gas.equilibrate("TP")
        return self.gas

    def eval_enthalpy(
        self, T: float, P: float, f: float, equilibrium: bool = True
    ) -> float:
        return float(self.set_state(T, P, f, equilibrium).enthalpy_mass)

    def temperature_from_hp(
        self, h: float, P: float, f: float, equilibrium: bool = True
    ) -> float:
        # Start near the centre of the NASA-7 range before inverting HP
        self.gas.TPX = 1000.0, P, self.mixture_moles(f)
        self.gas.HP = h, P
        if equilibrium:
            self.gas.equilibrate("HP")
        return float(self.gas.T)

    def equilibrium_cp(
        self, T: float, P: float, f: float, dT: float = 0.05
    ) -> float:
        """Total equilibrium ``dh/dT|P`` [J/(kg*K)] by centred difference.

        Cantera's ``cp_mass`` after ``equilibrate`` is the frozen cp at the
        equilibrium composition; reacting-flow Jacobians need the total
        derivative including composition shift.
        """
        h_p = self.eval_enthalpy(T + dT, P, f, True)
        h_m = self.eval_enthalpy(T - dT, P, f, True)
        return (h_p - h_m) / (2.0 * dT)

    def equilibrium_dh_dp(
        self, T: float, P: float, f: float, rel_step: float = 1e-3
    ) -> float:
        """Total equilibrium ``dh/dP|T`` [J/(kg*Pa)] by centred difference.

        A relative pressure step of ~1e-3 keeps Cantera's equilibrium solver
        well above its round-off floor while remaining in the linear regime.
        """
        dP = max(1.0, rel_step * P)
        h_p = self.eval_enthalpy(T, P + dP, f, True)
        h_m = self.eval_enthalpy(T, P - dP, f, True)
        return (h_p - h_m) / (2.0 * dP)

    def equilibrium_state(self, T: float, P: float, f: float) -> dict[str, float]:
        """Diagnostic properties at a ``T,P,f`` state (useful for reports)."""
        gas = self.set_state(T, P, f, equilibrium=True)
        return {
            "T": float(gas.T),
            "P": float(gas.P),
            "cp": float(gas.cp_mass),
            "cv": float(gas.cv_mass),
            "gamma": float(gas.cp_mass / gas.cv_mass),
            "x_co2": float(gas.X[gas.species_index("CO2")]),
            "x_h2o": float(gas.X[gas.species_index("H2O")]),
            "x_o2": float(gas.X[gas.species_index("O2")]),
            "x_no_ppm": float(gas.X[gas.species_index("NO")]) * 1e6,
        }
