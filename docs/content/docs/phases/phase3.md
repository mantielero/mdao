---
title: "Phase 3 — Cantera equilibrium"
summary: "Jet-A equilibrium/frozen mixture model replacing the CoolProp combustor, turbine and shaft."
weight: 30
---

## Cantera model

`JetAMixture` uses GRI-Mech 3.0 (`gri30.yaml`) with dry-air composition
O₂/N₂/AR/CO₂ summing to one and Jet-A represented as C₁₂H₂₃. It is
thread-safe: each thread gets its own `cantera.Solution` via
`threading.local()`. `equilibrium=True` re-equilibrates at constant `T, P` or
`H, P`/`S, P`; `equilibrium=False` freezes composition after the C/H/O balance.

The Fase 3 on-design chain uses:

- `CanteraCombustor(mix)`: given `T_t3`, `P_t3`, `m_core`, `T_t4`, `pi_b`,
  `eta_b`, `LHV`, solves fuel-air ratio `f` from the enthalpy residual
  `R(f, x) = 0` and returns `P_t4`, `h_t4`, `f`, `m_f`, `m_4`;
- `CanteraTurbine(mix)`: expands from `T_t4, P_t4` to `P_t5` at `eta_t` and
  returns `T_t5`, `h_t5`, `s_t5`, `delta_s_t`, `W_t`, `pi_t`;
- `CanteraShaftBalance(mix)`: solves `T_t4` from required turbine work and
  returns `W_t_req`, `h_t4_req`, `T_t4`, `shaft_residual`.

## Verified regression

The isolated Cantera design point for ECS nominal at ISA sea level matches the
prototype:

| Quantity | Value |
| :-- | --: |
| `T_t4` | 1083.574 K |
| `T_t5` | 760.887 K |
| `m_f` | 0.0305845 kg/s |

```python
from apu_mdao.workflows.on_design import build_on_design_mda_cantera
from apu_mdao.thermo.cantera_mixture import JetAMixture

mda, mix = build_on_design_mda_cantera(mix=JetAMixture())
res = mda.execute({
    "T_0": __import__("numpy").array([288.15]),
    "P_0": __import__("numpy").array([101325.0]),
    "M_0": __import__("numpy").array([0.0]),
    "m_core": __import__("numpy").array([2.0]),
    "m_bleed": __import__("numpy").array([1.3]),
    "P_elec": __import__("numpy").array([40.0e3]),
})
```

## Equilibrium Jacobian decisions

The tutorial approximates combustion/turbine derivatives with frozen `cp`
values and omits some pressure terms, while Cantera returns equilibrium
properties after composition shifts. Direct `check_jacobian` therefore showed
discrepancies (for example `h_t4/pi_b` and `h_t5/T_t4`) at the old tolerance.
The migrated library addresses this by:

- computing total equilibrium derivatives (`cp_eq = ∂h/∂T|P` and
  `dh/dP|T`) with centred differences in `JetAMixture` (`equilibrium_cp`,
  `equilibrium_dh_dp`);
- including pressure terms in the implicit combustion residual and turbine
  Gibbs relation;
- verifying `CanteraCombustor`, `CanteraTurbine` and `CanteraShaftBalance`
  with scale-separated groups: temperatures `5e-2 K`, mass/efficiencies
  `1e-4`, pressure ratio `pi_b` `1e-3`, `f` `1e-5`, pressures `1 Pa`,
  `LHV` `100 J/kg`, threshold `1e-5`.

All three Cantera discipline checks pass in the migrated library.

## Enthalpy reference scale

Cantera/NASA-7 and CoolProp use different enthalpy zero points. The library
centralizes conversions in `thermo/enthalpy_scale.py`
(`coolprop_reference_enthalpy`, `enthalpy_shift`,
`nasa_to_coolprop_enthalpy`, `coolprop_to_nasa_enthalpy`). Keeping each backend
in its own reference and converting explicitly avoids spurious heat release
when mixing property sources.
