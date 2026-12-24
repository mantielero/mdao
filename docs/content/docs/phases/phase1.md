---
title: "Phase 1 — Thermodynamics and intake"
summary: "Real-gas properties, stagnation states and the inlet/load-compressor foundation."
weight: 10
---

## Physics retained from the prototype

Phase 1 established the properties and state transitions reused everywhere:

- static ambient state from ISA (`T_0`, `P_0`) and flight Mach `M_0`;
- isentropic stagnation `T_t0`, `P_t0` via `CoolPropMedium.total_from_static`;
- intake duct total-pressure loss (`pi_d`, default 0.985);
- real-gas compression from `T_t2, P_t2` with pressure ratio `pi` and
  isentropic efficiency `eta`.

The `CoolPropMedium` wrapper exposes `h`, `s`, `cp`, `rho`, sound speed `a`,
specific volume `v` and expansion coefficient `alpha`, plus inverse relations
`T_from_HP`, `P_from_HS` and `s_from_HP`. These are the quantities required by
the analytic Jacobians.

## Library entry points

```python
from apu_mdao.disciplines.apu import APUInlet, LoadCompressor
from apu_mdao.thermo.atmosphere import isa_atmosphere

T0, P0 = isa_atmosphere(0.0, dT_isa=0.0)
inlet = APUInlet()
r_in = inlet.execute({
    "T_0": __import__("numpy").array([T0]),
    "P_0": __import__("numpy").array([P0]),
    "M_0": __import__("numpy").array([0.0]),
})
lc = LoadCompressor()
r_lc = lc.execute({
    "T_t2": r_in["T_t2"],
    "P_t2": r_in["P_t2"],
    "m_bleed": __import__("numpy").array([1.0]),
})
```

The prototype's `APUInlet` and `LoadCompressor` equations are preserved,
including the total-pressure loss treatment. Optional `mach_loss_coeff` on
`APUInlet` is zero by default so no baseline result changes.

## Explicit units and reference states

All internal variables are SI. `h`, `s` use CoolProp's absolute reference.
The separate Cantera/NASA-7 reference is reconciled by
`thermo/enthalpy_scale.py`; see the legacy/ADR page for why this matters.

## Checks

The library test suite checks ISA values, CoolProp real-gas state sanity,
isentropic compression/expansion and the load-compressor analytical Jacobian
with scale-separated steps (`5e-2 K` for temperature, `1e-4` for dimensionless
ratios, `1 Pa` for pressure).
