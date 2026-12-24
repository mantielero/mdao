---
title: "Phase 4 — Off-design maps and envelope"
summary: "Synthetic compressor/turbine maps anchored at the on-design point, flow matching and five envelope cases."
weight: 40
---

## Design anchoring

`compute_design_anchor()` solves the Fase 3 Cantera on-design point at
`m_core = 2.0 kg/s`, `m_bleed = 1.0 kg/s`, `P_elec = 90 kW`, `pi_c = 6.0` and
extracts the boundary states for the maps. `build_off_design_mda()` then
instantiates:

- `CentrifugalCompressorMap` anchored on the design `T_t2, P_t2, m_core_d,
  pi_c_d, eta_c_d`; it returns `m_core`, thermodynamic discharge state,
  efficiency, `beta_c`, corrected speed `n_c`, corrected flow and surge margin;
- `CanteraCombustor` and `CanteraTurbineMap` (a Stodola ellipse with an
  efficiency map in corrected speed) anchored on the design `m_4, P_t4, T_t4,
  P_t5, eta_t`;
- `FlowBalance`, which updates core pressure ratio from flow matching.

The combined MDA includes inlet, load compressor, generator load, exhaust
duct, compressor map, combustor, turbine map, flow balance, shaft balance and
performance. The design point is a fixed operating point: off-design cases
start at `N_rel = 1`, use ISA atmosphere at altitude/hot-day and update bleed
and electric demand.

```python
from apu_mdao.workflows.off_design import (
    run_off_design_cases,
    verify_jacobians_off_design,
)

out = run_off_design_cases(include_mes_fase3_comparison=True)
for row in out["results"]:
    print(row["corto"], row["T_t4_C"], row["EGT_C"], row["mf_kgh"])
```

## Verified off-design envelope

| Case | T_t4 [°C] | EGT [°C] | Fuel [kg/h] | m_core [kg/s] | pi_c | SM [%] |
| :-- | --: | --: | --: | --: | --: | --: |
| DP: Tierra ISA ECS + 90 kW | 810.42 | 487.74 | 110.10 | 2.000 | 6.000 | 24.58 |
| Tierra ISA No Bleed + 90 kW | 607.62 | 349.09 | 71.00 | 2.041 | 5.507 | 38.51 |
| Tierra ISA+35 °C MES (1.3 + 40 kW) | 1003.45 | 649.57 | 120.87 | 1.693 | 5.554 | 10.50 |
| Vuelo 6 km ISA M=0.5 (0.5 + 60 kW) | 660.60 | 346.09 | 53.37 | 1.258 | 6.280 | 40.17 |
| Vuelo 9 km ISA M=0.7 (0.35 + 60 kW) | 621.80 | 296.67 | 39.40 | 1.002 | 6.402 | 45.93 |

The Fase 3 → Fase 4 MES comparison captures the design-to-off-design coupling:
the fixed-flow Fase 3 point (`m_core = 2.0`, `pi_c = 6.0`) yields
`T_t4 = 909.85 °C`, `EGT = 562.89 °C`, `mf = 120.40 kg/h`; the map-coupled
Fase 4 point finds `m_core = 1.693`, `pi_c = 5.554`, `T_t4 = 1003.45 °C`,
`EGT = 649.57 °C`, `mf = 120.87 kg/h`.

## Jacobian verification nuance

`verify_jacobians_off_design()` checks:

- `CentrifugalCompressorMap`: at a nearby non-stationary operating point
  (`N_rel = 1.05`, `pi_c = 5.8`), because at the design point the efficiency
  map has a quadratic maximum and the centred finite difference of
  `T/h/s` with respect to `N_rel` is dominated by curvature and CoolProp
  round-off; groups use `T_t2` step `5e-2 K`, `N_rel/pi_c` `1e-4`, `P_t2`
  `1 Pa`;
- `CanteraTurbineMap`: `T_t4` `5e-2 K`, `m_4/N_rel` `1e-4`, `f` `1e-5`,
  `P_t4/P_t5` `1 Pa`;
- `FlowBalance`: mass/pressure-ratio `1e-4`, pressures `1 Pa`.

All three checks pass at threshold `1e-5`.

## Compressor map and envelope figures

The compressor map, operating points and bar summary of the envelope are on
the [diagrams page](/docs/diagrams/). Raw case records are exported to
JSON/CSV by `scripts/generate_artifacts.py` (`docs/static/data/`).
