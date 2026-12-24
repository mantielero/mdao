---
title: "Phase 2 — CoolProp on-design MDA"
summary: "The nine-discipline APU MDA chain, its reporting cases and verified Jacobians."
weight: 20
---

## Chain structure

`build_on_design_mda_coolprop(pi_exh=0.97)` creates a GEMSEO `MDAChain` with
`MDANewtonRaphson` (`tolerance=1e-9`, `max_mda_iter=30`) containing:

1. `APUInlet`
2. `LoadCompressor`
3. `CoreCompressor`
4. `GeneratorLoad`
5. `ExhaustDuct`
6. `Combustor`
7. `Turbine`
8. `ShaftBalance`
9. `APUPerformance`

Inputs are ambient `T_0`, `P_0`, `M_0`, core/bleed flows (`m_core`, `m_bleed`)
and electric load `P_elec`. The MDA solves the coupled combustor-turbine-shaft
loop with `T_t4` as the shaft-balance unknown so that turbine work matches
compressor, load-compressor, generator and accessory demands.

```python
from apu_mdao.workflows.on_design import (
    build_on_design_mda_coolprop,
    run_on_design_cases,
    verify_jacobians_coolprop,
)

mda = build_on_design_mda_coolprop()
for row in run_on_design_cases(mda):
    print(row["case"], row["T_t4_C"], row["EGT_C"], row["mf_kgh"])
assert all(verify_jacobians_coolprop().values())
```

## Verified baseline cases

| Case | Inputs | T_t4 [°C] | EGT [°C] | Fuel [kg/h] |
| :-- | :-- | --: | --: | --: |
| Tierra ISA — Solo eléctrico (No Bleed) | 288.15 K, 0 bleed, 90 kW | 598.1 | 325.3 | 64.9 |
| Tierra ISA — ECS nominal + 90 kW | 288.15 K, 1.0 kg/s bleed, 90 kW | 815.2 | 484.5 | 108.0 |
| Tierra ISA+35 °C — MES | 323.15 K, 1.3 kg/s bleed, 40 kW | 915.9 | 559.0 | 117.6 |

The CoolProp library results reproduce the tutorial prototype to the reported
decimal places (for example `598.071/325.278/64.879`,
`815.180/484.528/107.991`, `915.942/559.034/117.631`).

## Analytic Jacobian verification

`verify_jacobians_coolprop()` uses `check_jacobian` with centred differences
and three scale groups per discipline:

- `T_t3`, `T_t4`, `T_t2`: step `5e-2 K`, threshold `1e-5`;
- efficiencies, mass flows, pressure ratios: step `1e-4`, threshold `1e-5`;
- pressures and powers: step `1.0`, threshold `1e-5`.

The verification covers `Combustor`, `Turbine`, `ShaftBalance`,
`LoadCompressor` and `CoreCompressor`. The load compressor adds an `igv_deg`
group when IGV is enabled, and the core compressor supports staged operation
with the same block-Jacobian convention.

## Reporting and N2

`save_n2_diagram(mda, path)` writes the GEMSEO N2 dependency diagram. The
on-design N2 is shown on the diagrams page. Results remain SI inside the
workflow; reporting converts K→°C, kg/s→kg/h and W→kW.
