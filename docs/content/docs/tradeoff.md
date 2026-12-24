---
title: "APU vs. rotary-engine trade-off"
summary: "Weighted mission comparison, sensitivity sweeps, cooling loads and eductor variants under shared boundary conditions."
weight: 70
---

## Study definition

Both architectures are evaluated at identical ambient/flight conditions and
demands from `TradeoffConfig.mission`:

| Point | Altitude | ΔT ISA | Mach | Bleed [kg/s] | Electric [kW] | Weight |
| :-- | --: | --: | --: | --: | --: | --: |
| `dp` | 0 m | 0 K | 0 | 1.0 | 90 | 0.35 |
| `no_bleed` | 0 m | 0 K | 0 | 0.0 | 90 | 0.35 |
| `mes` | 0 m | +35 K | 0 | 1.3 | 40 | 0.10 |
| `alt6` | 6000 m | 0 K | 0.5 | 0.5 | 60 | 0.20 |

The **APU** is the on-design CoolProp APU MDA with compressor/load-compressor,
combustor, turbine, shaft and performance models. Its useful power is
$W_{\text{useful}} = W_{\text{lc}} + P_{\text{elec}}$, where electric demand
includes cooling auxiliary power during the iterative cooling loop. The
**rotary engine** is the declared conceptual 0D/mean-value Wankel-type model.
It supplies both electric and load-compressor power through a geared shaft,
with brake efficiency depending on load and speed, an air-limitation check,
and declared cooling/exhaust heat fractions.

All mission records, sweeps, feasibility grids and the weighted summary are
exported by `run_tradeoff_study(plot_dir=..., data_dir=...)`.

## Weighted mission results

The tables below are generated from the current configuration and are also
available in `/data/tradeoff/tradeoff_summary.json`.

| Metric | APU | Rotary | Delta (APU vs rotary) |
| :-- | --: | --: | --: |
| Weighted fuel [kg/h] | 85.23 | 37.25 | +128.8 % |
| Weighted equivalent SFC [kg/(h·kWₑ)] | 0.548 | 0.224 | +144.6 % |
| Weighted EGT [°C] | 393.96 | 798.46 | −404.5 °C |
| Weighted useful power [kW] | 170.33 | 170.33 | shared boundary |
| Cooling auxiliary power [kW] | 3.06 | 2.45 | — |
| Estimated mass [kg] | 1176.3 | 783.2 | — |
| Estimated volume [m³] | 1.647 | 1.082 | — |

The APU carries a higher fuel flow and cooling-system mass/volume estimate
under these correlations while delivering the same useful boundary power;
the rotary architecture has a higher exhaust temperature. These numbers
depend on the declared conceptual coefficients and are intended to show the
modelling workflow and trade-off sensitivities, not a certified engine
selection.

![Mission fuel and EGT by architecture](/images/tradeoff/tradeoff_mission.png)

## Temperature and power sweeps

![Temperature sweep](/images/tradeoff/tradeoff_temperature_sweep.png)

![Power sweep](/images/tradeoff/tradeoff_power_sweep.png)

- The **temperature sweep** varies ISA offset from −10 °C to +45 °C at sea
  level, 1 kg/s bleed and 90 kW electric demand.
- The **power sweep** varies electric demand from 40 to 140 kW at ISA sea
  level with 1 kg/s bleed, comparing both fuel flow and rejected cooling heat.

## Feasibility frontier and cooling load

![Feasibility frontier](/images/tradeoff/tradeoff_feasibility.png)

The feasibility map sweeps ISA offsets 0–45 °C and electric demand
40–140 kW at sea level. A point is feasible only when both the engine
constraints (including EGT limits: 650 °C for APU, 900 °C for the conceptual
rotary model) and the coolant-temperature margin are satisfied. Red crosses
mark infeasible points.

![Cooling heat rejection by mission point](/images/tradeoff/tradeoff_cooling.png)

The cooling loop uses the declared heat shares in `TradeoffConfig`; its
auxiliary power is fed back into electric demand and therefore affects fuel
burn. The cooling model is shared by both architectures, making the heat
loads directly comparable.

## Optional eductor variants

![Eductor on/off comparison](/images/tradeoff/tradeoff_eductor.png)

At the design mission point the study evaluates `eductor_enabled=False` and
`eductor_enabled=True` explicitly. Disabled, secondary flow and ventilation
gain are zero and the baseline MDA is untouched. Enabled, the 0D eductor
produces positive secondary flow/ventilation, reduces the required exhaust
back-pressure by the declared fraction, and adds its conceptual mass/volume
to the sizing correlation.

## Running and configuring the study

```python
from apu_mdao.io import default_tradeoff_config, save_config
from apu_mdao.workflows.tradeoff import run_tradeoff_study

config = default_tradeoff_config()
config.apu.enable_cooling = True
config.apu.enable_eductor = True
result = run_tradeoff_study(
    config=config,
    plot_dir="out/plots",
    data_dir="out/data",
    include_sweeps=True,
    include_eductor_variants=True,
)
print(result["summary"]["delta_pct"])
```

Generated files under `/data/tradeoff/` include mission records
(`tradeoff_mission.json/.csv`), sweeps, feasibility grid, eductor variants and
the summary. The plots on this page are the exact outputs of
`scripts/generate_artifacts.py`.
