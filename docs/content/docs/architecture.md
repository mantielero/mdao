---
title: "Architecture"
summary: "How the tutorial scripts became a modular GEMSEO, CoolProp and Cantera package."
weight: 10
---

## Package layout

`apu_mdao` is a `src`-layout package under `src/apu_mdao/`. The original
tutorial files mixed thermodynamics, disciplines, MDA construction, plotting
and verification in single scripts. The library separates these concerns:

| Module | Responsibility |
| :-- | :-- |
| `thermo/` | ISA atmosphere, CoolProp real-gas wrapper, Cantera mixture and enthalpy reference conversion. |
| `disciplines/apu/` | APU inlet, load and core compressors, combustor, turbine, shaft, exhaust and performance disciplines; CoolProp and Cantera variants; optional IGV, staged compression and duct-loss functions. |
| `disciplines/rotary/` | Explicit conceptual 0D/mean-value rotary engine model and GEMSEO discipline. |
| `disciplines/subsystems/` | Shared cooling/thermal-management model and optional eductor model. |
| `io/` | Study dataclasses (`MissionPoint`, `APUConfig`, `TradeoffConfig`), YAML/JSON configuration and JSON/CSV datasets. |
| `workflows/` | On-design, off-design, multipoint MDO and trade-off workflows, including Jacobian verification helpers. |
| `scripts/generate_artifacts.py` | Reproducible documentation figures and data. |
| `tests/` | Regression, Jacobian, optional-feature, I/O and trade-off tests. |

The top-level workflow API is re-exported from `apu_mdao.workflows`; all
disciplines are re-exported from `apu_mdao.disciplines`.

## Coupling topology and backends

![APU and optional subsystems architecture](/images/architecture.png)

The main gas path follows the tutorial:

`APUInlet → LoadCompressor (bleed branch) → CoreCompressor → Combustor → Turbine → ExhaustDuct`

A `GeneratorLoad` provides electrical power demand, `ShaftBalance` couples the
turbine work to the compressor, load-compressor, generator and accessory
loads, and `APUPerformance` computes useful power, equivalent SFC and thermal
efficiency. `APUInlet` and compressors use **CoolProp** real-gas properties.
The on-design Cantera chain replaces the combustor, turbine and shaft balance
with equilibrium/frozen `JetAMixture` disciplines.

Optional subsystems couple around this core:

- **IGV** (`LoadCompressor(enable_igv=True)`) modulates corrected bleed flow,
  pressure ratio, efficiency and surge margin; at `igv_deg = 0` it reproduces
  the base case exactly.
- **Staged compression** (`CoreCompressor(n_stages=...)`) splits the overall
  pressure ratio into equal-ratio stages with no intercooling by default.
- **Duct losses** via `pressure_loss_pi` and `bleed_line_pressure_ratio`; all
  loss coefficients default to zero.
- **Cooling** (`CoolingSystemModel`) computes rejected heat, coolant temperature,
  auxiliary power, bleed fraction and feasibility for both architectures.
- **Eductor** (`EductorModel`) is disabled by default and provides an explicit
  0D entrainment/back-pressure concept when enabled.

## GEMSEO data and Jacobian conventions

Every discipline exposes scalar variables as `np.array([value])`, i.e. shape
`(1,)`, and builds Jacobian blocks of shape `(1, 1)`. The shared helper
`fill_scalar_jacobian` enforces this 2D block convention. Analytical Jacobians
are implemented for the CoolProp disciplines, Cantera disciplines and maps;
smaller conceptual subsystem disciplines use central differences with declared
step sizes. Verification groups separate physical scales:

- temperatures: ~`5e-2 K` steps for real-gas/CoolProp and Cantera checks;
- dimensionless ratios/efficiencies/mass flows: ~`1e-4` steps;
- pressures and powers: ~`1 Pa/W` steps (and ~`1e-3` relative for equilibrium
  `pi_b` sensitivity in Cantera).

## Workflows

### On-design

`build_on_design_mda_coolprop()` constructs the Fase 2 `MDAChain` with
`MDANewtonRaphson`; `build_on_design_mda_cantera()` constructs the Fase 3 chain
around a shared `JetAMixture`. `run_on_design_cases()` returns reporting
records in °C, kg/h and kW while the MDA itself remains SI.

### Off-design

The Fase 4 chain is anchored at the solved Cantera design point. It combines
the synthetic `CentrifugalCompressorMap`, `CanteraCombustor`,
`CanteraTurbineMap`, `FlowBalance` and `CanteraShaftBalance` to update mass
flow and pressure ratio with altitude, Mach, hot-day offset, bleed and electric
load. `run_off_design_cases()` also includes the requested Fase 3 vs. Fase 4
MES comparison.

### Multipoint MDO

`APUMultipointDiscipline` evaluates the design point and three off-design
mission points for each design pair `(pi_c_d, m_core_d)`. `run_multipoint_mdo()`
wraps it in a GEMSEO `MDF` SLSQP scenario minimising weighted mission fuel
under hot-day `T_t3`, `EGT` and surge-margin constraints. The returned history
and optimum support reproducibility and plotting.

### Trade-off study

`run_tradeoff_study()` evaluates the APU and rotary engine on identical mission
points including ambient atmosphere, bleed and electric demand. It can produce
temperature and power sweeps, a feasibility frontier, cooling-system results,
eductor on/off variants, PNG figures and JSON/CSV data.

## Configuration and data I/O

`TradeoffConfig` nests mission points, APU parameters, rotary parameters,
cooling and eductor settings plus declared mass/volume correlations.
`load_config` and `save_config` support YAML (through `ruamel.yaml`) and JSON.
`save_records`/`load_records` export and reload flat study records as JSON or
CSV.

## Reproducible documentation artifacts

```bash
PYTHONPATH=src .venv/bin/python scripts/generate_artifacts.py
hugo --gc --minify -s docs
```

The script runs the on-design and off-design cases, Jacobian verification,
trade-off study, multipoint MDO and a coarse design-space grid, then writes
all figures under `docs/static/images/` and datasets under
`docs/static/data/`.
