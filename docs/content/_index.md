---
title: "APU MDAO"
description: "Modular GEMSEO, CoolProp and Cantera library for APU and rotary-engine trade-off studies."
---

## From tutorial prototypes to a reusable library

This site documents the migration of the five tutorial prototype phases into the
installable Python package `apu_mdao`. The package keeps the original numerical
baselines while adding a modular architecture, explicit optional features,
off-design map coupling, multipoint MDO, a shared cooling/eductor subsystem and
an APU-versus-rotary-engine trade-off study.

<div class="card-grid">
  <a class="card" href="/docs/architecture/"><h3>Architecture</h3><p>Modules, GEMSEO disciplines, MDA chains and workflow entry points.</p></a>
  <a class="card" href="/docs/phases/"><h3>Tutorial phases 1–5</h3><p>Physics, baselines and decisions for every migrated phase.</p></a>
  <a class="card" href="/docs/diagrams/"><h3>N2 and T-s diagrams</h3><p>On-design and off-design coupling diagrams, cycle states and maps.</p></a>
  <a class="card" href="/docs/tradeoff/"><h3>Trade-off study</h3><p>APU vs. rotary engine under a weighted mission, cooling and eductor variants.</p></a>
  <a class="card" href="/docs/variables/"><h3>Expanded variables</h3><p>Inputs, outputs, defaults, units and optional feature fields.</p></a>
  <a class="card" href="/docs/legacy-adr/"><h3>Legacy differences &amp; ADRs</h3><p>Flat imports, duplicated classes, Jacobian scales and reference-state fixes.</p></a>
</div>

## Quick start

```python
from apu_mdao.workflows.on_design import (
    build_on_design_mda_coolprop,
    run_on_design_cases,
)

mda = build_on_design_mda_coolprop()
records = run_on_design_cases(mda)
for row in records:
    print(row["case"], row["T_t4_C"], row["EGT_C"], row["mf_kgh"])
```

```python
from apu_mdao.workflows.off_design import run_off_design_cases
from apu_mdao.workflows.tradeoff import run_tradeoff_study

envelope = run_off_design_cases()
tradeoff = run_tradeoff_study(
    plot_dir="out/plots",
    data_dir="out/data",
    include_sweeps=True,
    include_eductor_variants=True,
)
```

Reproduce the documentation figures and datasets:

```bash
PYTHONPATH=src .venv/bin/python scripts/generate_artifacts.py
hugo --gc --minify -s docs
```

## Modelling contract

- **Internal units are strict SI**: K, Pa, kg/s, J/kg, J/(kg·K), W, m³/kg.
  Reporting helpers convert to °C, kg/h, kW or kg/kWh only at the boundary.
- **NumPy 1D arrays** are the GEMSEO variable convention and every discipline
  Jacobian block is **2D** with shape `(dim_output, dim_input)`.
- **Baseline compatibility**: defaults keep the original tutorial behaviour.
  IGV, staged compression, cooling, eductor, duct-loss terms and Cantera
  equilibrium are selected explicitly through flags or constructors.
- **Explicit conceptual assumptions** are declared in dataclasses and docs for
  the rotary engine, synthetic compressor/turbine maps, IGV schedule, eductor
  geometry, cooling loop and mass/volume correlations.

## Verified baseline snapshot

| Case (on-design, CoolProp) | T_t4 [°C] | EGT [°C] | Fuel [kg/h] |
| :-- | --: | --: | --: |
| Tierra ISA — electric only (No Bleed) | 598.1 | 325.3 | 64.9 |
| Tierra ISA — ECS nominal + 90 kW | 815.2 | 484.5 | 108.0 |
| Tierra ISA+35 °C — MES (1.3 kg/s + 40 kW) | 915.9 | 559.0 | 117.6 |

| Case (Cantera on-design) | T_t4 [K] | T_t5 [K] | m_f [kg/s] |
| :-- | --: | --: | --: |
| ECS nominal, ISA sea level | 1083.574 | 760.887 | 0.0305845 |

The tolerance of these checks and the optional-feature regressions are covered
in the `tests/` suite.
