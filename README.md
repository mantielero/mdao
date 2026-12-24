# APU MDAO

Modular GEMSEO 6.x models and studies for an aircraft auxiliary power unit
(APU), its optional thermal/ventilation subsystems, and a conceptual trade-off
against a rotary engine. The package preserves the numerical baselines of the
original tutorial prototypes while adding a reusable library structure,
real-gas CoolProp properties, Cantera equilibrium models, off-design maps,
multipoint MDO and a shared cooling/eductor subsystem.

**Documentation:** <https://mantielero.github.io/mdao/>

## Features

- **On-design APU MDA** (`workflows/on_design.py`): CoolProp real-gas chain
  with inlet, load compressor, core compressor, combustor, turbine, shaft
  balance, exhaust duct and performance. Includes analytic Jacobians and
  scale-separated `check_jacobian` verification.
- **Cantera equilibrium path** (`workflows/on_design.py`,
  `thermo/cantera_mixture.py`): Jet-A/GRI-Mech 3.0 equilibrium or frozen
  combustion, turbine expansion and shaft balance with equilibrium-aware
  derivatives and reference-enthalpy handling.
- **Off-design envelope** (`workflows/off_design.py`): synthetic compressor
  and turbine maps anchored at the solved design point, flow matching,
  altitude/Mach/hot-day cases and analytic map Jacobians.
- **Multipoint MDO** (`workflows/multipoint_mdo.py`): GEMSEO MDF/SLSQP design
  of core pressure ratio and core mass flow, minimizing weighted mission fuel
  under hot-day temperature and surge-margin constraints.
- **APU vs. rotary-engine trade-off** (`workflows/tradeoff.py`): mission
  comparison at shared boundary conditions, temperature/power sweeps,
  feasibility frontier, cooling loads, eductor variants, mass/volume sizing
  and JSON/CSV data exports.
- **Optional explicit features**: IGV schedule, staged compression, duct-loss
  coefficients, cooling system and eductor. All are disabled by default so the
  tutorial baselines are unchanged.
- **Configuration and data I/O** (`io/`): dataclass configurations with
  YAML/JSON round-trip and flat record export/load as JSON or CSV.
- **Hugo documentation site** (`docs/`): architecture, variable reference,
  tutorial phases 1–5, N2/T-s diagrams, maps, trade-off plots, math/Jacobian
  conventions and architecture decision records.

## Installation

Requires Python 3.11+ and a working CoolProp/Cantera installation.

```bash
python -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"
```

## Quick start

On-design CoolProp cases:

```python
from apu_mdao.workflows.on_design import (
    build_on_design_mda_coolprop,
    run_on_design_cases,
)

mda = build_on_design_mda_coolprop()
for row in run_on_design_cases(mda):
    print(row["case"], row["T_t4_C"], row["EGT_C"], row["mf_kgh"])
```

Off-design envelope:

```python
from apu_mdao.workflows.off_design import run_off_design_cases

out = run_off_design_cases(include_mes_fase3_comparison=True)
for row in out["results"]:
    print(row["corto"], row["T_t4_C"], row["EGT_C"], row["mf_kgh"])
```

Trade-off study with plots and data export:

```python
from apu_mdao.workflows.tradeoff import run_tradeoff_study

result = run_tradeoff_study(
    plot_dir="out/plots",
    data_dir="out/data",
    include_sweeps=True,
    include_eductor_variants=True,
)
print(result["summary"]["delta_pct"])
```

Multipoint MDO:

```python
from apu_mdao.workflows.multipoint_mdo import run_multipoint_mdo

result = run_multipoint_mdo(max_iter=12, x0=(6.2, 2.3))
print(result["optimum"], result["opt_vals"]["mf_mission_kgh"])
```

## Verified baseline numbers

| On-design CoolProp case | T_t4 [°C] | EGT [°C] | Fuel [kg/h] |
| :-- | --: | --: | --: |
| Sea level ISA, electric only (No Bleed) | 598.1 | 325.3 | 64.9 |
| Sea level ISA, ECS nominal + 90 kW | 815.2 | 484.5 | 108.0 |
| Sea level ISA+35 °C, MES (1.3 kg/s + 40 kW) | 915.9 | 559.0 | 117.6 |

Cantera on-design ECS nominal design point: `T_t4 = 1083.574 K`,
`T_t5 = 760.887 K`, `m_f = 0.0305845 kg/s`.

Multipoint MDO from `(6.2, 2.3)`: feasible optimum at
`pi_c_d = 6.8629`, `m_core_d = 2.1498 kg/s`, mission-weighted fuel
`85.570 kg/h`.

See the [documentation](https://mantielero.github.io/mdao/) for the full
tables, plots and datasets.

## Testing

```bash
pytest
```

The multipoint MDO optimization regression is slow because it solves four
Cantera MDA points per evaluation. Enable it explicitly with:

```bash
APU_MDAO_SLOW_TESTS=1 pytest
```

## Reproducing the documentation artifacts

```bash
PYTHONPATH=src python scripts/generate_artifacts.py
hugo --gc --minify --source docs
```

The script regenerates all plots under `docs/static/images/` and datasets under
`docs/static/data/`. The generated figures and data are committed so the Hugo
deployment does not need to run CoolProp/Cantera during the Pages build.

## Repository layout

```text
src/apu_mdao/
  thermo/              ISA atmosphere, CoolProp and Cantera wrappers, enthalpy scale
  disciplines/apu/     Modular APU disciplines, optional IGV/staging/losses/maps
  disciplines/rotary/  Conceptual 0D/mean-value rotary engine
  disciplines/subsystems/  Shared cooling loop and optional eductor
  io/                  Config dataclasses and YAML/JSON/CSV I/O
  workflows/           On-design, off-design, multipoint MDO and trade-off
tests/                 Regression, Jacobian, optional-feature, I/O and study tests
scripts/               Reproducible artifact generation
docs/                  Hugo documentation site (content, layouts, static assets)
docs/public/           Generated site output (ignored by git)
tutorial/archive/      Original prototype scripts kept for historical reference
```

## Modelling conventions and assumptions

- Internal variables are strict SI; reporting helpers convert to °C, kg/h, kW
  or kg/kWh at the boundary.
- GEMSEO variables are 1D NumPy arrays and Jacobian blocks are 2D arrays of
  shape `(dim_output, dim_input)`.
- Defaults reproduce the original tutorial baselines. Optional features are
  opt-in.
- No manufacturer data was supplied for the extensions, so synthetic maps,
  rotary-engine parameters, IGV response, eductor geometry, cooling-loop
  parameters and mass/volume correlations are explicit, documented conceptual
  assumptions.

## License

No license file has been added yet; treat the repository content as
all-rights-reserved unless a license is added.
