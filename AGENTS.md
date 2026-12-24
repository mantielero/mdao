# Agent Guide

This file gives coding agents the conventions, commands and constraints needed
to work safely in this repository.

## Project overview

`apu_mdao` is a Python `src`-layout package that migrates five propulsion
tutorial prototype phases into a reusable GEMSEO 6.x + CoolProp + Cantera
library. The Hugo documentation site lives under `docs/` and is published to
GitHub Pages from the `main` branch by a GitHub Actions workflow.

Primary interfaces:

- `src/apu_mdao/workflows/on_design.py`: CoolProp and Cantera on-design MDAs,
  on-design cases, N2 diagram helper and Jacobian verification.
- `src/apu_mdao/workflows/off_design.py`: design anchor, off-design MDAs,
  envelope cases, map array export and Jacobian verification.
- `src/apu_mdao/workflows/multipoint_mdo.py`: multipoint discipline and full
  SLSQP optimization.
- `src/apu_mdao/workflows/tradeoff.py`: APU vs. rotary trade-off, sweeps,
  feasibility, cooling/eductor variants, plots and data export.
- `src/apu_mdao/io/config.py`: `MissionPoint`, `APUConfig`, `CoolingConfig`,
  `EductorConfig`, `RotaryEngineConfig`, `TradeoffConfig`, YAML/JSON I/O.
- `src/apu_mdao/io/datasets.py`: JSON/CSV record export and loading.

## Environment and commands

Use the existing virtual environment when working in this checkout:

```bash
PYTHONPATH=src .venv/bin/python ...
```

Run tests:

```bash
# Normal environment
pytest

# Include the slow multipoint MDO optimization test
APU_MDAO_SLOW_TESTS=1 pytest

# This checkout may not have pytest installed in .venv; in that case use the
# system pytest without shadowing the venv NumPy:
PYTHONPATH=src .venv/bin/python -c "import sys; sys.path.append('/usr/lib/python3.14/site-packages'); import pytest; raise SystemExit(pytest.main(['-q']))"
```

Regenerate all documentation plots and datasets:

```bash
PYTHONPATH=src .venv/bin/python scripts/generate_artifacts.py
```

Build the Hugo site:

```bash
hugo --gc --minify --source docs
```

The build output is written to `docs/public/` and must not be committed.

## Coding conventions

- Use strict SI units internally: K, Pa, kg/s, J/kg, J/(kg·K), W, m³/kg.
  Convert to °C, kg/h, kW or kWh only in reporting helpers or plot/data export.
- Pass GEMSEO discipline variables as 1D NumPy arrays, normally
  `np.array([value])`. Build Jacobian blocks as 2D arrays of shape
  `(dim_output, dim_input)` using the shared scalar-filling helper.
- Keep the baseline tutorial behavior as the default. Any optional feature
  (IGV, staged compression, duct losses, cooling, eductor, Cantera
  equilibrium) must be opt-in through explicit flags or constructor arguments.
- Preserve scale-separated Jacobian checks. Do not lower tolerances to hide
  finite-difference noise; use physically appropriate step sizes for
  temperatures (`5e-2 K`), dimensionless/mass/ratio variables (`1e-4`),
  composition `f` (`1e-5`), equilibrium `pi_b` (`1e-3`), pressures (`1 Pa`),
  powers/heat (`1 W`) and `LHV` (`100 J/kg`).
- Cantera equilibrium derivatives must include temperature and pressure total
  derivatives (`equilibrium_cp`, `equilibrium_dh_dp`), not frozen-property
  approximations. Keep CoolProp and Cantera/NASA-7 enthalpy references
  separate and convert through `thermo/enthalpy_scale.py`.
- Run Cantera workflows sequentially, not in parallel processes/threads at
  high concurrency, to avoid memory pressure and solver instability. The Cantera
  mixture wrapper is thread-local, but full MDA runs are still best kept
  sequential.
- Keep conceptual assumptions explicit in dataclasses, docstrings, docs and
  tests: synthetic compressor/turbine maps, rotary model, IGV map, eductor
  geometry, cooling-loop parameters and mass/volume correlations.
- Use the package-relative imports inside `apu_mdao`; do not reintroduce imports
  from `tutorial/`. The prototype scripts in `tutorial/archive/` are historical
  reference only and are not tested or imported.
- Keep `docs/content/` and code consistent. If a change affects models,
  variables, defaults, verification results or plots, update the relevant
  Hugo page and, when numerical results/figures change, rerun
  `scripts/generate_artifacts.py` and commit the regenerated static assets.

## Documentation and website conventions

- The Hugo site is sourced from `docs/` and configured in `docs/hugo.toml`.
- `baseURL` is `https://mantielero.github.io/mdao/`. Root-relative content
  links (such as `/docs/...` and `/images/...`) are canonified by Hugo; keep
  using static reference paths and verify the built `docs/public/` output.
- Math uses Goldmark passthrough plus KaTeX auto-render in the footer. Keep
  display equations in `$$...$$` and inline math in `$...$`.
- Generated plots belong under `docs/static/images/` and data under
  `docs/static/data/`. Every image referenced by Markdown must exist there
  before committing. Do not write generated files to random paths outside
  `docs/static/`.
- Run `hugo --gc --minify --source docs` after documentation edits. Check that
  there are no warnings and that rendered internal links/assets resolve.
- The deployment workflow is `.github/workflows/pages.yml`. It builds Hugo and
  deploys `docs/public` as the GitHub Pages artifact. Do not commit
  `docs/public/` or modify Pages deployment without checking the workflow and
  repository Pages settings.

## Tests and verification checklist

Before completing a change:

1. Run the fast test suite.
2. Run the full suite including `APU_MDAO_SLOW_TESTS=1` when touching MDO,
   Cantera, trade-off or shared solver code.
3. If outputs or documentation changed, regenerate artifacts and build Hugo.
4. Check all rendered image/link references resolve and no template syntax
   leaks into `docs/public/`.

## Repository hygiene

- Keep `AGENTS.md`, `README.md`, code comments and documentation in English.
- `.gitignore` excludes `.venv/`, Python caches, test/benchmark caches, build
  distributions, Hugo build output/locks and local study output.
- Do not delete `tutorial/archive/` unless the user explicitly asks; it is the
  historical trace of the migration.
- Do not add manufacturer-specific values to optional models without declaring
  assumptions and updating the documentation and tests.
