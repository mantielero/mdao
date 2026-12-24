---
title: "Cooling system, eductor and optional features"
summary: "Explicit conceptual models for thermal management, ventilation and compressor features, all disabled by default."
weight: 60
---

## Design rule

No radiator, heat-exchanger, ejector or manufacturer map geometry was provided
in the tutorial. The library therefore exposes **declared conceptual
parameters** rather than hidden constants, and every optional feature is
disabled by default so the tutorial baseline is preserved.

## Shared cooling system

`CoolingSystemModel` is shared by the APU and rotary-engine architectures in
the trade-off study.

### Equations

For heat load $Q_{\text{heat}}$ and coolant heat capacity rate

$$
\dot m_{\text{cool}} =
\begin{cases}
Q_{\text{heat}}/(c_{p,\text{cool}}\,\Delta T_{\text{design}}), & \dot m_{\text{fixed}} = 0,\\
\dot m_{\text{fixed}}, & \text{otherwise},
\end{cases}
$$

the coolant outlet temperature and feasibility margin are

$$
T_{\text{cool,out}} = T_0 + \frac{Q_{\text{heat}}}{\dot m_{\text{cool}}\,c_{p,\text{cool}}},
\qquad
\Delta T_{\text{margin}} = T_{\text{cool,max}} - T_{\text{cool,out}}.
$$

Auxiliary fan/pump power and rejected heat are

$$
W_{\text{cool,aux}} = f_{\text{aux}}\,Q_{\text{heat}}, \qquad
Q_{\text{rejected}} = Q_{\text{heat}} + W_{\text{cool,aux}}.
$$

Bleed diversion removes $\dot m_{\text{bleed,cool}} = x_{\text{cool}}\dot m_{\text{core}}$
from the effective core flow; the main-path cooler pressure ratio is
$\pi_{\text{cooler}}$ (≤ 1). The model is feasible when
$\Delta T_{\text{margin}} \ge 0$.

### Declared parameters (`CoolingConfig`)

| Parameter | Default | Meaning |
| :-- | --: | :-- |
| `coolant_cp` | 3500 J/(kg·K) | Effective oil/water-glycol coolant capacity |
| `coolant_mass_flow` | 0 kg/s | Fixed flow; 0 means derived from heat load |
| `coolant_design_dt` | 40 K | Design coolant temperature rise |
| `T_coolant_max_C` | 115 °C | Coolant outlet limit |
| `pump_efficiency` | 0.70 | Conceptual pump efficiency |
| `fan_efficiency` | 0.65 | Conceptual fan efficiency |
| `radiator_pressure_drop_pa` | 800 Pa | Conceptual radiator pressure drop |
| `aux_power_fraction` | 0.018 | Fan + pump electric power / rejected heat |
| `pi_cooler` | 0.985 | Total-pressure ratio of cooled main path |
| `bleed_cooling_fraction` | 0.0 | Fraction of core flow diverted to cooling |
| `bleed_duct_pi` | 0.97 | Cooling bleed duct pressure ratio |
| `mass_per_kw_kg` | 2.0 kg/kW | Conceptual cooling-system mass correlation |
| `volume_per_kw_m3` | 3.0e-3 m³/kW | Conceptual cooling-system volume correlation |

The discipline wrapper `CoolingSystemDiscipline` accepts `Q_heat`, `T_0`,
`m_core` and `bleed_fraction` and returns all derived quantities in SI, with
central-difference Jacobian blocks (`Q_heat` step 1 W, other inputs 1e-3/1e-4).
In the trade-off study the heat load uses declared fuel/electric shares from
`TradeoffConfig` (`apu_heat_fraction_fuel`, `apu_heat_fraction_elec`,
`rotary_heat_fraction_elec`) and the cooling auxiliary power is fed back into
the electric demand in an iterative loop (`n_cooling_iter=2`).

## Optional eductor

`EductorModel` is a 0D jet-pump/ventilation concept. With
`enabled=False` (the default) it returns zero secondary flow and no
back-pressure change. When enabled it computes:

$$
\mu = \min\!\left(\mu_{\text{design}}\min(1, 4A_r)\left(0.4 + 0.6\,\frac{P_r-1}{P_r+1}\right),\,
\mu_{\text{design}}\right),
$$

where $P_r = \max(P_p/P_s, 1)$ is the primary-to-secondary pressure ratio and
$A_r$ the declared area ratio. Mixed flow and temperature follow mass and
enthalpy mixing:

$$
\dot m_s = \mu\dot m_p,\qquad
\dot m_{\text{mix}} = \dot m_p + \dot m_s,\qquad
T_{\text{mix}} = \frac{\dot m_p T_p + \dot m_s T_s}{\dot m_{\text{mix}}}.
$$

The mixed pressure is capped by recovery of the primary total pressure, and
the required exhaust back-pressure is reduced by
$f_{\text{bp}}=\text{backpressure\_reduction}$:

$$
P_{\text{t5,req}} = P_{\text{mix}}\,(1-f_{\text{bp}}), \qquad
\Delta P_{\text{bp}} = P_p - P_{\text{t5,req}}.
$$

The parameters are: `area_ratio=0.25`, `entrainment_design=0.35`,
`pressure_recovery=0.78`, `primary_loss_coeff=0.03`,
`secondary_loss_coeff=0.05`, `backpressure_reduction=0.04`,
`cooling_air_gain_per_secondary=1.0`, `mass_kg=4.5`, `volume_m3=0.012`.
When enabled in the trade-off study, it raises the effective exhaust
back-pressure ratio seen by the APU and adds the declared mass/volume to the
sizing estimate; the eductor-variant run compares `eductor_enabled=False/True`
explicitly.

## Compressor IGV and staged compression

### IGV

`LoadCompressor(enable_igv=True)` adds the input `igv_deg` (default 0°) and
the outputs `pi_lc_eff`, `eta_lc_eff`, `m_bleed_corr_rel`, `SM_lc`. The
conceptual linear `IGVMap` is:

$$
k_{\dot m} = 1 + 0.008\,\theta,\quad
k_\pi = 1 + 0.004\,\theta,\quad
k_\eta = 1 - 0.0004\,|\theta|,\quad
\mathrm{SM} = 15 - 0.30\,\theta\ \ [\%],
$$

clamped to $\theta \in [-20^\circ, 30^\circ]$. At $\theta = 0$ all factors are
exactly one, reproducing the base case. The discipline Jacobian includes IGV
derivatives (checked at step `1e-3`, threshold `1e-4`).

### Staging

`CoreCompressor(n_stages=N, eta_stage=None, interstage_pressure_ratio=1.0)`
splits compression into equal pressure-ratio stages with the same per-stage
isentropic efficiency and no interstage cooling by default. It returns
`eta_c_overall` in addition to the baseline outputs and is verified with a
`5e-2 K` temperature step. Setting `n_stages=1` (default) uses the single
stage analytic path.

## Duct loss models

`pressure_loss_pi(pi_duct, loss_coeff_mach, mach, loss_coeff_flow,
mass_flow_rel, loss_coeff_heat, heat_load_rel)` applies explicit
multiplicative corrections to a base duct pressure ratio; all coefficients
default to zero. `bleed_line_pressure_ratio` uses the flow-loss term for a
bleed/cooling duct. `APUInlet(mach_loss_coeff=0.0)` and `ExhaustDuct` keep
tutorial defaults unchanged.

## Choosing features in configuration

```python
from dataclasses import replace
from apu_mdao.io import default_tradeoff_config

cfg = default_tradeoff_config()
cfg.apu.enable_igv = True
cfg.apu.n_stages = 2
cfg.apu.enable_cooling = True
cfg.apu.enable_eductor = True
cfg = replace(cfg, cooling=replace(cfg.cooling, coolant_design_dt=35.0))
```

All flags are explicit; leaving them at their defaults reproduces the
tutorial baselines.
