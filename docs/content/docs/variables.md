---
title: "Expanded variables"
summary: "Inputs, outputs, defaults and units for every discipline and study configuration."
weight: 20
---

All discipline variables use strict SI units and are exchanged as 1D NumPy
arrays. Defaults are chosen to reproduce the tutorial baselines. Fields marked
*optional* only appear when the corresponding feature is enabled.

## Core APU disciplines (CoolProp)

### `APUInlet`

| Variable | Kind | Unit | Default | Description |
| :-- | :-- | :-- | --: | :-- |
| `T_0` | input | K | 288.15 | Static ambient temperature |
| `P_0` | input | Pa | 101325 | Static ambient pressure |
| `M_0` | input | – | 0 | Flight Mach number |
| `pi_d` | input | – | 0.985 | Intake total-pressure ratio |
| `V_0` | output | m/s | – | Flight velocity |
| `a_0` | output | m/s | – | Ambient speed of sound |
| `T_t0`, `P_t0` | output | K, Pa | – | Stagnation state (isentropic) |
| `T_t2`, `P_t2` | output | K, Pa | – | Intake/diffuser outlet total state |
| `h_t2`, `s_t2` | output | J/kg, J/(kg·K) | – | Outlet enthalpy and entropy |

`APUInlet(..., mach_loss_coeff=0.0)` optionally adds a ram-dependent duct loss.

### `LoadCompressor`

| Variable | Kind | Unit | Default | Description |
| :-- | :-- | :-- | --: | :-- |
| `T_t2`, `P_t2` | input | K, Pa | 288.15, 99805.125 | Bleed inlet state |
| `m_bleed` | input | kg/s | 1.0 | Bleed mass flow |
| `pi_lc` | input | – | 3.5 | Load-compressor pressure ratio |
| `eta_lc` | input | – | 0.80 | Isentropic efficiency |
| `igv_deg` | input (optional) | deg | 0.0 | IGV angle, present when `enable_igv=True` |
| `T_tb`, `P_tb` | output | K, Pa | – | Bleed discharge total state |
| `h_tb`, `s_tb` | output | J/kg, J/(kg·K) | – | Bleed discharge properties |
| `delta_s_lc` | output | J/(kg·K) | – | Entropy rise |
| `W_lc` | output | W | – | Shaft power |
| `pi_lc_eff`, `eta_lc_eff`, `m_bleed_corr_rel`, `SM_lc` | output (optional) | –, –, –, % | – | Effective pressure ratio, efficiency, corrected-flow factor and surge margin |

### `CoreCompressor`

| Variable | Kind | Unit | Default | Description |
| :-- | :-- | :-- | --: | :-- |
| `T_t2`, `P_t2` | input | K, Pa | 288.15, 99805.125 | Inlet state |
| `m_core` | input | kg/s | 2.0 | Core mass flow |
| `pi_c` | input | – | 6.0 | Overall pressure ratio |
| `eta_c` | input | – | 0.82 | Isentropic efficiency (per stage if staged) |
| `T_t3`, `P_t3` | output | K, Pa | – | Compressor discharge total state |
| `h_t3`, `s_t3` | output | J/kg, J/(kg·K) | – | Discharge properties |
| `delta_s_c` | output | J/(kg·K) | – | Entropy rise |
| `W_c` | output | W | – | Shaft power |
| `eta_c_overall` | output (optional) | – | – | Overall isentropic efficiency when staged |

Constructor options: `n_stages` (default 1), `eta_stage` (overrides input
efficiency), `interstage_pressure_ratio` (default 1.0, no interstage loss).

### `Combustor` (CoolProp reference)

| Variable | Kind | Unit | Default | Description |
| :-- | :-- | :-- | --: | :-- |
| `T_t3`, `P_t3` | input | K, Pa | 520, 598830.75 | Compressor discharge state |
| `m_core` | input | kg/s | 2.0 | Inlet core flow |
| `T_t4` | input | K | 1100 | Turbine inlet temperature |
| `pi_b` | input | – | 0.96 | Combustor total-pressure ratio |
| `eta_b` | input | – | 0.985 | Combustion efficiency |
| `LHV` | input | J/kg | 43.1e6 | Lower heating value |
| `P_t4` | output | Pa | – | Combustor exit pressure |
| `h_t4` | output | J/kg | – | Combustor exit enthalpy |
| `f`, `m_f` | output | –, kg/s | – | Fuel-air ratio and fuel flow |
| `m_4` | output | kg/s | – | Combustor exit mass flow |

### `CanteraCombustor`, `CanteraTurbine`, `CanteraShaftBalance`

These replace the CoolProp analogues on the Fase 3/5 equilibrium path and
require a `JetAMixture` instance. `CanteraCombustor` takes the same inputs as
`Combustor`; `CanteraTurbine` takes `T_t4`, `P_t4`, `m_4`, `P_t5`, `eta_t`,
`f` and outputs `T_t5`, `h_t5`, `s_t5`, `delta_s_t`, `W_t`, `pi_t`.
`CanteraShaftBalance` takes `W_c`, `W_lc`, `W_gen`, `W_acc`, `eta_m`, `h_t5`,
`m_4`, `P_t4`, `W_t`, `f` and returns `W_t_req`, `h_t4_req`, `T_t4`,
`shaft_residual`. The `mix.equilibrium` flag selects equilibrium or frozen
composition.

### `Turbine` (CoolProp)

| Variable | Kind | Unit | Default | Description |
| :-- | :-- | :-- | --: | :-- |
| `T_t4`, `P_t4` | input | K, Pa | 1100, 574877.5 | Turbine inlet total state |
| `m_4` | input | kg/s | 2.03 | Turbine mass flow |
| `P_t5` | input | Pa | 104458.8 | Required exhaust total pressure |
| `eta_t` | input | – | 0.86 | Isentropic efficiency |
| `T_t5` | output | K | – | Turbine exit total temperature (EGT) |
| `h_t5`, `s_t5` | output | J/kg, J/(kg·K) | – | Exit properties |
| `delta_s_t` | output | J/(kg·K) | – | Entropy generation/rise |
| `W_t` | output | W | – | Turbine shaft power |
| `pi_t` | output | – | – | Pressure ratio `P_t4/P_t5` |

### `GeneratorLoad`, `ShaftBalance`, `ExhaustDuct`, `APUPerformance`

| Discipline | Inputs (default) | Outputs |
| :-- | :-- | :-- |
| `GeneratorLoad` | `P_elec` (90 kW), `eta_gen` (0.92), `eta_gb` (0.97) | `W_gen` |
| `ShaftBalance` | `W_c`, `W_lc`, `W_gen`, `W_acc` (12 kW), `eta_m` (0.98), `h_t5`, `m_4`, `P_t4` | `W_t_req`, `h_t4_req`, `T_t4`, `shaft_residual` |
| `ExhaustDuct` | `P_0` (101325 Pa), `pi_exh` (0.97) | `P_t5 = P_0/pi_exh` |
| `APUPerformance` | `W_lc`, `P_elec`, `m_f` (0.03 kg/s), `LHV` (43.1e6 J/kg) | `W_useful`, `SFC_useful`, `eta_th_useful` |

`ExhaustDuct` accepts `loss_coeff_flow` and `loss_coeff_mach` constructor
arguments, but the default zero coefficients reproduce the tutorial baseline.

## Off-design maps and flow matching

### `CentrifugalCompressorMap`

Inputs: `T_t2`, `P_t2`, `N_rel` (default 1.0), `pi_c` (default design ratio).
Outputs: `m_core`, `T_t3`, `P_t3`, `h_t3`, `s_t3`, `delta_s_c`, `W_c`, `eta_c`,
`beta_c`, `n_c`, `m_c_corr_rel`, `SM` (surge margin in %). Constructor anchors:
`T_t2_d`, `P_t2_d`, `m_core_d`, `pi_c_d`, `eta_c_d`, `k_s` (0.10). The map
coefficients are a declared synthetic representation.

### `CanteraTurbineMap`

Inputs: `T_t4`, `P_t4`, `m_4`, `P_t5`, `f`, `N_rel` (default 1.0). Outputs:
`T_t5`, `h_t5`, `s_t5`, `delta_s_t`, `W_t`, `pi_t`, `eta_t`, `m_4_map`,
`flow_residual`. Anchored with `m_4_d`, `P_t4_d`, `T_t4_d`, `P_t5_d` and
`eta_t_d`.

### `FlowBalance`

Inputs: `m_4`, `m_4_map`, `P_t4`, `pi_b`, `P_t2`. Outputs: `pi_c` and
`flow_error_rel`. It solves the compressor/turbine continuity coupling
`pi_c = P_t4/(pi_b P_t2) · m_4/m_4_map`.

## Optional feature models

### `CoolingSystemModel` / `CoolingSystemDiscipline`

Discipline inputs: `Q_heat`, `T_0`, `m_core`, `bleed_fraction`. Outputs:
`Q_rejected`, `m_coolant`, `T_coolant_out_K`, `T_coolant_out_C`, `T_margin_K`,
`W_cool_aux`, `m_bleed_cool`, `m_core_effective`, `pi_cooler`,
`thermal_efficiency_cooling`, `feasible`. `CoolingConfig` parameters are
documented in the cooling page; all are declared conceptual values.

### `EductorModel` / `EductorDiscipline`

Discipline inputs: `m_primary`, `P_primary`, `T_primary`, `P_secondary`,
`T_secondary`. Outputs: `m_secondary`, `m_mixed`, `entrainment_ratio`, `P_mixed`,
`T_mixed`, `P_t5_required`, `backpressure_delta`, `delta_P_primary`,
`secondary_ventilation_gain`, `thermal_signature_reduction`.
`EductorConfig(enabled=False, area_ratio=0.25, entrainment_design=0.35,
pressure_recovery=0.78, primary_loss_coeff=0.03, secondary_loss_coeff=0.05,
backpressure_reduction=0.04, cooling_air_gain_per_secondary=1.0, mass_kg=4.5,
volume_m3=0.012)`.

### `RotaryEngineDiscipline`

Inputs: `P_shaft` (90 kW), `T_0` (288.15 K), `P_0` (101325 Pa), `N_rel` (1.0).
Outputs: `P_shaft_actual`, `P_max`, `load_frac`, `m_f`, `SFC`, `eta_brake`,
`EGT_K`, `T_peak_K`, `Q_cooling`, `Q_exhaust`, `Q_other`, `m_air`, `m_exh`,
`air_excess`, `feasible`. `RotaryEngineConfig` exposes displacement, design
speed, compression ratio, gamma, efficiencies, heat fractions, AFR and
mass/volume conceptual coefficients.

## Study configuration (`TradeoffConfig`)

| Field group | Fields and defaults |
| :-- | :-- |
| `mission` | Four `MissionPoint`s: `dp` (0.35), `no_bleed` (0.35), `mes` (0.10), `alt6` (0.20). Each has `name`, `altitude_m`, `dT_isa`, `mach`, `m_bleed`, `P_elec`, `weight`. |
| `apu` | `m_core=2.0`, `m_bleed=1.0`, `pi_c=6.0`, `eta_c=0.82`, `pi_lc=3.5`, `eta_lc=0.80`, `pi_b=0.96`, `eta_b=0.985`, `eta_t=0.86`, `eta_m=0.98`, `pi_d=0.985`, `pi_exh=0.97`, `P_elec=90e3`, `W_acc=12e3`, `eta_gen=0.92`, `eta_gb=0.97`, `LHV=43.1e6`, `T_t4_guess=1080`, `enable_igv=False`, `n_stages=1`, `enable_cooling=False`, `enable_eductor=False`, nested `cooling`/`eductor`. |
| `rotary` | `RotaryEngineConfig`: `displacement_m3_per_rev=2.6e-3`, `rpm_design=6000`, `compression_ratio=8.5`, `gamma=1.35`, `eta_combustion=0.97`, `eta_mechanical=0.88`, `eta_volumetric_design=0.90`, pumping/cooling/exhaust fractions, `lhv=43.1e6`, `afr_stoich=14.7`, `cp_exhaust=1150`, `mass_per_kw_kg=1.6`, `volume_per_kw_m3=2.2e-3`. |
| `cooling` | `CoolingConfig(...)` described on the cooling page. |
| `eductor` | `EductorConfig(...)` described above. |
| conceptual trade-off correlations | `apu_mass_per_kw_kg=3.2`, `apu_volume_per_kw_m3=4.5e-3`, `cooling_mass_per_kw_kg=1.8`, `cooling_volume_per_kw_m3=2.5e-3`, `apu_heat_fraction_fuel=0.16`, `apu_heat_fraction_elec=0.08`, `rotary_heat_fraction_elec=0.08`, `max_EGT_C=650`, `max_EGT_rotary_C=900`. |

## Multipoint MDO variables

`APUMultipointDiscipline` inputs: `pi_c_d` (default 6.0) and `m_core_d`
(default 2.0). Outputs include weighted `mf_mission_kgh`, per-point fuel flows
(`mf_dp_kgh`, `mf_no_bleed_kgh`, `mf_mes_kgh`, `mf_alt6_kgh`), hot-day
temperatures (`T_t3_mes_C`, `T_t4_mes_C`, `EGT_mes_C`), surge margin values
and normalised constraints `g_Tt3`, `g_EGT`, `g_SM`. Design bounds in the
workflow are `pi_c_d ∈ [4.5, 9.0]` and `m_core_d ∈ [1.7, 3.2]`.
