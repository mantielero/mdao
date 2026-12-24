---
title: "Mathematics and Jacobian conventions"
summary: "Equations behind the thermodynamics, combustion solver, Jacobians and MDO formulation."
weight: 80
---

## Math support in this Hugo site

This site uses Goldmark's `passthrough` extension so inline `$...$` and
display `$$...$$` math survive Markdown rendering, and KaTeX auto-render
renders equations in the browser. Inline example: the compressor isentropic
efficiency is $\eta_c = (h_{t3,s}-h_{t2})/(h_{t3}-h_{t2})$.

$$
\eta_c = \frac{h_{t3,s} - h_{t2}}{h_{t3} - h_{t2}},
\qquad
W_c = \dot m_{\text{core}}\,(h_{t3} - h_{t2}).
$$

## Real-gas thermodynamics

CoolProp provides the state properties $h(T,P)$, $s(T,P)$, $c_p$, $v$, and
$\alpha$. The differentials used in the analytic Jacobians are

$$
dh = c_p\,dT + v(1-\alpha T)\,dP,
\qquad
ds = \frac{dh - v\,dP}{T} = \frac{c_p}{T}\,dT - \alpha v\,dP.
$$

For an isentropic compression from $(T_{\text{in}}, P_{\text{in}})$ to
$P_{\text{out}} = \pi P_{\text{in}}$:

$$
h_{\text{out},s} = h(s_{\text{in}}, P_{\text{out}}),
\qquad
h_{\text{out}} = h_{\text{in}} + \frac{h_{\text{out},s} - h_{\text{in}}}{\eta_c},
\qquad
T_{\text{out}} = T(h_{\text{out}}, P_{\text{out}}).
$$

The turbine expansion uses the same identities with
$h_{\text{out}} = h_{\text{in}} - \eta_t (h_{\text{in}} - h_{\text{out},s})$.

## Intake and stagnation

For static ambient $(T_0, P_0)$ and flight Mach $M_0$:

$$
V_0 = M_0 a_0,\qquad
h_{t0} = h(T_0,P_0) + \frac{1}{2}V_0^2,\qquad
P_{t0} = P(h_{t0}, s(T_0,P_0)),
$$

then $P_{t2} = \pi_d P_{t0}$ and
$T_{t2} = T(h_{t0}, P_{t2})$. Optional Mach/flow/heat losses multiply the
duct pressure ratio by declared factors:
$\pi_{\text{eff}} = \pi_{\text{duct}}(1-k_M M^2)(1-k_{\dot m} m_{\text{rel}}^2)(1-k_Q Q_{\text{rel}})$.

## Combustor residual and implicit Jacobian

The Cantera combustor solves fuel-air ratio $f$ from

$$
R(f, x) = h_{t3} + f\,\eta_b\,\mathrm{LHV} - h_{t4}(T_{t4}, \pi_b P_{t3}, f) = 0
$$

with effective fuel enthalpy $h_{f,\text{eff}}=\eta_b\mathrm{LHV}$. For any
input $x_i$ (including $T_{t3}, T_{t4}, \pi_b, P_{t3}, \eta_b, \mathrm{LHV}$),
the implicit-function theorem gives

$$
\frac{\partial f}{\partial x_i} = -\frac{\partial R/\partial x_i}{\partial R/\partial f},
\qquad
\frac{\partial R}{\partial f} = h_{t3} + (1+f)\frac{\partial h_{t4}}{\partial f} - h_{f,\text{eff}}.
$$

Equilibrium derivatives are evaluated as total derivatives at constant
composition-plus-reaction equilibrium (centred differences for
$\partial h/\partial T|_P$ and $\partial h/\partial P|_T$). The same Gibb's
identity is applied at the turbine exit:

$$
ds_{t4} = \frac{dh_{t4} - v_{t4}\,dP_{t4}}{T_{t4}},\qquad
dT_{t5} = \frac{dh_{t5}}{c_{p,\text{eq},5}},\qquad
ds_{t5} = \frac{dh_{t5} - v_{t5}\,dP_{t5}}{T_{t5}}.
$$

## Shaft balance

The shaft residual enforces

$$
\dot m_4\left(h_{t4,\text{req}} - h_{t4}(T_{t4}, P_{t4}, f)\right)=0,
\qquad
h_{t4,\text{req}} = h_{t5} + \frac{W_c + W_{lc} + W_{\text{gen}} + W_{\text{acc}}}
{\eta_m\,\dot m_4}.
$$

Differentiating gives the Jacobian $dW_t/dx$ and $dT_{t4}/dx$ used by the
MDA Newton solver. All $1\times1$ blocks are stored in 2D arrays of shape
`(1,1)`.

## Jacobian check scaling

GEMSEO's `check_jacobian` approximates derivatives by finite differences.
Because the model mixes $O(1)$ ratios with pressures of $O(10^5\ \mathrm{Pa})$,
temperatures of $O(10^2$–$10^3\ \mathrm{K})$ and tiny equilibrium pressure
sensitivities, verification is split into scale groups:

| Variable class | Example | Step used |
| :-- | :-- | --: |
| Temperature | `T_t2`, `T_t3`, `T_t4` | 5e-2 K |
| Dimensionless ratio/efficiency | `pi_c`, `eta_t`, `m_bleed` | 1e-4 |
| Small composition | `f` | 1e-5 |
| Equilibrium pressure ratio | `pi_b` | 1e-3 |
| Pressure | `P_t2`, `P_t4`, `P_t5` | 1 Pa |
| Power/heat | `W_*`, `Q_heat` | 1 W |
| `LHV` | fuel heating value | 100 J/kg |

For the off-design maps, the compressor map check is performed at a nearby
non-stationary point because the efficiency map is stationary in $N_{\text{rel}}$
at design speed; checking on a quadratic maximum amplifies CoolProp round-off
in the tiny enthalpy sensitivity.

## Off-design map and flow balance

The compressor map uses corrected speed $n_c = N_{\text{rel}}/\sqrt{\theta_2}$,
pressure-ratio span and load parameter $\beta$; turbine map uses a Stodola
ellipse and corrected speed ratio. Flow matching enforces

$$
\pi_c = \frac{P_{t4}}{\pi_b P_{t2}}\,\frac{\dot m_4}{\dot m_{4,\text{map}}},
\qquad
\varepsilon_{\text{flow}} = \frac{\dot m_4 - \dot m_{4,\text{map}}}{\dot m_{4,\text{map}}}.
$$

## Multipoint MDO problem

$$
\min_{x = (\pi_{c,d},\,m_{\text{core},d})} \sum_i w_i\,\dot m_{f,i}(x)\,3600
$$

$$
\text{s.t.}\quad
g_{T_{t3}} = \frac{T_{t3,\text{mes}} - 325}{100} \le 0,\quad
g_{\text{EGT}} = \frac{\text{EGT}_{\text{mes}} - 600}{100} \le 0,\quad
g_{\text{SM}} = \frac{10 - \text{SM}_{\min}}{10} \le 0.
$$

## Cooling and eductor equations

Cooling:

$$
T_{\text{cool,out}} = T_0 + \frac{Q}{\dot m_{\text{cool}} c_{p,\text{cool}}},\quad
W_{\text{aux}} = f_{\text{aux}}Q,\quad
Q_{\text{rej}} = Q + W_{\text{aux}},\quad
\text{feasible} \iff T_{\text{cool,max}} - T_{\text{cool,out}} \ge 0.
$$

Eductor entrainment and mixing are documented on the
[cooling and eductor page](/docs/cooling-eductor/); the entrainment ratio is

$$
\mu = \min\!\left(\mu_{\text{design}}\min(1,4A_r)\left(0.4+0.6\frac{P_r-1}{P_r+1}\right),\,\mu_{\text{design}}\right),
\qquad
P_{\text{t5,req}} = P_{\text{mix}}(1-f_{\text{bp}}).
$$
