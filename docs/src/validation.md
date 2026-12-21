# Validation against Omega and Polaris

This page summarises how UnstructuredOceans.jl was checked against
[Omega](https://github.com/E3SM-Project/Omega), E3SM's C++/Kokkos ocean model, on the test cases of
[Polaris](https://github.com/E3SM-Project/polaris), E3SM's test system: the forward model, the GPU path and the
automatic-differentiation (AD) path. The numbers are for the code up to PR #28 (Omega develop
`0e560b5d30` re-sync, GPU-restructured 3-D kernels, GPU adjoint speed-up, the `FCTDerivative` option and the
GPU forward-mode and reverse-mode fixes; commit `eb5a124`). Items marked "follow-up PR #29" or "follow-up PR #30" are on separate
branches that build on #28.

## Definitions

| Term | Meaning |
|---|---|
| OC / OG | Omega on the CPU (Perlmutter CPU node) / on one NVIDIA A100 (Kokkos CUDA build) |
| JC / JG | UnstructuredOceans.jl on the CPU / on one A100 (CUDA.jl) |
| difference | maximum relative difference of the model state (layer thickness, normal velocity, tracers) over all output records of a task |
| bitwise | every state field in every record is identical to the last bit |
| stock / det | stock = the Polaris settings. det = convective trigger `TriggerBVF = -1e-12` and two KPP round-off fixes in **both** codes, which remove round-off-triggered switches |
| Taylor test | perturb a control by ε along a direction d. The remainder J(x+εd) − J(x) − ε g·d must fall like ε² (slope 2). Reported as passed / tests that have a finite-difference window. "sw": a limiter or KPP branch switches at every ε tried, so no clean FD check exists |
| dot test | forward mode (tangent) against reverse mode (adjoint): ⟨ẏ, ȳ⟩ = ⟨ẋ, x̄⟩. Relative mismatch |
| CPU vs GPU gradient | max(abs(g_GPU − g_CPU)) / max(abs(g_CPU)), same code, same inputs |

## 1. What is ported

Polaris runs the Julia model through a stand-in `omega.exe`: a short wrapper that starts the Julia driver on the
`omega.yml` that Polaris writes. The driver reads Omega's configuration and input files and writes Omega-named output,
and Polaris applies its own analysis to it. No Polaris code is changed.

**56 Omega-supported Polaris tasks** (Polaris main, Omega develop `0e560b5d30`):

| Family | Tasks | Steppers | Physics exercised |
|---|---|---|---|
| manufactured_solution | 4 (default, del2, del4, RK4) | UnsplitRK2, RK4 | nonlinear shallow water, del2/del4 viscosity, manufactured forcing |
| geostrophic (icos sphere) | 1 | RK4 | spherical shallow water, Coriolis |
| barotropic_gyre | 1 | SplitExplicitRK2 | wind stress, bottom drag, del2 |
| merry_go_round | 3 | RK4 | tracer advection orders 2/4, horizontal + vertical FCT, prescribed velocity |
| sphere_transport (icos, QU) | 8 | RK4 | tracer advection on the sphere, FCT, prescribed velocity |
| cosine_bell restart, decomp | 2 | RK4 | restart I/O (interchangeable with Omega's); decomp runs as one process |
| single_column (inertial, ekman, vmix_stable, vmix_unstable) | 4 | SplitExplicitRK2 | vertical mixing and its tridiagonal solver, surface stress, tracer restoring |
| barotropic_channel | 1 | SplitExplicitRK2 | partial columns, multilayer momentum |
| horiz_press_grad | 4 | Forward-Backward | finite-volume and centered pressure gradient, linear and TEOS-10 EOS |
| baroclinic_channel 10 km (RK4, split-explicit, default; decomp, threads, restart) | 8 | RK4, SplitExplicitRK2 | 3-D primitive equations, FCT tracers, restart |
| seamount | 3 | SplitExplicitRK2 | z-star and sigma coordinates, pressure-gradient error |
| overflow (linear z-star, nonlinear p-star) | 7 | SplitExplicitRK2 | tracer advection orders 2/3/4, FCT, convective adjustment, del4 |
| kpp_combined, kpp_cooling_with_mixedlayer | 2 | SplitExplicitRK2 | KPP with non-local flux, surface heat/freshwater fluxes |
| shortwave_pen, thermo | 2 | SplitExplicitRK2 | penetrating shortwave, thermodynamic surface fluxes |
| mixed_layer_eddies | 1 | SplitExplicitRK2 | submesoscale-eddy parameterization |
| realistic_global e3sm-qu240 (cached_forward SE / RK4, restart) | 3 | SplitExplicitRK2, RK4 | 60-level global ocean, KPP, partial bottom cells |
| realistic_global u-oi240 (forward, dynamic_adjustment 40 d) | 2 | SplitExplicitRK2 | global spin-up with Rayleigh damping, mesh-scaled viscosity |

Stepper coverage: Forward-Backward, UnsplitRK2, RK4 and SplitExplicitRK2 in the single-layer path; SplitExplicitRK2,
RK4 and Forward-Backward in the multilayer path.

**Not ported** (each raises an error if a configuration asks for it; no task among the 56 uses it): MPI domain
decomposition (the model runs on one node or one GPU), tracer del2/del4 diffusion, GlobalStats time averaging, MOC,
monthly averages, `RiverRunoffVerticalSpreading` (Omega #734). **Frazil** (10 Polaris tasks) is ported on a separate
branch and is not part of this release.

## 2. Forward agreement with Omega

Method: each forward step of the 56 tasks runs as a "unit" from the same Polaris inputs and the same runtime
`omega.yml` in all four codes, and the outputs are compared variable by variable.

### Counts (Omega develop `0e560b5d30`, stock)

| Pair | bitwise | ≤ 2e-9 |
|---|---|---|
| OC–JC | **40/56** (det: 40/56) | 56/56 |
| OG–JG | 1/56 | 35/56 |
| OC–OG (Omega's own CPU vs GPU) | 0/56 | 35/56 |
| JC–JG | 0/56 | 41/56 |

- At Omega e17561c the OC–JC count was 39/56. barotropic_gyre is now bitwise too (4.9e-10 → 0), a gain from a Julia-side
  change to the legacy split-explicit path. No task was lost, and no task changed class at 2e-9 in any pair.
- Every det step is OC–JC bitwise (57/57 step directories), including the KPP columns, MLE, qu240 and the 40-day
  u-oi240 dynamic_adjustment chain.
- mixed_layer_eddies and u-oi240 dynamic_adjustment are chaotic. They are counted as bitwise for OC–JC:† both CPU
  codes do the same arithmetic, so their difference starts at 0 and stays 0 for the whole run (15 d / 40 d).
- Run to run, OC, OG, JC and JG forward runs are each bitwise repeatable.

### The 16 tasks that are not OC–JC bitwise

All 16 use the legacy single-layer or prescribed-velocity paths of the Julia model:

| Tasks | OC–JC | Worst field |
|---|---|---|
| manufactured_solution ×4 | 5.3e-14 – 5.2e-13 | NormalVelocity |
| geostrophic | 7.2e-14 | NormalVelocity |
| merry_go_round ×3 | 4.9e-10 | Debug2 tracer |
| sphere_transport QU ×4 | 1.4e-12 – 6.4e-12 | Debug tracer (PseudoThickness ≤ 6.1e-14) |
| sphere_transport icos ×4 (incl. 60 km) | 7.1e-12 – 4.5e-10 | Debug tracer (PseudoThickness ≤ 7.9e-14) |

### Known causes of CPU–GPU differences

A switch-off study on Omega develop ran every task with a larger difference (overflow ×6, mixed_layer_eddies ×4,
qu240 split-explicit and RK4, u-oi240 1-day forward, and the 40-day dynamic_adjustment chain) in variants with one
vertical-mixing switch turned off at a time, in all four codes.

- **Julia CPU and Omega CPU are bitwise identical in all 67 variant runs**, every History file and field, including the
  40-day dynamic_adjustment chain. Omega on 1 and 14 MPI ranks is bitwise too. So on the CPU no Julia–Omega difference
  in these tasks needs a cause. The 16 tasks that are not OC–JC bitwise (above) use the legacy single-layer and
  prescribed-velocity code paths and stay ≤ 5e-10.
- **Every remaining difference is CPU vs GPU, and both codes show it**: Omega CPU vs Omega GPU is about the same size
  as Julia CPU vs Julia GPU. The seed is last-bit device arithmetic (FMA contraction, libdevice, summation order). It
  is amplified by a switch in the vertical mixing that round-off decides. Each cause below was confirmed by turning
  the switch off, which brings all GPU pairs back to round-off:

| Task group | Amplifier (identified by switch-off) | All GPU pairs, stock → switch off |
|---|---|---|
| overflow, order 2/3/4, z-star and p-star | strict convective trigger `N² < 0` acting on round-off N² in uniform columns | up to 1.8e-2 → ≤ 1.1e-12 (trigger −1e-12 or convection off) |
| overflow order 3/4 least-squares coefficients | not an amplifier: Omega computes them on the device and they differ at ≤ 2e-15, but order 2 and order 3/4 reach the same floor | – |
| mixed_layer_eddies, submesoscale off | the convective trigger (then a shear-mixing Richardson switch) | 0.18 – 0.40 → 2.5e-9 – 1.2e-8 over 15 days |
| mixed_layer_eddies, submesoscale on (Polaris setting) | chaotic eddying front, reached through convection or shear mixing | 0.3 – 1.2 → 1.4e-9 – 1.5e-8 (both off) |
| qu240 split-explicit / RK4 | KPP boundary-layer-index tie and a ±1-ulp top-level buoyancy jump, then the shear-mixing Richardson switch | 9.9e-4 / 2.2e-3 → ≤ 2e-11 |
| u-oi240 forward (1 day) | KPP (top jump, tie) | 1.7e-8 → 1.7e-11 |
| u-oi240 dynamic_adjustment (40 days) | intrinsically chaotic: every variant separates; the switches only set how fast | 2–3e-2; vertical mixing off still 1e-3 – 8.6e-3 |

The KPP tie and top-jump causes are in Omega's own formulas; they were identified in this study (Omega's GPU
build hits the index tie on qu240, OC–OG 9.9e-4 against JC–JG 1e-7).

For gradients the same switches make the derivative non-unique: the convective trigger (overflow stock: O(1) CPU vs
GPU), the FCT limiter's min/max ties (see `FCTDerivative` below), the KPP top jump (qu240 KPP-parameter gradient
1.5e-6, 4e-11 with the KPP fixes) and the mixed-layer-eddy switches (12.8 h window: 1e-6 – 1e-4 CPU vs GPU with
all switches on; ≤ 5e-11 with submesoscale off).

The same holds across code versions. The overflow GPU gradient (SshSquared, 16 steps, trigger fix) changed between
`6a8c86c` and `ae9afe7` by 3.9e-3 relative in the tracer part and 4.7e-8 in velocity, with J and the forward state
bitwise. The change comes from the explicit-fma fix in the vertical FCT bounds kernel (`aaea466`): since then the
reverse pass linearises about exactly the trajectory the plain model computes, so the new value is the consistent
one. Central finite differences along the directions that separate the two gradients do not converge (FCT ties and
convective switches), so FD cannot decide between them; both are valid one-sided derivatives. On the CPU the change
is ≤ 2.6e-12.

Further causes, from the earlier Omega e17561c study and the sphere follow-up on develop:

| Where | Size | Cause |
|---|---|---|
| overflow order 3/4 (history) | was 1.4e-5 – 1.7e-2 OC–JC | Julia's `sin` differed from glibc's by 1 ulp in the order-3/4 least-squares stencil, and the trigger above amplified it. Fixed by calling glibc trig in the stencil: now OC–JC bitwise |
| sphere_transport icos, Omega GPU | OC–OG, OG–JG up to 5.6e-6 (rotation 60 km, day 4) | Omega's acos/half-angle `sphere_angle` formula is ill-conditioned. An atan2 form brings Omega CPU–GPU to ≤ 5.8e-12 on all 28 non-60 km units. Julia keeps Omega's stock formula: on those 28 units OC–JC ≤ 1.7e-11 and JC–JG ≤ 3.5e-12 |
| sphere_transport icos 60 km (divergent, correlated) | Omega CPU–GPU with atan2 still 3.1e-8 (divergent) and 5.4e-10 (correlated) | FCT amplification events: the horizontal limiter grows a round-off seed about 40× per hour from hour 28 to hour 33 (divergent, 25° S). JC–JG and OC–JC grow in the same cells. With the limiter off: 5.7e-14 (Omega), 1.7e-14 (Julia) |

### Agreement on the GPU after the GPU-kernel restructuring

The restructured 3-D GPU kernels keep the GPU result as close to the CPU as before. CPU vs GPU, Julia, state max-rel:
baroclinic_channel RK4 4.1e-12, SE 8.1e-12; qu240 SE 6.2e-8; seamount 4.8e-9; kpp_combined 8.0e-12; overflow linear
z-star 1.2e-5 (trigger); MLE 0.23 (chaotic). The CPU path of the new line is bitwise identical to the develop re-sync on
128/128 output and restart files (29 units). The GPU forward-mode and mesh-adjoint fixes leave the plain forward bitwise unchanged (CPU 128/128,
GPU 31/31 files).

## 3. Polaris analysis

- **Omega develop suite:** 402 steps, "All passed successfully"; CF compliance 326/326. Property checks 89/90. The one
  fail, `column/vmix_unstable/forward_no_hadv_restoring` (salt), fails identically at e17561c: salt restoring does not
  conserve salt, by design.
- **Julia suite (same 402 steps):** every step that succeeds in the Omega suite (394 distinct step names) also succeeds
  with Julia, 0 FAIL. All 51 analysis, visualisation and check steps pass, including every convergence analysis, the
  sphere_transport mixing and filament analyses, the qu240/u-oi240 checks and the column analyses.
  - The four icos 60 km forward steps were run in place with the same wrapper on 18 cores, because Polaris gives a
    Julia step one core (about 5 h at 60 km). Polaris' post-run checks of those 4 steps were therefore not run; their
    analysis steps were.
- **Convergence orders** (the same as Omega's): manufactured_solution 2.000 (del4 1.997); geostrophic h 1.769, u 1.995;
  merry_go_round tracer 1.971 (order 2) and 1.980 (order 4).

## 4. GPU performance (forward, one A100)

| Comparison | Result |
|---|---|
| A100 vs one CPU core, largest mesh | 44× (gyre), 48× (inertial gravity wave); QU240 44–45× |
| A100 vs Omega on a 128-rank CPU node, gyre 40 → 5 km | 2.1 – 6.6× faster |
| A100 vs Omega on one A100, single layer (gyre, IGW) | 2 – 25× faster (8.7× at 2.56 M cells) |
| baroclinic_channel 10 km RK4 (20 levels), ms/step | **1.82** (before restructuring 8.02); Omega A100 2.50 |
| QU240 RK4 (60 levels), ms/step | **14.2** (before 51.6); Omega A100 11.9 |
| QU240 split-explicit, ms/step | **14.3** (before 35.6) |

The 3-D rows were measured on the perf-3d tree, whose GPU kernels are those of the restructuring commit on this line.
Omega on the GPU launches one thread block per column with layers as the inner loop. That suits 60-level oceans and
leaves a single-layer case little work per block, which explains the single-layer gap.

## 5. Automatic differentiation

### What is differentiable

- **Whole runs**, reverse mode with Revolve checkpointing (`ocn_run_loop_checkpointed!`) and forward mode
  (`ocn_run_loop_fwd!`), with every stepper above, on the CPU and on CUDA GPUs.
- **Losses:** `SshSquared`, `WeightedSum`, `Misfit`, `RegionTracerContent`, `TimeIntegrated`.
- **Controls:** the initial state (thickness, velocity, tracers) and the parameters. Shallow-water path: del2/del4
  viscosity, wind stress, manufactured-solution constants (via `ocn_expose_controls`). Multilayer path: vertical mixing,
  KPP, drag, surface stress and fluxes, mesh scaling, EOS coefficients (`layered_params`).
- **Differentiated and checked:** all M1 shallow-water and M2 tracer configurations, horiz_press_grad, thermo,
  shortwave_pen, ekman, seamount, baroclinic_channel, KPP column, overflow (16 steps) and qu240 split-explicit (3 steps).
- **Not differentiated:** mixed_layer_eddies and dynamic_adjustment (chaotic), u-oi240, frazil, the other overflow
  variants, qu240 RK4/restart.
- FCT limiters, KPP and convective adjustment make the model piecewise smooth. At a kink there is no unique
  derivative: Enzyme returns one one-sided derivative, and the Taylor test fails along directions that cross the kink.

### Gradient checks, shallow water and tracers (checkpointed reverse mode)

| Configuration | Taylor CPU | Taylor GPU | dot CPU / GPU | CPU vs GPU |
|---|---|---|---|---|
| manufactured_solution default / del2 (25 km, 100 steps) | 16/16 | 16/16 | ≤ 6.1e-13 / ≤ 8.2e-13 | 1.9e-10 / 5.6e-11 |
| manufactured_solution del4 / RK4 | 20/20, 16/16 | 20/20, 16/16 | ≤ 3.5e-13 / ≤ 9.8e-10 | 3.1e-8 / 1.1e-8 (near-zero gradients) |
| geostrophic 480 km / 60 km | 12/12, 12/12 | 12/12, 12/12 | ≤ 6.2e-13 / ≤ 5.4e-13 | 2.8e-12 / 9.7e-11 |
| barotropic_gyre 10 km (SW path) | 15/16 + 1 noise | 15/16 + 1 noise | 1.2e-12 / 2.7e-12 | 1.3e-6 (Misfit loss only; others ≤ 1e-11) |
| merry_go_round order 2 / 4 | 7/8 + 1 noise, 8/8 | same | ≤ 3.1e-14 / ≤ 3.5e-14 | 4.5e-11 / 3.6e-11 |
| merry_go_round FCT | 2/2 + 6 sw | 2/2 + 6 sw | 1.5e-13 / 1.2e-8 | **5.9e-9** (2.2e-9 off ties) |
| cosine_bell 480 km | 3/3 + 5 sw | 3/3 + 5 sw | 5.8e-15 / 3.6e-15 | 6.2e-14 |
| sphere_transport rotation (QU 180 km, icos 480 km) | 1/1 + 7 sw, 2/2 + 6 sw | same | ≤ 5.0e-13 / ≤ 5.1e-13 | 3.4e-4, 2.2e-4 (off ties ≤ 9.8e-13) |
| sphere_transport icos nondivergent / divergent / correlated | 1/1 + 3 sw, 2/2 + 2 sw, 1/1 + 11 sw | 0/0 + 4 sw, 2/2 + 2 sw, 0/0 + 12 sw | ≤ 2.4e-14 / ≤ 2.3e-14 | 1.2e-4 – 1.9e-4 (off ties ≤ 9.5e-14) |

No Taylor test with a finite-difference window fails. The sphere CPU–GPU differences sit only on cells of the flat
background where FCT neighbours tie exactly; there the derivative is not unique.

### Gradient checks, 3-D configurations

| Configuration (window) | Taylor CPU | Taylor GPU | dot CPU / GPU | CPU vs GPU (Stock) |
|---|---|---|---|---|
| horiz_press_grad ×4, 2 schemes (1, 10 steps) | 192/192 | 144/144 | all pass, ≤ 2e-13 | ≤ 3.6e-15 |
| thermo ×2 (24, 144 steps) | 30/30 | 22/22 | 32/32 / 32/32 | 7.9e-15 |
| shortwave_pen ×2 (18 steps) | 26/26 | 22/22 | 28/28 / 28/28 | 3.4e-15 |
| ekman (24, 144 steps) | 17/20 | 11/14 | 10/16 / 10/16 (degenerate tracer products) | WS(tr) 4.8e-7 |
| seamount ×3 (1, 2, 10 steps) | 25/45, 36/39, 35/38 | 19/36, 27/31, 27/29 | all CPU pass; GPU 10 steps: Stock 24/26, Band 26/26 (table below) | lin 5.1e-2 (1 step), nl 1e-6 – 1e-2 |
| baroclinic_channel 10 km SE (48 steps) | 13/18 | 11/15 | 10/10 / 9/10 (Band 10/10) | WS(tr) 7.8e-3, params ≤ 4e-12 |
| baroclinic_channel 10 km RK4 (48 steps) | 13/18 | 10/15 | 10/10 / 10/10 (≤ 1.3e-11) | WS(tr) 2.5e-2, params ≤ 3e-10 |
| overflow, trigger fix (16 steps) | non-smooth (convective switches) | same | ≤ 1.1e-11 / 5.8e-8 – 2.4e-7 | J 1.7e-13, colT 5.2e-3, tracers 2.28 pointwise |
| qu240 SE, KPP fixes (3 steps) | pass, FD 2.3e-5 at ε = 1e-7 | pass | ≤ 2.3e-11 / ≤ 2.5e-11 | ≤ 3.7e-11 |
| qu240 SE, stock (3 steps) | pass | pass | ≤ 3.0e-11 / ≤ 2.1e-8 | 1.5e-6 (KPP parameter), state ≤ 4.4e-9 |

- The Taylor failures in seamount, ekman and the baroclinic channel are along random directions that cross real kinks:
  FCT limiters on uniform tracers, and the order-3 upwind |u| at u = 0. With order 2 and limiters off, every state pair
  of the baroclinic channel passes (slope 2.00).
- Overflow with limiters and convection off is exactly differentiable (Taylor ratio 1e4 per two decades; FD 6.8e-8).
  With convection, every ε above 1e-10 flips convective decisions, so no FD window exists (with the trigger fix,
  0 flips at ε ≤ 1e-10).
- Forward mode reproduces the primal bitwise on the CPU and on the GPU (overflow, checked over 1 and 16 steps). On the GPU the Stock-FCT dot tests of the
  overflow are 5.8e-8 (colT) and 2.4e-7 (random direction), against 1e-14 on the CPU: with Stock FCT the forward and
  reverse linearisations can legitimately differ at near-ties.

### `FCTDerivative`: Stock and Band

```yaml
Advection:
  FCTDerivative: Stock      # Stock (default) | Band | Frozen
  FCTDerivativeTol: 1.0e-9
```

The option changes only the derivative the adjoint takes at an FCT limiter corner; the forward run is unchanged on the
CPU. **Stock** (default) differentiates whichever side the forward run landed on. In quiet cells (nearly uniform
tracer) that side is decided by the last bit, so CPU and GPU can take different one-sided derivatives. **Band** applies
a fixed rule within `tol` × (tracer size) of a corner: derivative 0 at a clamp, the average at tied max/min candidates,
and a round-off-sized antidiffusive flux split half in, half out. **Frozen** treats every limiter factor as a constant.

CPU vs GPU gradient, Stock → Band:

| Case | Stock | Band |
|---|---|---|
| overflow (trigger fix, 16 steps), colT direction | 5.2e-3 | 3.2e-9 |
| overflow, tracer gradient pointwise max-rel | 2.28 | 2.0e-6 |
| seamount linear, 1 / 10 steps, WS(tr) | 5.1e-2 / 1.2e-2 | 8.2e-9 / 2.5e-5 |
| seamount nl_exp, 10 steps | 1.1e-3 | 9.6e-7 |
| baroclinic_channel SE, 48 steps, WS(tr) | 7.8e-3 | 9.5e-7 |
| ekman, 24 steps, WS(tr) | 4.1e-8 | 7.5e-9 |

**When to use Band:** for reverse-mode gradients that must agree across CPU and GPU (or across code versions) in
configurations whose tracers start uniform or nearly so: overflow, seamount, ekman, the baroclinic channel. In the
usable large-ε window of overflow the Band gradient is also 3–8× closer to the finite-difference secant than Stock's.
Keep Stock for configurations without quiet cells; there both are the same.

Caveats:
- Band does not fix Taylor tests along generic directions: those cross real kinks, not round-off ones.
- Band depends on `tol`: with 1e-9 vs 1e-11 the overflow colT derivative differs by 1.7 %. Both are valid one-sided
  derivatives.
- With Band, the GPU forward run is not bitwise identical to Stock on the GPU (overflow SSH 7.9e-12; CPU bitwise).
- With Band, the GPU dot tests pass at round-off. On the GPU the primal that the reverse pass recomputes is bitwise
  equal to the plain primal, with Stock and with Band (Band since `eb5a124`: one subtraction in the vertical FCT bounds
  kernel is now written as the explicit fma that the plain kernel uses).

GPU dot tests (forward-mode tangent against reverse-mode adjoint), relative error or passing pairs (worst):

| Case | before the fixes | `ae9afe7` | `eb5a124` |
|---|---|---|---|
| overflow, trigger fix, Band (colT / random) | – | 3.3e-9 / 4.8e-8 | **8.1e-15 / 3.3e-14** |
| overflow, stock trigger, Band (colT / random) | 4.2e-7 / 2.9e-6 | 6.9e-7 / 5.4e-5 | **1.3e-14 / 1.3e-14** |
| overflow, trigger fix, Stock (colT / random) | 1.5e-2 / 0.11 | 5.8e-8 / 2.4e-7 | 5.8e-8 / 2.4e-7 (Stock unchanged) |
| seamount linear, 10 steps, Stock / Band | 7/10, 2/10 | 10/10, 10/10 | 10/10 (4.2e-11) Band |
| seamount nl_exp, 10 steps, Stock / Band | 7/8, 3/8 | 8/8, 8/8 | 8/8 (3.2e-13) Band |
| seamount nl_linp, 10 steps, Stock / Band | 6/8, 3/8 | 6/8 (5.2e-10), 4/8 (4.0e-6) | 8/8 (3.5e-13) Band |
| baroclinic_channel SE, 48 steps, Band | 8/10 | 6/10 (1.4e-7) | **10/10 (1.4e-13)** |

A pair passes at relative error ≤ 1e-10 (or ≤ 1e-13 relative to the norms of tangent and adjoint). The Stock rows
were not rerun at `eb5a124` (the commit changes only the Band/Frozen branch). The remaining Stock misses (overflow
5.8e-8, seamount nl_linp 2 pairs at 5.2e-10) are FCT and convection ties where forward and reverse mode take
different one-sided derivatives; Band removes them on seamount.

### Adjoint cost (whole run, checkpointed, after compilation)

| Case | A100 adjoint | before the speed-up | CPU adjoint | AD/primal A100 |
|---|---|---|---|---|
| overflow lz3, 16 steps, 4 snapshots | **1.4 s** | 564 s | 17.8 – 21.5 s | 16.5 – 16.7 |
| qu240 split-explicit, 3 steps, 2 snapshots | **1.2 s** | 388 s | 9.7 – 13.0 s | 26 – 28 |
| thermo, 24 steps | 1.2 s | 360 s | 0.8 s | |
| ekman, 24 steps | 1.5 s | 2433 s | 3.0 s | |
| shortwave_pen, 18 steps | 0.8 s | 274 s | 0.5 s | |
| seamount, 1 / 10 steps | 0.14 / 0.8 s | about 2.7 h (1 step) | 1.2 / 9.4 s | |
| baroclinic_channel 10 km, 48 steps, SE / RK4 | 3.5 / 1.6 – 1.9 s | did not finish | 22 / 12.9 s | 11 / 20 |
| barotropic_gyre 10 km, 8 RK4 steps (paper benchmark; PR #24 code) | 0.095 s | 6.14 s | | 15.7 (was 1,066) |
| shallow water and tracers (M1/M2 harness) | | | | 10 – 47 (CPU 10 – 26) |

CPU: 16 threads on a node shared by 7–8 runs; 21.5 s and 13.0 s are with 32 threads. The 3-D speed-up comes from splitting
the vertical FCT kernel into 2-D kernels (no loop inside the kernel, so no device-malloc tape), a cached
KernelAbstractions Enzyme rule without per-launch synchronisation, and a loss-independent step adjoint. The GPU
forward results are bitwise unchanged by it.

### GPU compile time (first call)

The first GPU adjoint of a configuration includes Enzyme and GPU compilation:

| Case | this line | follow-up PR #29 |
|---|---|---|
| overflow, 16 steps, first adjoint | 1378 s (earlier runs 1239 – 1274 s) | **733 s** (−47 %) |
| qu240 split-explicit, 3 steps, first adjoint | 3897 s (earlier 3747 s) | **1038 s** (−73 %) |
| overflow, first forward-mode (tangent) call | 577 s (earlier 543 – 553 s) | **73 s** (−87 %) |
| compiled adjoint, overflow / qu240 | 1.42 s / 1.15 – 1.16 s | 1.42 s / 1.11 s |
| primal, overflow / qu240, ms/step | 5.30 / 13.81 | 5.33 / 13.22 |

The first column was measured at `ae9afe7`, in the same jobs as the PR #29 column (the earlier runs are older
measurements on the same line).

Step-2 tasks on this line: 820 – 1750 s; baroclinic_channel 1192 – 1282 s. Follow-up PR #29 routes kernel launches
through a wrapper whose Enzyme rules keep the KernelAbstractions/CUDA launch code out of Enzyme's per-launch host
thunks (about 80 thunks of about 10 s each), and splits the KPP per-edge terms into their own kernel. Forward states,
J and tangents are bitwise unchanged; GPU gradients differ only at the run-to-run level of atomics (≤ 2.7e-13
overflow, ≤ 1.7e-12 qu240). GPU runtests 77668 pass, 0 fail, 8 broken.

### Calibration and sensitivity examples (follow-up PR #30)

Follow-up PR #30 adds physical losses (`SectionTransport`, `BoundaryLayerDepth`, `BottomTracer`, `BottomDensity`,
`RegionHeatContent`, 69 new checks) and two demonstrations (CPU; the branch is based on `eb5a124`):

- **KPP calibration.** Polaris `single_column/kpp_combined` (16 columns × 27 layers, split-explicit, 4 days = 576
  steps). Controls: the KPP critical bulk Richardson number Ri_c (truth 0.25) and the background diffusivity κ_b
  (truth 1e-5 m²/s). Observations: final T and S of a reference run with the true values (twin experiment). LBFGS on
  reverse-mode gradients recovers both to ≤ 6.2e-11 relative from three starting points in 14 – 23 iterations. One
  loss + gradient costs 8.5 forward runs (17 s against 2.0 s). AD vs central FD: 3e-8 – 1.3e-6. With observation
  noise at the σ level, Ri_c is recovered to +0.3 % and κ_b to −47 %; the Hessian from the adjoint gives posterior
  standard deviations of ±5.5 % (Ri_c) and ±64 % (κ_b), so 4 days of profiles constrain Ri_c but not κ_b. On the GPU,
  J agrees with the CPU to ≤ 1.6e-12 and the resolved gradient components to ≤ 1e-10; a compiled GPU adjoint takes
  0.45 – 0.8 s.
- **QU240 sensitivity maps, 1 day** (24 steps, cold start from the Polaris initial state): Drake Passage transport and
  North Atlantic 0–700 m heat content with respect to initial T and S. The heat-content gradient agrees with FD to
  4.5e-5 – 6e-4; the Drake gradient to 2 – 4 % (FD itself varies by 2 %). The transport is a cold-start transient, so
  the maps show the model's 1-day response, not a spun-up ocean. Over 5 days the FD checks fail (switching during the
  adjustment), and those maps are not used.

## 6. Known issues and limitations

- **GPU forward mode (tangent): fixed on this line.**
  - (a) The CUDA.jl forward-mode rule for derived arrays (views and reshapes of a CuArray) built the tangent on the
    primal memory, so the multilayer RK4 stepper gave a nonzero tangent from a zero seed. We ship a corrected rule;
    baroclinic_channel RK4 GPU dot tests now pass 10/10 (worst 1.25e-11, before 0/10).
  - (b) The forward-mode version of the vertical FCT bounds kernel contracted one multiply-subtract differently from
    the primal, 1 ulp. The contraction is now written explicitly; the forward-mode primal is bitwise the plain primal,
    and the overflow GPU dot test went from 1.5e-2 – 0.85 to 5.5e-8 – 2.4e-7.
  - Reverse mode was correct before and is unchanged. Plain forward results are bitwise unchanged (CPU 128/128,
    GPU 31/31 files).
- **Mesh arrays no longer receive adjoints.** Vertical mixing and KPP received the edge lengths in a plain tuple, and
  the reverse pass added a tiny adjoint into the (shared) mesh arrays. They are now passed as an inactive type; a new
  test checks that no derivative pass changes any array the model shares with its shadow. Existing gradients changed
  only at round-off (≤ 2.6e-12).
- **Band FCT derivative, GPU reverse pass: fixed (`eb5a124`).** The reverse pass recomputed the Band primal 1 ulp off
  the plain primal, which flipped convective decisions at exact ties (overflow GPU dot 3.3e-9 – 5.4e-5). Now bitwise;
  dot tests 1e-14 (section 5). Open: with Band, the GPU forward run is not bitwise equal to Stock (h 2.2e-13).
- **GPU compile time.** The first GPU adjoint compiles for 14 – 29 min on the step-2 tasks, about 23 min for overflow
  and about 65 min for qu240; the first forward-mode call about 10 min. Follow-up PR #29 cuts overflow to 733 s, qu240
  to 1038 s and the forward-mode call to 73 s (section 5). Later calls in the same session are fast.
- **Stock FCT tracer gradients are not reproducible across platforms or code versions** at quiet-cell ties (overflow
  CPU vs GPU 2.28 pointwise). Any single directional number for Stock is a sample of tie noise; use Band.
- **Frazil** (10 Polaris tasks) is not included in this release; it lives on a separate branch.
- **meshScaling FD check: fixed.** The AD was right (forward vs reverse 3.2e-10); the finite-difference check was
  limited by round-off at its small steps, and a Richardson-extrapolation term had a literal typo. The check now uses
  well-conditioned steps (rel. error 3.7e-5) with the tolerance unchanged.
- **Test suite** (`eb5a124`): CPU runtests 76326/76326 and every Enzyme set passes on the CPU (checkpointed 538,
  fct_deriv 87, omega_realistic 32/32). A100 runtests 77668 pass, 0 fail, 8 broken (tests marked broken before).
  Plain forward output is bitwise unchanged by all the fixes (CPU 128/128, GPU 31/31 files).
- **Twin CPU code.** On the CPU the model runs the pre-restructuring versions of 14 files (`src/cpu_base/`), selected at
  compile time. A later change to one of these files must go into both copies.
- **Single process.** No MPI: decomposition tasks run the whole mesh in one process, and Polaris gives a Julia step one
  core unless the step is run by hand.
