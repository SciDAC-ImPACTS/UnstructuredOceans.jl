# Automatic differentiation

UnstructuredOceans is differentiable end-to-end with [Enzyme.jl](https://enzyme.mit.edu/julia/).
Two modes are supported:

- **Forward mode** — cheap for a few inputs; used here to differentiate the final
  state with respect to a scalar parameter (the Laplacian viscosity).
- **Reverse mode (adjoint)** — efficient for many inputs and a scalar objective;
  used to compute the sensitivity of a loss to the whole initial state.
  Time-dependent reverse mode is made tractable with
  [Checkpointing.jl](https://github.com/Argonne-National-Laboratory/Checkpointing.jl)
  (the Revolve scheme).

Both are validated against finite differences in `examples/`.

## Prerequisites

Load the AD packages alongside `UnstructuredOceans` so the extensions activate:

```julia
using UnstructuredOceans
using Enzyme
using Checkpointing         # for reverse mode
```

On a GPU, reverse mode keeps its tape in the in-kernel malloc heap.
[`ocn_run_loop_checkpointed!`](@ref) raises it to at least 4 GiB
([`AD_DEVICE_HEAP_BYTES`](@ref)) itself; CUDA only lets the heap grow before the
first kernel that uses `malloc` is loaded, so if you differentiate in another way, or
need a larger heap, set it once at the start of the program (see
[Choose a compute backend](@ref)):

```julia
set_ad_device_heap!(arch)                     # 4 GiB; or set_ad_device_heap!(arch; bytes = ...)
```

The model's kernels take no `@Const` arguments on purpose: on CUDA, the Enzyme rule
for KernelAbstractions kernels does not tape the values read from an `@Const`
argument and reloads them in the reverse kernel, which gives wrong gradients when a
later launch overwrote the array (see the comment in `ext/UnstructuredOceansEnzymeExt.jl`).
Don't add `@Const` to new kernels.

## Forward mode: sensitivity to viscosity

[`ocn_run_loop_fwd!`](@ref) advances the model a fixed number of steps while
threading the viscosity `viscDel2` (a length-1 device array) through every
[`ocn_timestep`](@ref). Differentiate it with `Enzyme.autodiff(Forward, …)`,
marking `viscDel2` as `Duplicated` with a tangent of `1`; the shadow of `Prog` on
return holds ∂(final state)/∂(viscosity). Forward mode needs no loss, tape, or
checkpointing.

A complete, runnable example is
`examples/barotropic_gyre/enzyme_forward_test.jl`. It uses a one-day spin-up so
the viscosity signal rises above finite-difference noise, and validates against a
fixed-step FD reference.

## Reverse mode: adjoint of a scalar loss

The objective differentiated in the paper is the sum of squared sea-surface
height at the final time,

```math
J(\mathbf{u}_0) = \sum_{i=1}^{N} \eta_i(T)^2 ,
```

a natural precursor to state-estimation problems. Reverse mode is driven through
the checkpointed loop so each per-step Enzyme tape is freed before the next,
bounding heap use:

- [`OceanModel`](@ref) bundles all evolving state into one checkpointable struct.
- [`ocn_step!`](@ref) advances it by a single step (the unit that is
  differentiated).
- [`ocn_run_loop_checkpointed!`](@ref) runs `nsteps` under a Revolve `scheme`.
- [`ocn_loss`](@ref) runs the loop and returns ``J``.

Allocate a zeroed shadow of the state with [`ocn_init_shadows`](@ref), seed the
adjoint of the scalar objective, and let Enzyme propagate it back to the initial
state. The runnable references are
`examples/barotropic_gyre/enzyme_test.jl` and
`examples/inertial_gravity_wave/enzyme_test.jl`.

The checkpointed loop differentiates the viscosity through a separate array, so
the mesh's `momentumDel2` is never modified by a reverse sweep. To also get
``\partial J/\partial \nu_2``, give the model and its shadow distinct length-1
arrays, `OceanModel(…; viscDel2 = [ν₂])` and `OceanModel(…; viscDel2 = [0.0])`
(device arrays on a GPU); the shadow's array holds the derivative on return.

### Losses, controls and the multilayer model

`ocn_run_loop_checkpointed!(model, d_model, nsteps; loss, nsnaps)` takes any
[`AbstractLoss`](@ref): [`SshSquared`](@ref) (the default, the paper's loss),
[`WeightedSum`](@ref), [`Misfit`](@ref) (against a reference state),
[`RegionTracerContent`](@ref) (thickness-weighted tracer content of a region)
and [`TimeIntegrated`](@ref) (a loss summed over every step inside the
checkpointed loop). It returns the loss value. Build `d_model` with
[`ocn_init_shadows`](@ref)`(model)`: it gives the state, the Omega multilayer
carry-over state and every parameter a separate zero shadow, with the mesh
aliased. On return `d_model.Prog` holds the gradient with respect to the
initial state, [`layered_params`](@ref)`(d_model.physics.layered)` the gradients
with respect to the multilayer parameters (vertical-mixing and KPP parameters,
drag, surface stress and fluxes, mesh scaling, ...), and `d_model.viscDel2` the
gradient with respect to the viscosity.

Each Revolve checkpoint holds only [`ocn_checkpoint_copy`](@ref)`(model)`:
`Prog`, `simTime` and the multilayer carry-over state
([`layered_carry_paths`](@ref)); `snapshot = :full` stores a deep copy of the
whole model instead. The checkpointed gradient is bitwise that of plain reverse
mode (`checkpointing = false`), see `test/enzyme/test_Enzyme_checkpointed.jl`.

On the shallow-water path the parameters live on the mesh, which is inactive
for Enzyme. [`ocn_expose_controls`](@ref)`(model)` passes copies of them through
the `controls` keyword of the steppers (`model.physics.controls`, same values,
so the forward run is bitwise unchanged): the Laplacian viscosity `viscDel2`,
the biharmonic `[ν₄, DivFactor]` (`viscDel4`), the wind stress on edges
(`windStress`) and the manufactured-solution constants (`manufactured`).
[`ocn_controls`](@ref)`(d_model)` returns their gradients.
[`ocn_build_model`](@ref)`("omega.yml")` builds a model as the driver does, so a
Polaris forward step can be differentiated directly: `scripts/ad/polaris_adjoint.jl`
writes the sensitivity fields of a step to netCDF (`scripts/ad/plot_sensitivity.jl`
plots them), and `scripts/ad/verify_adjoint.jl` runs the Taylor, dot,
checkpointed-vs-plain and timing checks (`scripts/ad/compare_backends.jl`
compares the CPU and GPU gradients). `test/enzyme/test_Enzyme_polaris_sw.jl`
checks the Milestone-1 configurations (manufactured solution, geostrophic,
barotropic gyre) on small Polaris inputs.

Forward mode works on any model: seed `d_model = ocn_init_shadows(model)` (for
example one entry of a parameter) and call `ocn_run_loop_fwd!(model, d_model,
nsteps)`; `d_model.Prog` then holds the tangent of the final state.
`test/enzyme/ADCheck.jl` has the Taylor, dot and backend-comparison checks.

The resulting adjoint fields are spatially coherent and free of boundary
artefacts:

![Barotropic gyre primal fields and their reverse-mode sensitivities at 10 km](../assets/adjoint_10km.png)

## Validation and profiling

- **Gradient checks.** The example tests compare AD gradients against a
  fifth-order central finite-difference estimate; agreement ranges from
  ``\sim 10^{-10}`` (inertial gravity wave) to ``\sim 10^{-5}`` (gyre velocity),
  the latter limited by finite-difference cancellation on small gradients.
- **Profiling.** `examples/barotropic_gyre/PROFILING_AD.md` is a detailed guide
  to profiling the GPU reverse sweep correctly (warm up first, raise the heap,
  keep the horizon short, synchronize before timing).
