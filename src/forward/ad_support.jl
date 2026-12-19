# ---------------------------------------------------------------------------
# Support for automatic differentiation of whole runs (Enzyme.jl): loss
# functionals, the checkpointed model state, the parameters of the Omega
# multilayer state, and the plain stepping loop used by forward mode. The
# Enzyme-specific parts are in ext/UnstructuredOceansEnzymeExt.jl
# (`ocn_init_shadows(model)`, forward mode) and
# ext/UnstructuredOceansCheckpointingExt.jl (`ocn_run_loop_checkpointed!`).
# ---------------------------------------------------------------------------

# ===========================================================================
# Loss functionals
# ===========================================================================
#
# Every loss adds its value to a 1-element device array `acc` through a
# KernelAbstractions kernel with a single work item that sums sequentially:
# Enzyme differentiates KA kernels like every other kernel of the model, but has
# no rule for a GPU `mapreduce`/`sum`. The sequential sum also makes the value
# (and its adjoint) independent of the launch configuration.

"""
    AbstractLoss

Supertype of the scalar objectives [`ocn_run_loop_checkpointed!`](@ref)
differentiates: [`SshSquared`](@ref), [`WeightedSum`](@ref), [`Misfit`](@ref),
[`RegionTracerContent`](@ref) and [`TimeIntegrated`](@ref). A loss is
evaluated on the state at the last time level (`Prog.*[end]`) by
[`ocn_loss!`](@ref).
"""
abstract type AbstractLoss end

"""
    SshSquared()

``J = \\sum_i \\mathrm{ssh}_i^2`` over all cells (the paper's loss).
"""
struct SshSquared <: AbstractLoss end

const LOSS_FIELDS = (:ssh, :normalVelocity, :layerThickness, :tracers, :normalBarotropicVelocity)

function _check_loss_field(field::Symbol)
    field in LOSS_FIELDS ||
        throw(ArgumentError("loss field must be one of $(LOSS_FIELDS), got :$field"))
    return field
end

"""
    WeightedSum(field::Symbol, w)

``J = \\sum_i w_i x_i`` where `x = Prog.<field>[end]` (`:ssh`,
`:normalVelocity`, `:layerThickness`, `:tracers` or
`:normalBarotropicVelocity`) and `w` is an array of the same size on the
model's backend. Linear in the state, so it is also the loss of the
forward/reverse dot test.
"""
struct WeightedSum{F, W} <: AbstractLoss
    w::W
end
WeightedSum(field::Symbol, w) = WeightedSum{_check_loss_field(field), typeof(w)}(w)

"""
    Misfit(field::Symbol, ref, w)

``J = \\sum_i w_i (x_i - \\mathrm{ref}_i)^2`` with `x = Prog.<field>[end]`
(data assimilation and calibration against a reference state `ref`).
"""
struct Misfit{F, R, W} <: AbstractLoss
    ref::R
    w::W
end
Misfit(field::Symbol, ref, w) = Misfit{_check_loss_field(field), typeof(ref), typeof(w)}(ref, w)

"""
    RegionTracerContent(mask, tracer::Integer)

Thickness-weighted tracer content
``J = \\sum_c m_c \\sum_{k} h_{k,c}\\, \\phi_{l,k,c}`` of tracer `l = tracer`
over the active layers `minLevelCell[c]:maxLevelCell[c]` of each cell. `mask` is a
per-cell weight on the model's backend: 0/1 for a region, or `areaCell` times
the region indicator for a volume integral.
"""
struct RegionTracerContent{L, M} <: AbstractLoss
    mask::M
end
RegionTracerContent(mask, tracer::Integer) = RegionTracerContent{Int(tracer), typeof(mask)}(mask)

"""
    TimeIntegrated(loss::AbstractLoss)

``J = \\sum_{n=1}^{N} J_{\\text{loss}}(x^n)``: `loss` evaluated after every one
of the `N` steps (not on the initial state), accumulated inside the
checkpointed loop. Multiply the weights of `loss` by `dt` for a time integral.
"""
struct TimeIntegrated{L <: AbstractLoss} <: AbstractLoss
    loss::L
end

_loss_field(model, ::Val{:ssh}) = model.Prog.ssh[end]
_loss_field(model, ::Val{:normalVelocity}) = model.Prog.normalVelocity[end]
_loss_field(model, ::Val{:layerThickness}) = model.Prog.layerThickness[end]
_loss_field(model, ::Val{:tracers}) = model.Prog.tracers[end]
_loss_field(model, ::Val{:normalBarotropicVelocity}) = model.Prog.normalBarotropicVelocity[end]

# Single work-item loss kernels: the running sum is kept in a register and stored once
# (same additions in the same order as accumulating into acc[1]), so the reverse kernel
# needs no per-iteration cache (see sum_array).
@kernel function loss_wsum!(acc, x, w, n)
    @inbounds begin
        a = acc[1]
        for j = 1:n
            a = a + w[j] * x[j]
        end
        acc[1] = a
    end
end

@kernel function loss_misfit!(acc, x, ref, w, n)
    @inbounds begin
        a = acc[1]
        for j = 1:n
            d = x[j] - ref[j]
            a = a + w[j] * d * d
        end
        acc[1] = a
    end
end

@kernel function loss_tracer_content!(acc, tr, h, mask, minLC, maxLC, ::Val{L}, nC, N) where {L}
    @inbounds begin
        a = acc[1]
        for c = 1:nC
            s = 0.0
            for k = 1:N
                if k >= minLC[c] && k <= maxLC[c]
                    s += h[k, c] * tr[L, k, c]
                end
            end
            a = a + mask[c] * s
        end
        acc[1] = a
    end
end

"""
    ocn_loss!(acc, loss::AbstractLoss, model::OceanModel)

Add the value of `loss` on the current state of `model` to `acc[1]` (a
1-element array on the model's backend) with a single-work-item KA kernel.
[`TimeIntegrated`](@ref) adds its inner loss (the per-step accumulation).
"""
function ocn_loss!(acc, ::SshSquared, model)
    x = model.Prog.ssh[end]
    sum_array(KernelAbstractions.get_backend(x), 1)(acc, x, length(x), ndrange=1)
    return nothing
end

function ocn_loss!(acc, loss::WeightedSum{F}, model) where {F}
    x = _loss_field(model, Val(F))
    length(loss.w) == length(x) || throw(DimensionMismatch("WeightedSum weights"))
    loss_wsum!(KernelAbstractions.get_backend(x), 1)(acc, x, loss.w, length(x), ndrange=1)
    return nothing
end

function ocn_loss!(acc, loss::Misfit{F}, model) where {F}
    x = _loss_field(model, Val(F))
    length(loss.w) == length(x) == length(loss.ref) || throw(DimensionMismatch("Misfit arrays"))
    loss_misfit!(KernelAbstractions.get_backend(x), 1)(acc, x, loss.ref, loss.w, length(x),
                                                      ndrange=1)
    return nothing
end

function ocn_loss!(acc, loss::RegionTracerContent{L}, model) where {L}
    tr = model.Prog.tracers[end]; h = model.Prog.layerThickness[end]
    VM = model.Mesh.VertMesh
    N, nC = size(h)
    1 <= L <= size(tr, 1) || throw(ArgumentError("RegionTracerContent: no tracer $L"))
    loss_tracer_content!(KernelAbstractions.get_backend(h), 1)(acc, tr, h, loss.mask,
                                                              VM.minLevelCell, VM.maxLevelCell,
                                                              Val(L), nC, N, ndrange=1)
    return nothing
end

ocn_loss!(acc, loss::TimeIntegrated, model) = ocn_loss!(acc, loss.loss, model)

# the parts of a loss evaluated inside the time loop (after every step) and
# after it (on the final state)
loss_after_step!(acc, ::AbstractLoss, model) = nothing
loss_after_step!(acc, loss::TimeIntegrated, model) = ocn_loss!(acc, loss.loss, model)
loss_final!(acc, loss::AbstractLoss, model) = ocn_loss!(acc, loss, model)
loss_final!(acc, ::TimeIntegrated, model) = nothing

"""
    ocn_loss_value(model, nsteps; loss=SshSquared()) -> Float64

Primal value of `loss` after advancing `model` (in place) `nsteps` steps, as
[`ocn_run_loop_checkpointed!`](@ref) defines it. For finite differences and
Taylor tests.
"""
function ocn_loss_value(model, nsteps::Int; loss::AbstractLoss=SshSquared())
    acc = KernelAbstractions.zeros(KernelAbstractions.get_backend(model.Prog.ssh[end]), Float64, 1)
    for _ in 1:nsteps
        ocn_step!(model)
        loss_after_step!(acc, loss, model)
    end
    loss_final!(acc, loss, model)
    return Array(acc)[1]
end

# ===========================================================================
# Forward mode
# ===========================================================================

"""
    ocn_run_loop_fwd!(model::OceanModel, nsteps)

Advance `model` `nsteps` steps with [`ocn_step!`](@ref) (shallow-water or Omega
multilayer). This is the function forward-mode AD differentiates: with Enzyme
loaded, `ocn_run_loop_fwd!(model, d_model, nsteps)` runs
`autodiff(Forward, ocn_run_loop_fwd!, Const, Duplicated(model, d_model), Const(nsteps))`,
so `d_model.Prog` on return holds the tangent of the final state along the
seed set in `d_model` (e.g. one entry of a parameter of
[`layered_params`](@ref)`(d_model.physics.layered)` set to 1).
"""
function ocn_run_loop_fwd!(model::OceanModel, nsteps::Int)
    for _ in 1:nsteps
        ocn_step!(model)
    end
    return nothing
end

# ===========================================================================
# State of the Omega multilayer model, by role in a checkpointed adjoint
# ===========================================================================
#
# `OmegaLayered.a` holds four kinds of arrays:
#   (a) carry-over state: read by the next step before it is overwritten
#       (listed by `layered_carry_paths`, established empirically by the scramble
#       test in test/enzyme/test_Enzyme_checkpointed.jl);
#   (b) parameters and forcing (`layered_param_paths`): never written by a step,
#       differentiable controls with their own shadows;
#   (c) static mesh-derived data (`layered_static_paths`): never written;
#   (d) scratch: everything else, overwritten before it is read in every step.
# A checkpoint of the model needs Prog, simTime and (a) only
# (`ocn_checkpoint_copy`); (b), (c), (d), Diag and Tend can be shared between
# the live model and its checkpoints.

const LAYERED_STATIC_PATHS = ((:minLC,), (:maxLC,), (:minLET,), (:minLEB,), (:maxLET,), (:maxLEB,),
                              (:eoeT,), (:woeT,), (:botDepth,), (:wts,), (:horz, :minLVT),
                              (:horz, :maxLVB), (:refPML,), (:smTimeScale,), (:provis, :coef))
const LAYERED_PARAM_PATHS = ((:sfcP,), (:tidal,), (:sal,), (:vmixParams,), (:dragParams,),
                             (:normalStress,), (:climo,), (:piston,), (:meshScaling, :del2),
                             (:meshScaling, :del4), (:sflux,), (:kRed,), (:kBlue,), (:swParams,),
                             (:smParams,), (:kpp, :P), (:kpp, :iceFrac), (:kpp, :wind),
                             (:kpp, :stressZ), (:kpp, :stressM))

_haspath(x, p::Tuple{}) = x !== nothing
_haspath(x, p::Tuple) = x isa NamedTuple && haskey(x, p[1]) && _haspath(x[p[1]], Base.tail(p))
_getpath(x, p::Tuple) = foldl((y, k) -> y[k], p; init=x)

"""
    layered_static_paths(L::OmegaLayered) -> Tuple

Paths (tuples of field names below `L.a`) of the static mesh-derived arrays
(class (c)) present in `L`: layer ranges, edge weights, bottom depth, vertical
coordinate weights, and the stepper constants.
"""
layered_static_paths(L::OmegaLayered) = filter(p -> _haspath(L.a, p), LAYERED_STATIC_PATHS)

"""
    layered_param_paths(L::OmegaLayered) -> Tuple

Paths below `L.a` of the parameters and forcing fields (class (b)) present in
`L`; see [`layered_params`](@ref).
"""
layered_param_paths(L::OmegaLayered) = filter(p -> _haspath(L.a, p), LAYERED_PARAM_PATHS)

_pathkey(p) = Symbol(join(p, "_"))

"""
    layered_params(L::OmegaLayered) -> NamedTuple

The parameter and forcing arrays of the multilayer state (class (b)), keyed
by their path below `L.a` joined with `_` (e.g. `vmixParams`, `kpp_P`,
`meshScaling_del2`), plus `eos_coeffs` for a linear EOS. Applied to the shadow
`d_model.physics.layered` after [`ocn_run_loop_checkpointed!`](@ref) it gives
the gradient with respect to each parameter; in forward mode, seed a tangent
by setting an entry of it.
"""
function layered_params(L::OmegaLayered)
    ps = layered_param_paths(L)
    nt = NamedTuple{map(_pathkey, ps)}(map(p -> _getpath(L.a, p), ps))
    L.eos isa OmegaEos.LinearEos && (nt = merge(nt, (eos_coeffs=L.eos.coeffs,)))
    return nt
end

# Carry-over state (class (a)). The first stage of every stepper uses the
# auxiliary state that prepareNextStep (AuxiliaryState::computeAll and
# updateKPPFields) computed at the end of the previous step, so the carry-over
# state is that auxiliary state, the KPP mixing coefficients, the split-explicit
# barotropic pressure anomaly (`btrPANext`, copied to `btrPACur` at the start of
# a step) and the RK4 provisional state (its inactive layers are never written
# and are read as zeros). The scramble test of test/enzyme/test_Enzyme_checkpointed.jl
# found, per configuration, a subset of this list to be read before being
# overwritten (the union over the tested configurations is marked `*`); the
# rest of the auxiliary state is kept as well, so that configurations not yet
# tested cannot silently lose carry-over state.
const LAYERED_CARRY_PATHS = (
    # computeMomVertAux
    (:pInt,), (:pMid,), (:zInt,), (:zMid,), (:sshCell,), (:sv,), (:svDCt,), (:svDSa,),   # *pInt pMid zInt sv svDCt svDSa
    (:svDP,), (:bvf,), (:dmsv,), (:target,), (:mlIdx,), (:mlDepth,),                      # *dmsv
    # kinetic energy, edge thicknesses, vorticity/divergence/Laplacian, vertical velocities
    (:keCell,), (:meanHEdge,), (:fluxHEdge,), (:wMom,), (:wTr,), (:transVel,), (:provH,), # all *
    (:horz, :relVortV), (:horz, :normRelVortV), (:horz, :normPlanetVortV),                 # *relVortV
    (:horz, :normRelVortE), (:horz, :normPlanetVortE), (:horz, :velDivCell),               # all *
    (:horz, :del2Edge), (:horz, :del2DivCell), (:horz, :del2RelVortV),                     # *del2DivCell del2RelVortV
    # submesoscale eddy velocity
    (:gbI,), (:eddyVel,),
    # split-explicit barotropic pressure anomaly
    (:btrPANext,),                                                                          # *
    # KPP (updateKPPFields)
    (:kpp, :osbl), (:kpp, :osblIdx), (:kpp, :diff), (:kpp, :visc), (:kpp, :nonLocal),      # *osblIdx diff visc nonLocal
    # RungeKutta4 provisional state
    (:provis, :h), (:provis, :u), (:provis, :tr))                                          # *u

"""
    layered_carry_paths(L::OmegaLayered) -> Tuple

Paths below `L.a` of the carry-over state (class (a)) present in `L`: the
arrays a step may read before it overwrites them, so a checkpoint must hold
them besides `Prog` and `simTime` (see the comment on `LAYERED_CARRY_PATHS`).
"""
layered_carry_paths(L::OmegaLayered) = filter(p -> _haspath(L.a, p), LAYERED_CARRY_PATHS)

_setpath(nt::NamedTuple, p::Tuple{Symbol}, v) = merge(nt, NamedTuple{(p[1],)}((v,)))
_setpath(nt::NamedTuple, p::Tuple, v) =
    merge(nt, NamedTuple{(p[1],)}((_setpath(nt[p[1]], Base.tail(p), v),)))

"""
    layered_carry(L::OmegaLayered) -> NamedTuple

The carry-over arrays of [`layered_carry_paths`](@ref), keyed by their path
joined with `_`.
"""
function layered_carry(L::OmegaLayered)
    ps = layered_carry_paths(L)
    return NamedTuple{map(_pathkey, ps)}(map(p -> _getpath(L.a, p), ps))
end

"""
    layered_checkpoint_copy(L::OmegaLayered) -> OmegaLayered

`L` with fresh copies of its carry-over arrays and every other array shared.
"""
function layered_checkpoint_copy(L::OmegaLayered{O, A, E}) where {O, A, E}
    a = L.a
    for p in layered_carry_paths(L)
        a = _setpath(a, p, copy(_getpath(a, p)))
    end
    return OmegaLayered{O, A, E}(a, L.eos)
end

_checkpoint_physics(ph::NamedTuple) =
    haskey(ph, :layered) ? merge(ph, (layered=layered_checkpoint_copy(ph.layered),)) : ph

"""
    ocn_checkpoint_copy(model::OceanModel) -> OceanModel

The state a checkpoint of `model` must hold: a copy of `Prog`, `simTime` and, for
the Omega multilayer model, the carry-over arrays of [`layered_carry_paths`](@ref),
with the mesh, `Diag`, `Tend`, `dt`, `viscDel2`, the parameters and the scratch
arrays shared with `model`. A shallow-water model copies `Diag` and `Tend` as
well (its RK4 step reads `Diag.layerThicknessEdge` of the previous step; both
are small). Advancing the copy gives bitwise the same states as
advancing `model` from the same point (the scramble test in
test/enzyme/test_Enzyme_checkpointed.jl), while the scratch arrays of `model`
are overwritten. [`ocn_run_loop_checkpointed!`](@ref) stores these copies
(`snapshot = :state`) instead of deep copies of the whole model.
"""
function ocn_checkpoint_copy(m::OceanModel{TS}) where {TS}
    layered = haskey(m.physics, :layered)
    return OceanModel(TS, deepcopy(m.Prog), layered ? m.Diag : deepcopy(m.Diag),
                      layered ? m.Tend : deepcopy(m.Tend), m.Mesh, m.dt; viscDel2=m.viscDel2,
                      simTime=m.simTime === nothing ? nothing : copy(m.simTime),
                      physics=_checkpoint_physics(m.physics))
end

# ===========================================================================
# Shallow-water models from an Omega/Polaris configuration, and their controls
# ===========================================================================

"""
    ocn_build_model(config_fp; backend=KA.CPU(), viscDel2=nothing) -> (model, Setup)

An [`OceanModel`](@ref) for the configuration file `config_fp` (an Omega
`omega.yml` or an MPAS-style yaml), set up as the driver
(`src/driver/mpas_ocean.jl`) sets up a cold start: `ocn_init`, the time
integrator and the physics of the configuration, the multilayer initialisation
(`layered_init!`) or the split-explicit initialisation (`split_explicit_init!`),
and `simTime = 0`. Stepping `model` with [`ocn_step!`](@ref) gives the driver's
states. `viscDel2` is passed to the model (default: the mesh viscosity). The
input files are read relative to the current directory, as in the driver.
"""
function ocn_build_model(config_fp::AbstractString; backend=KernelAbstractions.CPU(),
                         viscDel2=nothing)
    Setup, Diag, Tend, Prog = ocn_init(config_fp; backend=backend)
    dt_seconds = Dates.value(Dates.Millisecond(Setup.timeManager.timeStep)) / 1000
    dt = KernelAbstractions.zeros(backend, Float64, 1)
    copyto!(dt, [dt_seconds])
    integrator = integrator_from_config(Setup.config, dt_seconds)
    physics = ocn_physics(Setup.config, Setup.mesh)
    layered = get(physics, :layered, nothing)
    if layered !== nothing
        layered_init!(layered, Prog, Setup.mesh, dt)
    elseif integrator <: SplitExplicitRK2
        split_explicit_init!(Prog, Setup.mesh)
    end
    simTime = KernelAbstractions.zeros(backend, Float64, 1)
    model = OceanModel(integrator, Prog, Diag, Tend, Setup.mesh, dt; viscDel2=viscDel2,
                       simTime=simTime, physics=physics)
    return model, Setup
end

const _NV = NormalVelocity
const _LT = LayerThickness

"""
    ocn_expose_controls(model::OceanModel; viscDel2=true, viscDel4=true,
                        windStress=true, manufactured=true) -> OceanModel

`model` (shallow-water path) with its mesh parameters replaced by separate
copies, so that reverse mode ([`ocn_run_loop_checkpointed!`](@ref)) accumulates
their gradients into the shadow's copies (the mesh itself is inactive). The
values are the same, so the forward run is bitwise unchanged. Exposed when
the term is used by the configuration:
- `viscDel2`: the Laplacian viscosity (`model.viscDel2`, a copy of
  `Edges.momentumDel2`; read as `viscDel2[1]`), also when the del2 term is off
  (ν₂ = 0: the gradient is the sensitivity to adding viscosity);
- `viscDel4`: `[ν₄, DivFactor]` (`Edges.momentumDel4`) when `Del4` is in `mixing`;
- `windStress`: `Forcing.windStressEdge` when `WindForcing` is in `forcings`;
- `manufactured`: the manufactured-solution constants `Forcing.manufactured`
  (`[H0, η0, kx, ky, ω, g, ν₂, ν₄]`, see `manufactured_params`) when the
  manufactured forcing is on.
The copies sit in `physics.controls`; [`ocn_controls`](@ref) returns them (of a
model, or of its shadow after an adjoint run: the gradients).
"""
function ocn_expose_controls(m::OceanModel{TS}; viscDel2::Bool=true, viscDel4::Bool=true,
                             windStress::Bool=true, manufactured::Bool=true) where {TS}
    ph = m.physics
    haskey(ph, :layered) && throw(ArgumentError(
        "ocn_expose_controls is for the shallow-water path; the multilayer parameters " *
        "are differentiable already (layered_params)"))
    E = m.Mesh.HorzMesh.Edges; F = m.Mesh.Forcing
    c = haskey(ph, :controls) ? ph.controls : (;)
    mixing = get(ph, :mixing, (_NV.Del2,))
    forcings = get(ph, :forcings, (_NV.WindForcing,))
    tforcings = get(ph, :thicknessForcings, ())
    viscDel4 && any(t -> t === _NV.Del4, mixing) && !haskey(c, :viscDel4) &&
        (c = merge(c, (viscDel4=copy(E.momentumDel4),)))
    windStress && any(t -> t === _NV.WindForcing, forcings) && !haskey(c, :windStress) &&
        (c = merge(c, (windStress=copy(F.windStressEdge),)))
    manufactured && !haskey(c, :manufactured) &&
        (any(t -> t === _NV.ManufacturedSolutionForcing, forcings) ||
         any(t -> t === _LT.ManufacturedThicknessForcing, tforcings)) &&
        (c = merge(c, (manufactured=copy(F.manufactured),)))
    ν2 = (viscDel2 && m.viscDel2 === nothing) ? copy(E.momentumDel2) : m.viscDel2
    ph2 = isempty(c) ? ph : merge(ph, (controls=c,))
    return OceanModel(TS, m.Prog, m.Diag, m.Tend, m.Mesh, m.dt; viscDel2=ν2,
                      simTime=m.simTime, physics=ph2)
end

"""
    ocn_controls(model::OceanModel) -> NamedTuple

The parameter controls of a shallow-water model exposed by
[`ocn_expose_controls`](@ref): `viscDel2` (if the model carries one) and the
arrays of `physics.controls`. Applied to the shadow after
[`ocn_run_loop_checkpointed!`](@ref), the gradients.
"""
function ocn_controls(m::OceanModel)
    c = get(m.physics, :controls, (;))
    return m.viscDel2 === nothing ? c : merge((viscDel2=m.viscDel2,), c)
end
