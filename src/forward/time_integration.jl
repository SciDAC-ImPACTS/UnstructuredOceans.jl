# define our parent abstract type
abstract type timeStepper end

"""
    ForwardEuler <: timeStepper

First-order explicit forward-Euler time integrator. Pass the type (not an
instance) to [`ocn_timestep`](@ref) to select this scheme, or select it by
configuration string via [`parse_integrator`](@ref) (`"ForwardEuler"`,
`"euler"`).
"""
abstract type ForwardEuler <: timeStepper end

"""
    RungeKutta4 <: timeStepper

Classical fourth-order explicit Runge–Kutta (RK4) time integrator. Pass the type
(not an instance) to [`ocn_timestep`](@ref) to select this scheme, or select it
by configuration string via [`parse_integrator`](@ref) (`"RungeKutta4"`,
`"RK4"`). This is the default integrator used in the verification studies.
"""
abstract type RungeKutta4  <: timeStepper end

"""
    ForwardBackward <: timeStepper

Omega's default "Forward-Backward" scheme (`ForwardBackwardStepper.cpp`): velocity
is advanced first from ``(u^n, h^n)``, then thickness from ``(u^{n+1}, h^n)``:
```math
u^{n+1} = u^n + \\Delta t\\, R_u(u^n, h^n),\\qquad
h^{n+1} = h^n + \\Delta t\\, R_h(u^{n+1}, h^n).
```
As in Omega, time-dependent velocity forcing is evaluated at ``t^{n+1}`` and
thickness forcing at ``t^n``.
"""
abstract type ForwardBackward <: timeStepper end

"""
    UnsplitRK2{N} <: timeStepper

Omega's "UnsplitRK2" (`SplitExplicitRK2Stepper` with no barotropic splitting):
an `N`-iteration (`TimeIntegration.ModeSplitShare.NTimeStepIteration`, default 2)
predictor-corrector. Each iteration sets
```math
u^* = u^n + \\tfrac{\\Delta t}{2} R_u(u^*, h^*),
```
then evaluates ``R_h(u^*, h^*)`` and sets ``h^* = h^n + \\tfrac{\\Delta t}{2}R_h``
(``h^n + \\Delta t R_h`` on the last iteration, which also extrapolates
``u^{n+1} = 2u^* - u^n``). Momentum forcing is sampled at ``t^n`` on the first
iteration and ``t^{n+1/2}`` after; thickness forcing at ``t^{n+1/2}``. Use it with
the split Coriolis form ([`vectorInvariantSplit`](@ref)), as Omega does.
"""
abstract type UnsplitRK2{N} <: timeStepper end

"""
    SplitExplicitRK2{NIter, NBtr, NCor} <: timeStepper

Omega's split-explicit RK2 stepper (`SplitExplicitRK2Stepper.cpp` with the
predictor-corrector barotropic subcycle of `SplitExplicitBarotropicPCStepper.cpp`).
Type parameters (compile-time, so the step stays AD-friendly):

- `NIter` — `ModeSplitShare.NTimeStepIteration` (default 2),
- `NBtr`  — barotropic subcycles per baroclinic step, `ceil(TimeStep/BtrTimeStep)`
  (Omega `NBtrSubcycles`); the subcycle actually runs `2NBtr` substeps of
  `dt/NBtr`, i.e. over ``[t^n, t^n + 2\\Delta t]``, and averages them,
- `NCor`  — `ModeSplitShare.NBclCoriolisIteration` (default 2).

Each of the `NIter` iterations: (1) baroclinic velocity to the stage midpoint from
the momentum tendency without pressure gradient and without the linear Coriolis
term, iterating Coriolis on the baroclinic velocity `NCor` times and removing the
column mean as barotropic forcing; (2) forward-backward predictor-corrector
subcycle of the barotropic velocity / SSH with that forcing, accumulating the
time-mean barotropic velocity and transport; (3) thickness advanced with the
time-mean barotropic transport (half a step, or a full step on the last
iteration, when the baroclinic velocity is also extrapolated to ``t^{n+1}``).
The barotropic velocity is carried in `Prog.normalBarotropicVelocity`; initialize
it with [`split_explicit_init!`](@ref).
"""
abstract type SplitExplicitRK2{NIter, NBtr, NCor} <: timeStepper end

"""
    parse_integrator(name; n_iterations=2, n_btr_subcycles=nothing,
                     n_bcl_coriolis_iterations=2) -> timeStepper type

Map a `config_time_integrator` string to its timeStepper type, tolerating common
spellings (e.g. "RK4" for RungeKutta4, "Forward-Euler" for ForwardEuler).
`SplitExplicitRK2` needs `n_btr_subcycles` (see [`split_explicit_subcycles`](@ref)).
"""
function parse_integrator(name::AbstractString; n_iterations::Integer=2,
                          n_btr_subcycles=nothing, n_bcl_coriolis_iterations::Integer=2)
    key = lowercase(replace(name, "-" => "", "_" => "", " " => ""))
    if key in ("rungekutta4", "rk4")
        return RungeKutta4
    elseif key in ("forwardeuler", "euler", "fe")
        return ForwardEuler
    elseif key in ("forwardbackward", "fb")
        return ForwardBackward
    elseif key == "unsplitrk2"
        return UnsplitRK2{Int(n_iterations)}
    elseif key in ("splitexplicitrk2", "splitexplicit")
        n_btr_subcycles === nothing && throw(ArgumentError(
            "SplitExplicitRK2 needs the number of barotropic subcycles (BtrTimeStep)"))
        n_iterations >= 1 || throw(ArgumentError("NTimeStepIteration must be greater than zero"))
        n_bcl_coriolis_iterations >= 1 ||
            throw(ArgumentError("NBclCoriolisIteration must be greater than zero"))
        n_btr_subcycles >= 1 || throw(ArgumentError("invalid barotropic subcycle count"))
        return SplitExplicitRK2{Int(n_iterations), Int(n_btr_subcycles),
                                Int(n_bcl_coriolis_iterations)}
    else
        throw(ArgumentError(
            "Unknown config_time_integrator \"$name\"; expected \"RungeKutta4\" (\"RK4\"), " *
            "\"Forward-Backward\", \"ForwardEuler\", \"UnsplitRK2\" or \"SplitExplicitRK2\"."))
    end
end

"""
    split_explicit_subcycles(dt_seconds, btr_dt_seconds) -> Int

Omega `SplitExplicitInit::computeSubcycleCount`: `max(1, ceil(dt/btr_dt))`, with
`0 < btr_dt < dt` required.
"""
function split_explicit_subcycles(dt::Real, btr_dt::Real)
    btr_dt > 0 || throw(ArgumentError("BtrTimeStep must be greater than zero"))
    btr_dt < dt || throw(ArgumentError(
        "BtrTimeStep ($btr_dt s) must be smaller than the baroclinic TimeStep ($dt s) " *
        "so that the barotropic mode is subcycled"))
    return max(1, ceil(Int, dt / btr_dt))
end

"""
    integrator_from_config(Config, dt_seconds) -> timeStepper type

Build the time integrator from the run configuration: `config_time_integrator`
plus, for Omega configs, `TimeIntegration.ModeSplitShare` (`NTimeStepIteration`,
`NBclCoriolisIteration`, `BtrTimeStep`).
"""
function integrator_from_config(Config, dt_seconds::Real)
    ti = config_get(Config.namelist, "time_integration")
    name = config_get(ti, "config_time_integrator")
    O = get(Config.namelist.dict, "omega", Dict())
    MS = get(get(O, "TimeIntegration", Dict()), "ModeSplitShare", Dict())
    niter = Int(get(MS, "NTimeStepIteration", 2))
    ncor  = Int(get(MS, "NBclCoriolisIteration", 2))
    key = lowercase(replace(string(name), "-" => "", "_" => "", " " => ""))
    nsub = nothing
    if key in ("splitexplicitrk2", "splitexplicit")
        btr = get(ti.dict, "config_btr_dt_seconds", nothing)
        if btr === nothing && config_has(Config.namelist, "split_explicit_ts")
            btr = _interval_seconds(config_get(config_get(Config.namelist, "split_explicit_ts"),
                                               "config_btr_dt"))
        end
        btr === nothing && error("SplitExplicitRK2 needs TimeIntegration.ModeSplitShare.BtrTimeStep")
        dts = Float64(get(ti.dict, "config_dt_seconds", dt_seconds))
        nsub = split_explicit_subcycles(dts, Float64(btr))
    end
    return parse_integrator(string(name); n_iterations=niter, n_btr_subcycles=nsub,
                            n_bcl_coriolis_iterations=ncor)
end

_interval_seconds(x::Real) = Float64(x)
_interval_seconds(x::Dates.Period) = Dates.value(Dates.Millisecond(x)) / 1000
_interval_seconds(x::Dates.Time) = Dates.value(x) / 1e9
_interval_seconds(x::AbstractString) = omega_interval_seconds(x)

using GPUArraysCore: @allowscalar
using KernelAbstractions

function advance_time_levels!(Prog::PrognosticVars; nthreads=DEFAULT_NTHREADS)
    backend = KernelAbstractions.get_backend(first(Prog.ssh))

    kernel2d! = advance_2d_array(backend, nthreads)
    kernel3d! = advance_3d_array(backend, nthreads)
    
    for field_name in propertynames(Prog)
         
        ndim = ndims(getproperty(Prog, field_name)[1])

        field = getproperty(Prog, field_name)
        
        if length(field) > 2 error("nTimeLevels must be <= 2") end

        # Here: set first entry of Vector{Array} equal to second

        # some short hand for this would be nice
        if ndim == 3
            # tracers (nTracers, nVertLevels, nCells): linear copy; empty if no tracers
            n = length(field[1])
            n > 0 && ka_launch!(kernel2d!, field[1], field[2], n, ndrange=n)
        elseif ndim == 1
            #field[:,end-1] .= field[:,end]
            #@show size(field), size(field)[1]
            ka_launch!(kernel2d!, field[1], field[2], size(field[1])[1], ndrange=size(field[1])[1])
        else
            #field[:,:,end-1] .= field[:,:,end]
            # 2-D launch over (ncols, nVertLevels) so every level is advanced.
            nlevels = size(field[1])[1]
            ncols   = size(field[1])[2]
            ka_launch!(kernel3d!, field[1], field[2], ncols, ndrange=(ncols, nlevels))
        end

        setproperty!(Prog, field_name, field)
    end 
end

@kernel function advance_2d_array(fieldPrev, fieldNext, arrayLength)
    j = @index(Global, Linear)
    if j < arrayLength + 1
        @inbounds fieldPrev[j] = fieldNext[j]
    end
    @synchronize()
end

@kernel function advance_3d_array(fieldPrev, fieldNext, arrayLength)
    j, k = @index(Global, NTuple)
    if j < arrayLength + 1
        @inbounds fieldPrev[k, j] = fieldNext[k, j]
    end
    @synchronize()
end

"""
    ocn_timestep(dt, Prog, Diag, Tend, Mesh, integrator;
                 viscDel2=nothing,
                 nthreads=DEFAULT_NTHREADS)

Advance the prognostic state `Prog` in place by one step of size `dt`, using the
time integrator type `integrator` ([`RungeKutta4`](@ref) or
[`ForwardEuler`](@ref), passed as a type).

Each step recomputes diagnostics with `diagnostic_compute!`, evaluates the
normal-velocity and layer-thickness tendencies, and updates the state via
KernelAbstractions kernels. `dt` is a length-1 device array of seconds; keeping
it on-device (rather than a host `Float64`) is what lets the update kernels be
differentiated by Enzyme. `viscDel2` is the Laplacian viscosity as a length-1
device array; `nothing` (the default) uses the value stored on the mesh edges
(`Mesh.HorzMesh.Edges.momentumDel2`), read where the mixing kernel is launched.
Threading a separate array explicitly enables AD with respect to viscosity.
`controls` does the same for the other mesh parameters of the shallow-water
terms (a NamedTuple with keys `viscDel4`, `windStress`, `manufactured`, or
`nothing`; see [`control_array`](@ref) and [`ocn_expose_controls`](@ref)).
`nthreads` sets the kernel workgroup size. Returns `nothing`.
"""
function ocn_timestep(dt,
                      Prog::PrognosticVars,
                      Diag::DiagnosticVars,
                      Tend::TendencyVars,
                      Mesh::Mesh,
                      ::Type{RungeKutta4};
                      coriolis=UnstructuredOceans.NormalVelocity.linearCoriolis,
                      forcings=(UnstructuredOceans.NormalVelocity.WindForcing,),
                      thicknessForcings=(),
                      mixing=(UnstructuredOceans.NormalVelocity.Del2,),
                      pressureGradient=UnstructuredOceans.NormalVelocity.sshGradient,
                      thicknessFlux::Val=Val(true),
                      tracerHorzAdv=nothing,
                      tracerVertAdv=UnstructuredOceans.TracerTendency.NoVertTracerAdv,
                      fctDeriv::Val=Val(nothing),
                      prescribeVelocity=PrescribeNone,
                      viscDel2=nothing,
                      controls=nothing,
                      simTime=nothing,
                      layered=nothing,
                      nthreads=DEFAULT_NTHREADS)
    # Omega multilayer dynamics (forward/omega_layered_unsplit.jl)
    layered === nothing ||
        return layered_step!(layered, dt, Prog, Diag, Tend, Mesh, RungeKutta4;
                             viscDel2=viscDel2, simTime=simTime, nthreads=nthreads)
    backend = KernelAbstractions.get_backend(Prog.ssh[end])

    advance_time_levels!(Prog; nthreads=nthreads)

    # RK4 substep fractions of dt (a) and accumulation weights (b). These are pure
    # HOST Float64 constants; `dt` stays a device array so the update kernels read
    # dt[1] on-device — mirroring forward_euler_step!. Building host coefficient
    # arrays out of the device `dt` instead (e.g. a = [dt/2, dt/2, dt]) and using
    # them in fused broadcasts forces a host↔device copy (cuMemcpyHtoDAsync) that
    # Enzyme's reverse mode cannot differentiate ("unsupported gc-transition tag").
    a = (0.5, 0.5, 1.0)
    b = (1.0/6.0, 1.0/3.0, 1.0/3.0, 1.0/6.0)
    c = (0.0, 0.5, 0.5, 1.0)   # stage times t_n + c*dt (for time-dependent forcing)
    # Omega RungeKutta4Stepper: RKProj (projection interval of the vertical
    # transport velocity's ALE term) and the stage time at which the velocity
    # is prescribed
    proj = (0.5, 0.5, 1.0, 1.0)
    # Omega develop (#715, 0e560b5d30): the provisional state of stage s is
    # prescribed at the stage time t^n + RKC[s] dt (e17561c accumulated
    # ForcingStageTime += RKA[s] dt, i.e. t^n + dt/2, t^n + dt, t^n + 2 dt)
    cPrescribe = c
    stageTime = simTime === nothing ? nothing : similar(simTime)
    withTracers = tracerHorzAdv !== nothing

    # After advance_time_levels!, both [end-1] and [end] hold y_n.
    # [end-1] is the read-only current state; [end] is scratch for substeps.
    normalVelocityCurr   = Prog.normalVelocity[end-1]   # Matrix (nVertLevels × nEdges)
    layerThicknessCurr   = Prog.layerThickness[end-1]   # Matrix (nVertLevels × nCells)

    @unpack ssh, normalVelocity, layerThickness, tracers = Prog

    nEdges      = Mesh.HorzMesh.Edges.nEdges
    nCells      = Mesh.HorzMesh.PrimaryCells.nCells
    nVertLevels = Mesh.VertMesh.nVertLevels
    ssh_length  = length(ssh[end])

    substep!    = rk4_substep!(backend, nthreads)
    accumulate! = rk4_accumulate!(backend, nthreads)
    copy!       = rk4_copy!(backend, nthreads)
    ssh_kernel! = update_sea_surface_height!(backend, nthreads)

    # Omega prescribeState(State, Cur, State, Cur, t^n) at the first stage: the
    # current velocity itself is reset (both time levels alias the stage-1 state)
    prescribe_velocity!(normalVelocityCurr, Mesh, simTime, dt, Val(cPrescribe[1]),
                        prescribeVelocity; nthreads=nthreads)
    prescribe_velocity!(normalVelocity[end], Mesh, simTime, dt, Val(cPrescribe[1]),
                        prescribeVelocity; nthreads=nthreads)

    # Accumulators start at y_n; each stage adds b[k]*dt*k_i so the final value is
    # y_{n+1} = y_n + dt/6*(k1 + 2k2 + 2k3 + k4). Kept as their own device arrays so
    # the substep scratch in normalVelocity[end] doesn't clobber them. Filled with a
    # device kernel (not Base.copy) because Enzyme reverse-mode lowers the generic
    # copyto! through a host staging buffer (cuMemcpyHtoDAsync), which it then cannot
    # differentiate (unsupported gc-transition tag).
    normalVelocityNew   = similar(normalVelocityCurr)
    layerThicknessNew   = similar(layerThicknessCurr)
    copy!(normalVelocityNew, normalVelocityCurr, nEdges, ndrange=(nEdges, nVertLevels))
    copy!(layerThicknessNew, layerThicknessCurr, nCells, ndrange=(nCells, nVertLevels))

    # tracers: Omega weightTracers / updateTracersByTend / accumulateTracersUpdate /
    # finalizeTracersUpdate. The accumulator holds h φ.
    if withTracers
        tracersCurr = tracers[end-1]
        nTr = size(tracersCurr, 1)
        tracersNew = similar(tracersCurr)
        weight! = tracer_weight!(backend, nthreads)
        trsub!  = tracer_substep!(backend, nthreads)
        tracc!  = tracer_accumulate!(backend, nthreads)
        weight!(tracersNew, tracersCurr, layerThicknessCurr, Val(nTr), ndrange=(nCells, nVertLevels))
    end

    diagnostic_compute!(Mesh, Diag, Prog; nthreads=nthreads)

    for RK_step in 1:4
        set_stage_time!(stageTime, simTime, dt, Val(c[RK_step]), backend)
        compute_normal_velocity_tendency!(Tend, Prog, Diag, Mesh; coriolis=coriolis, forcings=forcings, mixing=mixing, viscDel2=viscDel2, controls=controls, stageTime=stageTime, pressureGradient=pressureGradient, nthreads=nthreads)
        compute_layer_thickness_tendency!(Tend, Prog, Diag, Mesh; thicknessForcings=thicknessForcings, stageTime=stageTime, controls=controls, thicknessFlux=thicknessFlux, nthreads=nthreads)
        if withTracers
            compute_tracer_tendency!(Tend, Prog, Diag, Mesh, dt; horizontal=tracerHorzAdv,
                                     vertical=tracerVertAdv, projDt=Val(proj[RK_step]),
                                     fctDeriv=fctDeriv, nthreads=nthreads)
        end

        @unpack tendNormalVelocity, tendLayerThickness = Tend

        if RK_step < 4
            substep!(normalVelocity[end], normalVelocityCurr, tendNormalVelocity, dt, nEdges, Val(a[RK_step]), ndrange=(nEdges, nVertLevels))
            substep!(layerThickness[end], layerThicknessCurr, tendLayerThickness, dt, nCells, Val(a[RK_step]), ndrange=(nCells, nVertLevels))
            prescribe_velocity!(normalVelocity[end], Mesh, simTime, dt, Val(cPrescribe[RK_step+1]),
                                prescribeVelocity; nthreads=nthreads)
            if withTracers
                trsub!(tracers[end], tracersCurr, layerThicknessCurr, layerThickness[end],
                       Tend.tendTracers, dt, Val(a[RK_step]), Val(nTr),
                       ndrange=(nCells, nVertLevels))
            end
            ssh_kernel!(ssh[end], layerThickness[end], Mesh.VertMesh.restingThicknessSum, ssh_length, nVertLevels, ndrange=ssh_length)
            diagnostic_compute!(Mesh, Diag, Prog; nthreads=nthreads)
        end

        accumulate!(normalVelocityNew, tendNormalVelocity, dt, nEdges, Val(b[RK_step]), ndrange=(nEdges, nVertLevels))
        accumulate!(layerThicknessNew, tendLayerThickness, dt, nCells, Val(b[RK_step]), ndrange=(nCells, nVertLevels))
        if withTracers
            tracc!(tracersNew, Tend.tendTracers, dt, Val(b[RK_step]), Val(nTr),
                   ndrange=(nCells, nVertLevels))
        end
    end

    copy!(normalVelocity[end], normalVelocityNew, nEdges, ndrange=(nEdges, nVertLevels))
    copy!(layerThickness[end], layerThicknessNew, nCells, ndrange=(nCells, nVertLevels))
    if withTracers
        tracer_finalize!(backend, nthreads)(tracers[end], tracersNew, layerThickness[end],
                                            Val(nTr), ndrange=(nCells, nVertLevels))
    end
    ssh_kernel!(ssh[end], layerThickness[end], Mesh.VertMesh.restingThicknessSum, ssh_length, nVertLevels, ndrange=ssh_length)

    @pack! Prog = ssh, normalVelocity, layerThickness, tracers

    advance_sim_time!(simTime, dt, backend)
    # Omega RungeKutta4Stepper::doStep ends with prepareNextStep, which prescribes
    # the state at the new time t^{n+1} before the auxiliary state is recomputed
    # (and before the step is written out). Without this the stored velocity is the
    # one prescribed at t^n (all momentum tendencies are off), so a history record
    # lags Omega's by one step. Transport is unchanged: the next step prescribes
    # the same t^{n+1} velocity again at its first stage.
    prescribe_velocity!(normalVelocity[end], Mesh, simTime, dt, Val(cPrescribe[1]),
                        prescribeVelocity; nthreads=nthreads)
    diagnostic_compute!(Mesh, Diag, Prog; nthreads=nthreads)
end

# Omega TimeStepper::weightTracers: acc = φ h
@kernel function tracer_weight!(acc, tr, h, ::Val{NT}) where {NT}
    j, k = @index(Global, NTuple)
    @inbounds for l in 1:NT
        acc[l, k, j] = tr[l, k, j] * h[k, j]
    end
end

# Omega TimeStepper::updateTracersByTend: φ* = (φ^n h^n + A dt R) / h*
@kernel function tracer_substep!(out, tr, h0, h1, tend, dt,
                                 ::Val{A}, ::Val{NT}) where {A, NT}
    j, k = @index(Global, NTuple)
    @inbounds for l in 1:NT
        out[l, k, j] = (tr[l, k, j] * h0[k, j] + A * dt[1] * tend[l, k, j]) / h1[k, j]
    end
end

# Omega TimeStepper::accumulateTracersUpdate
@kernel function tracer_accumulate!(acc, tend, dt, ::Val{B}, ::Val{NT}) where {B, NT}
    j, k = @index(Global, NTuple)
    @inbounds for l in 1:NT
        acc[l, k, j] = acc[l, k, j] + B * dt[1] * tend[l, k, j]
    end
end

# Omega TimeStepper::finalizeTracersUpdate: φ^{n+1} = acc / h^{n+1}
@kernel function tracer_finalize!(out, acc, h, ::Val{NT}) where {NT}
    j, k = @index(Global, NTuple)
    @inbounds for l in 1:NT
        out[l, k, j] = acc[l, k, j] / h[k, j]
    end
end

# Model time (seconds since the run start) lives in a 1-element device array so
# time-dependent forcing reads it on-device; these helpers are no-ops without it.
set_stage_time!(::Nothing, simTime, dt, ::Val, backend) = nothing
function set_stage_time!(stageTime, simTime, dt, ::Val{C}, backend) where {C}
    ka_launch!(stage_time_kernel!(backend, 1), stageTime, simTime, dt, Val(C), ndrange=1)
    return nothing
end
advance_sim_time!(::Nothing, dt, backend) = nothing
function advance_sim_time!(simTime, dt, backend)
    ka_launch!(stage_time_kernel!(backend, 1), simTime, simTime, dt, Val(1.0), ndrange=1)
    return nothing
end
@kernel function stage_time_kernel!(out, t, dt, ::Val{C}) where {C}
    i = @index(Global, Linear)
    if i == 1
        @inbounds out[1] = t[1] + C * dt[1]
    end
end

# RK4 substep: out[k,j] = base[k,j] + A*dt[1]*tend[k,j]. The stage fraction `A` is a
# COMPILE-TIME constant carried as a `Val` type parameter, not a runtime scalar arg:
# Enzyme's KernelAbstractions reverse rule rejects active Float64 kernel arguments
# ("Active kernel arguments not supported on GPU"), so — like forward_euler_step! —
# the only numeric runtime arg is `dt`, a length-1 device array read on-device.
# 2-D launch over (ncols, nVertLevels) so every vertical level is updated.
@kernel function rk4_substep!(out, base, tend, dt, arrayLength, ::Val{A}) where {A}
    j, k = @index(Global, NTuple)
    if j < arrayLength + 1
        @inbounds out[k, j] = base[k, j] + A * dt[1] * tend[k, j]
    end
    @synchronize()
end

# RK4 accumulation: acc[k,j] += B*dt[1]*tend[k,j]; weight `B` is a compile-time Val.
@kernel function rk4_accumulate!(acc, tend, dt, arrayLength, ::Val{B}) where {B}
    j, k = @index(Global, NTuple)
    if j < arrayLength + 1
        @inbounds acc[k, j] = acc[k, j] + B * dt[1] * tend[k, j]
    end
    @synchronize()
end

# Copy of the accumulated y_{n+1} back into the [end] time level: dst[k,j] = src[k,j].
@kernel function rk4_copy!(dst, src, arrayLength)
    j, k = @index(Global, NTuple)
    if j < arrayLength + 1
        @inbounds dst[k, j] = src[k, j]
    end
    @synchronize()
end

function ocn_timestep(timestep,
                      Prog::PrognosticVars,
                      Diag::DiagnosticVars,
                      Tend::TendencyVars,
                      Mesh::Mesh,
                      ::Type{ForwardEuler};
                      coriolis=UnstructuredOceans.NormalVelocity.linearCoriolis,
                      forcings=(UnstructuredOceans.NormalVelocity.WindForcing,),
                      thicknessForcings=(),
                      mixing=(UnstructuredOceans.NormalVelocity.Del2,),
                      pressureGradient=UnstructuredOceans.NormalVelocity.sshGradient,
                      thicknessFlux::Val=Val(true),
                      viscDel2=nothing,
                      controls=nothing,
                      simTime=nothing,
                      nthreads=DEFAULT_NTHREADS)
    backend = KernelAbstractions.get_backend(Prog.ssh[end])

    # advance the timelevels within the state strcut
    advance_time_levels!(Prog; nthreads=nthreads)

    # unpack the state variable arrays
    @unpack ssh, normalVelocity, layerThickness = Prog

    # compute the diagnostics
    diagnostic_compute!(Mesh, Diag, Prog; nthreads=nthreads)

    # compute normalVelocity tenedency
    compute_normal_velocity_tendency!(Tend, Prog, Diag, Mesh; coriolis=coriolis, forcings=forcings, mixing=mixing, viscDel2=viscDel2, controls=controls, stageTime=simTime, pressureGradient=pressureGradient, nthreads=nthreads)

    # compute layerThickness tendency
    compute_layer_thickness_tendency!(Tend, Prog, Diag, Mesh; thicknessForcings=thicknessForcings, stageTime=simTime, controls=controls, thicknessFlux=thicknessFlux, nthreads=nthreads)

    # update the state variables by the tendencies
    nEdges      = Mesh.HorzMesh.Edges.nEdges
    nCells      = Mesh.HorzMesh.PrimaryCells.nCells
    nVertLevels = Mesh.VertMesh.nVertLevels

    tendKernel! = forward_euler_step!(backend, nthreads)

    tendKernel!(normalVelocity[end], Tend.tendNormalVelocity, timestep, nEdges, ndrange=(nEdges, nVertLevels))
    tendKernel!(layerThickness[end], Tend.tendLayerThickness, timestep, nCells, ndrange=(nCells, nVertLevels))

    ssh_length = size(ssh[end])[1]

    kernel! = update_sea_surface_height!(backend, nthreads)
    kernel!(ssh[end], Prog.layerThickness[end], Mesh.VertMesh.restingThicknessSum, ssh_length, nVertLevels, ndrange=ssh_length)
    
    @pack! Prog = ssh, normalVelocity, layerThickness
    advance_sim_time!(simTime, timestep, backend)
end

# Forward Euler step. 2-D launch over (ncols, nVertLevels) so every level updates.
@kernel function forward_euler_step!(var, tendVar, dt, arrayLength)
    j, k = @index(Global, NTuple)
    if j < arrayLength + 1
        @inbounds var[k,j] = var[k,j] + dt[1] * tendVar[k, j]
    end
    @synchronize()
end


# SSH is the column integral of layer thickness minus the resting column height:
# ssh[j] = Σ_k layerThickness[k,j] - restingThicknessSum[j]. Launched 1-D over cells
# (each thread sums its own column). The nVertLevels loop is a plain sequential sum,
# not a parallel dimension, so this stays a single write per cell (Enzyme-friendly).
# For nVertLevels == 1 the sum is layerThickness[1,j], identical to before.
@kernel function update_sea_surface_height!(ssh, layerThickness, restingThicknessSum, arrayLength, nVertLevels)

    j = @index(Global, Linear)
    if j < arrayLength + 1
        acc = 0.0
        @inbounds for k in 1:nVertLevels
            acc += layerThickness[k, j]
        end
        @inbounds ssh[j] = acc - restingThicknessSum[j]
    end
    @synchronize()
end
function ocn_timestep(timestep,
                      Prog::PrognosticVars,
                      Diag::DiagnosticVars,
                      Tend::TendencyVars,
                      Mesh::Mesh,
                      ::Type{ForwardBackward};
                      coriolis=UnstructuredOceans.NormalVelocity.linearCoriolis,
                      forcings=(UnstructuredOceans.NormalVelocity.WindForcing,),
                      thicknessForcings=(),
                      mixing=(UnstructuredOceans.NormalVelocity.Del2,),
                      pressureGradient=UnstructuredOceans.NormalVelocity.sshGradient,
                      thicknessFlux::Val=Val(true),
                      viscDel2=nothing,
                      controls=nothing,
                      simTime=nothing,
                      layered=nothing,
                      nthreads=DEFAULT_NTHREADS)
    # Omega multilayer dynamics (forward/omega_layered_unsplit.jl)
    layered === nothing ||
        return layered_step!(layered, timestep, Prog, Diag, Tend, Mesh, ForwardBackward;
                             viscDel2=viscDel2, simTime=simTime, nthreads=nthreads)
    backend = KernelAbstractions.get_backend(Prog.ssh[end])
    advance_time_levels!(Prog; nthreads=nthreads)
    @unpack ssh, normalVelocity, layerThickness = Prog
    nEdges      = Mesh.HorzMesh.Edges.nEdges
    nCells      = Mesh.HorzMesh.PrimaryCells.nCells
    nVertLevels = Mesh.VertMesh.nVertLevels
    step! = forward_euler_step!(backend, nthreads)
    stageTime = simTime === nothing ? nothing : similar(simTime)

    # velocity: u^{n+1} = u^n + dt R_u(u^n, h^n), forcing at t^{n+1}
    diagnostic_compute!(Mesh, Diag, Prog; nthreads=nthreads)
    set_stage_time!(stageTime, simTime, timestep, Val(1.0), backend)
    compute_normal_velocity_tendency!(Tend, Prog, Diag, Mesh; coriolis=coriolis,
        forcings=forcings, mixing=mixing, viscDel2=viscDel2, controls=controls, stageTime=stageTime,
        pressureGradient=pressureGradient, nthreads=nthreads)
    step!(normalVelocity[end], Tend.tendNormalVelocity, timestep, nEdges,
          ndrange=(nEdges, nVertLevels))

    # thickness: h^{n+1} = h^n + dt R_h(u^{n+1}, h^n), forcing at t^n
    diagnostic_compute!(Mesh, Diag, Prog; nthreads=nthreads)
    set_stage_time!(stageTime, simTime, timestep, Val(0.0), backend)
    compute_layer_thickness_tendency!(Tend, Prog, Diag, Mesh;
        thicknessForcings=thicknessForcings, stageTime=stageTime, controls=controls, thicknessFlux=thicknessFlux,
        nthreads=nthreads)
    step!(layerThickness[end], Tend.tendLayerThickness, timestep, nCells,
          ndrange=(nCells, nVertLevels))

    ssh_length = length(ssh[end])
    update_sea_surface_height!(backend, nthreads)(ssh[end], layerThickness[end],
        Mesh.VertMesh.restingThicknessSum, ssh_length, nVertLevels, ndrange=ssh_length)
    @pack! Prog = ssh, normalVelocity, layerThickness
    diagnostic_compute!(Mesh, Diag, Prog; nthreads=nthreads)
    advance_sim_time!(simTime, timestep, backend)
end

function ocn_timestep(timestep,
                      Prog::PrognosticVars,
                      Diag::DiagnosticVars,
                      Tend::TendencyVars,
                      Mesh::Mesh,
                      ::Type{UnsplitRK2{N}};
                      coriolis=UnstructuredOceans.NormalVelocity.vectorInvariantSplit,
                      forcings=(UnstructuredOceans.NormalVelocity.WindForcing,),
                      thicknessForcings=(),
                      mixing=(UnstructuredOceans.NormalVelocity.Del2,),
                      pressureGradient=UnstructuredOceans.NormalVelocity.sshGradient,
                      thicknessFlux::Val=Val(true),
                      viscDel2=nothing,
                      controls=nothing,
                      simTime=nothing,
                      nthreads=DEFAULT_NTHREADS) where {N}
    backend = KernelAbstractions.get_backend(Prog.ssh[end])
    advance_time_levels!(Prog; nthreads=nthreads)
    @unpack ssh, normalVelocity, layerThickness = Prog
    uN = normalVelocity[end-1]; hN = layerThickness[end-1]   # read-only u^n, h^n
    uS = normalVelocity[end];   hS = layerThickness[end]     # iterate u*, h*
    nEdges      = Mesh.HorzMesh.Edges.nEdges
    nCells      = Mesh.HorzMesh.PrimaryCells.nCells
    nVertLevels = Mesh.VertMesh.nVertLevels
    ssh_length  = length(ssh[end])
    substep!    = rk4_substep!(backend, nthreads)
    extrap!     = unsplit_extrapolate!(backend, nthreads)
    ssh_kernel! = update_sea_surface_height!(backend, nthreads)
    stageTime   = simTime === nothing ? nothing : similar(simTime)

    for iter in 1:N
        final = iter == N
        # momentum at (u*, h*): u* = u^n + dt/2 R_u
        diagnostic_compute!(Mesh, Diag, Prog; nthreads=nthreads)
        set_stage_time!(stageTime, simTime, timestep, Val(iter == 1 ? 0.0 : 0.5), backend)
        compute_normal_velocity_tendency!(Tend, Prog, Diag, Mesh; coriolis=coriolis,
            forcings=forcings, mixing=mixing, viscDel2=viscDel2, controls=controls, stageTime=stageTime,
            pressureGradient=pressureGradient, nthreads=nthreads)
        substep!(uS, uN, Tend.tendNormalVelocity, timestep, nEdges, Val(0.5),
                 ndrange=(nEdges, nVertLevels))

        # thickness at (u*, h*), forcing at t^{n+1/2}
        diagnostic_compute!(Mesh, Diag, Prog; nthreads=nthreads)
        set_stage_time!(stageTime, simTime, timestep, Val(0.5), backend)
        compute_layer_thickness_tendency!(Tend, Prog, Diag, Mesh;
            thicknessForcings=thicknessForcings, stageTime=stageTime, controls=controls, thicknessFlux=thicknessFlux,
        nthreads=nthreads)
        substep!(hS, hN, Tend.tendLayerThickness, timestep, nCells, Val(final ? 1.0 : 0.5),
                 ndrange=(nCells, nVertLevels))
        if final
            extrap!(uS, uN, nEdges, ndrange=(nEdges, nVertLevels))   # u^{n+1} = 2u* - u^n
        end
        ssh_kernel!(ssh[end], hS, Mesh.VertMesh.restingThicknessSum, ssh_length,
                    nVertLevels, ndrange=ssh_length)
    end
    @pack! Prog = ssh, normalVelocity, layerThickness
    diagnostic_compute!(Mesh, Diag, Prog; nthreads=nthreads)
    advance_sim_time!(simTime, timestep, backend)
end

@kernel function unsplit_extrapolate!(uS, uN, arrayLength)
    j, k = @index(Global, NTuple)
    if j < arrayLength + 1
        @inbounds uS[k, j] = 2.0 * uS[k, j] - uN[k, j]
    end
end

# ---------------------------------------------------------------------------
# Split-explicit RK2 (Omega SplitExplicitRK2Stepper + SplitExplicitBarotropicPCStepper)
# ---------------------------------------------------------------------------
#
# Port notes (Omega -> Julia):
# - Omega's time levels CurLevel/NextLevel are Prog.*[end-1] / Prog.*[end] after
#   advance_time_levels! (which also performs initializeNextState's deep copies).
# - The barotropic pressure anomaly is carried in SSH units: Omega's
#   BtrPressAnomaly = RhoSw*g*(Σh - H) is reset from the thickness after every
#   iteration (finalizeTimeStepIterationState), i.e. it equals RhoSw*g*ssh, and
#   DepthMeanSpecVol*∇BtrPressAnomaly = g∇ssh for a constant density equal to
#   RhoSw. So BtrPressAnomalyCur ≡ ssh[end-1] and BtrPressAnomalyNext ≡ ssh[end].
# - Only SplitFactor = 1 (SplitExplicitRK2) is implemented here; UnsplitRK2
#   (SplitFactor = 0) is the separate `UnsplitRK2{N}` method above.
# - The barotropic pressure gradient Omega adds to the velocity tendency
#   (+DepthMeanSpecVol ∇BtrPressAnomaly) cancels the surface part of the full
#   pressure gradient; for the single constant-density layer supported here the
#   baroclinic tendency therefore has no pressure gradient (`noPressureGradient`).
# - Flux thickness on edges is the centred mean (Omega FluxThicknessType Center).
# - An edge is "active" (Omega MaxLayerEdgeTop >= MinLayerEdgeBot) when it is not a
#   boundary edge and has at least one level; inactive edges keep their velocity.

# forward-backward feedback weights (SplitExplicitBarotropicPCStepper.cpp)
const SE_GAMMA1 = 0.5333
const SE_GAMMA2 = 0.5333
const SE_GAMMA3 = 1.0

"""
    split_explicit_init!(Prog, Mesh; nthreads=DEFAULT_NTHREADS)

Omega `SplitExplicitInit::computeVelocitySplit` for a cold start: set the
barotropic velocity of every time level to the thickness-weighted column mean of
`normalVelocity` (edge thickness ½(h₁+h₂)), zero on inactive edges. Call once
before stepping with [`SplitExplicitRK2`](@ref). (For one layer this equals the
default set by the `PrognosticVars` constructor on interior edges.)
"""
function split_explicit_init!(Prog::PrognosticVars, Mesh::Mesh; nthreads=DEFAULT_NTHREADS)
    backend = KernelAbstractions.get_backend(Prog.ssh[end])
    E = Mesh.HorzMesh.Edges
    nVertLevels = Mesh.VertMesh.nVertLevels
    k! = se_velocity_split!(backend, nthreads)
    for lev in eachindex(Prog.normalBarotropicVelocity)
        k!(Prog.normalBarotropicVelocity[lev], Prog.normalVelocity[lev],
           Prog.layerThickness[lev], E.cellsOnEdge, Mesh.VertMesh.maxLevelEdge.Top,
           E.boundaryEdge, Val(nVertLevels), ndrange=E.nEdges)
    end
    KernelAbstractions.synchronize(backend)
    return Prog
end

@kernel function se_velocity_split!(uBtr, u, h, cellsOnEdge, maxLevelEdgeTop, boundaryEdge,
                                    ::Val{NV}) where {NV}
    e = @index(Global, Linear)
    @inbounds nLev = maxLevelEdgeTop[e]
    if boundaryEdge[e] != 1 && nLev >= 1
        @inbounds c1 = cellsOnEdge[1, e]
        @inbounds c2 = cellsOnEdge[2, e]
        thick = 0.0
        flux = 0.0
        @inbounds for k in 1:NV
            if k <= nLev
                he = 0.5 * (h[k, c1] + h[k, c2])
                thick += he
                flux += he * u[k, e]
            end
        end
        @inbounds uBtr[e] = flux / thick
    else
        @inbounds uBtr[e] = 0.0
    end
end

function ocn_timestep(timestep,
                      Prog::PrognosticVars,
                      Diag::DiagnosticVars,
                      Tend::TendencyVars,
                      Mesh::Mesh,
                      ::Type{SplitExplicitRK2{NIter, NBtr, NCor}};
                      coriolis=UnstructuredOceans.NormalVelocity.vectorInvariantSplit,
                      forcings=(UnstructuredOceans.NormalVelocity.WindForcing,),
                      thicknessForcings=(),
                      mixing=(UnstructuredOceans.NormalVelocity.Del2,),
                      viscDel2=nothing,
                      controls=nothing,
                      simTime=nothing,
                      layered=nothing,
                      nthreads=DEFAULT_NTHREADS) where {NIter, NBtr, NCor}
    # Omega multilayer dynamics (forward/omega_layered.jl)
    layered === nothing ||
        return layered_step!(layered, timestep, Prog, Diag, Tend, Mesh,
                             SplitExplicitRK2{NIter, NBtr, NCor}; viscDel2=viscDel2,
                             simTime=simTime, nthreads=nthreads)
    NVel = UnstructuredOceans.NormalVelocity
    backend = KernelAbstractions.get_backend(Prog.ssh[end])
    # Omega initializeNextState: Next <- Cur for every prognostic field
    advance_time_levels!(Prog; nthreads=nthreads)
    @unpack ssh, normalVelocity, layerThickness, normalBarotropicVelocity = Prog
    uCur  = normalVelocity[end-1];  uNext  = normalVelocity[end]
    hCur  = layerThickness[end-1];  hNext  = layerThickness[end]
    etaCur = ssh[end-1];            etaNext = ssh[end]   # BtrPressAnomaly / (RhoSw g)
    uBtrCur = normalBarotropicVelocity[end-1]; uBtrNext = normalBarotropicVelocity[end]

    @unpack HorzMesh, VertMesh = Mesh
    E = HorzMesh.Edges; C = HorzMesh.PrimaryCells
    nEdges = E.nEdges; nCells = C.nCells; nVertLevels = VertMesh.nVertLevels
    maxLevelEdgeTop = VertMesh.maxLevelEdge.Top
    gravity = Mesh.Constants.gravity
    VNV  = Val(nVertLevels)
    VEOE = Val(size(E.edgesOnEdge, 2))
    VEOC = Val(size(C.edgesOnCell, 1))
    baseCoriolis = NVel.split_base_coriolis(coriolis)

    # scratch (SplitExplicitScratch)
    uBclCur  = similar(uCur); uBclNext = similar(uCur); iterTend = similar(uCur)
    btrForcing = similar(uBtrCur); btrFlux = similar(uBtrCur); bclThickEdge = similar(uBtrCur)
    uSubCur = similar(uBtrCur); uSubPre = similar(uBtrCur); uSubCor = similar(uBtrCur)
    etaSubCur = similar(etaCur); etaSubPre = similar(etaCur); etaSubCor = similar(etaCur)
    stageTime = simTime === nothing ? nothing : similar(simTime)

    copy2d!    = rk4_copy!(backend, nthreads)
    copy1d!    = se_copy1d!(backend, nthreads)
    substep!   = rk4_substep!(backend, nthreads)
    ssh_kernel! = update_sea_surface_height!(backend, nthreads)
    corKernel! = NVel.coriolis_force_tendency_kernel!(backend, nthreads)
    bclUpdate! = se_bcl_update!(backend, nthreads)
    btrVel!    = se_btr_velocity!(backend, nthreads)
    VGPU       = Val(KernelAbstractions.isgpu(backend))   # unroll neighbour loops on GPUs
    btrSsh!    = se_btr_ssh!(backend, nthreads)
    btrAcc!    = se_btr_accumulate!(backend, nthreads)

    # initializeNextState (ReinitSplitVelocity = false): u_bcl = u - u_btr
    se_bcl_init!(backend, nthreads)(uBclCur, uBclNext, uCur, uBtrCur, nEdges,
                                    ndrange=(nEdges, nVertLevels))

    for iter in 1:NIter
        final = iter == NIter
        # ---- Stage 1: baroclinic velocity (doBaroclinicVelocityUpdate) ----------
        diagnostic_compute!(Mesh, Diag, Prog; nthreads=nthreads)
        hEdge = Diag.layerThicknessEdge     # MeanPseudoThickEdge = FluxPseudoThickEdge (Center)
        set_stage_time!(stageTime, simTime, timestep, Val(iter == 1 ? 0.0 : 0.5), backend)
        compute_normal_velocity_tendency!(Tend, Prog, Diag, Mesh; coriolis=baseCoriolis,
            forcings=forcings, mixing=mixing, viscDel2=viscDel2, controls=controls, stageTime=stageTime,
            pressureGradient=NVel.noPressureGradient, nthreads=nthreads)
        for _ in 1:NCor   # doBaroclinicCoriolisIteration
            copy2d!(iterTend, Tend.tendNormalVelocity, nEdges, ndrange=(nEdges, nVertLevels))
            corKernel!(iterTend, uBclNext, E.fᵉ, E.nEdgesOnEdge, E.edgesOnEdge,
                       maxLevelEdgeTop, E.weightsOnEdge, E.boundaryEdge, VEOE, VNV,
                       ndrange=nEdges)
            bclUpdate!(uBclNext, btrForcing, uBclCur, iterTend, hEdge, maxLevelEdgeTop,
                       E.boundaryEdge, timestep, VNV, ndrange=nEdges)
        end

        # ---- Stage 2: barotropic subcycle (doBarotropicVelocityUpdate) -----------
        se_column_sum!(backend, nthreads)(bclThickEdge, hEdge, maxLevelEdgeTop,
                                          E.boundaryEdge, VNV, ndrange=nEdges)
        copy1d!(uSubCur, uBtrCur, ndrange=nEdges)
        copy1d!(etaSubCur, etaCur, ndrange=nCells)
        copy1d!(uBtrNext, uBtrCur, ndrange=nEdges)
        se_zero1d!(backend, nthreads)(btrFlux, ndrange=nEdges)
        for _ in 1:(2 * NBtr)
            # velocity predictor: Coriolis(u), -g∇η
            btrVel!(uSubPre, uSubCur, uSubCur, etaSubCur, etaSubCur, btrForcing, E.fᵉ,
                    E.edgesOnEdge, E.weightsOnEdge, E.cellsOnEdge, E.dcEdge, maxLevelEdgeTop,
                    E.boundaryEdge, gravity, timestep, Val(0.0), Val(NBtr), VEOE, VGPU,
                    ndrange=nEdges)
            # SSH predictor: flux with u = blend(γ1, u, u_pre)
            btrSsh!(etaSubPre, etaSubCur, uSubCur, uSubPre, etaSubCur, etaSubCur, etaNext,
                    bclThickEdge, C.edgesOnCell, C.edgeSignOnCell, E.dvEdge, C.areaCell,
                    E.cellsOnEdge, maxLevelEdgeTop, E.boundaryEdge, timestep,
                    Val(SE_GAMMA1), Val(0.0), Val(NBtr), VEOC, VGPU, ndrange=nCells)
            # velocity corrector: Coriolis(u_pre), -g∇ blend(γ2, η, η_pre)
            btrVel!(uSubCor, uSubCur, uSubPre, etaSubCur, etaSubPre, btrForcing, E.fᵉ,
                    E.edgesOnEdge, E.weightsOnEdge, E.cellsOnEdge, E.dcEdge, maxLevelEdgeTop,
                    E.boundaryEdge, gravity, timestep, Val(SE_GAMMA2), Val(NBtr), VEOE, VGPU,
                    ndrange=nEdges)
            # SSH corrector: flux with u = blend(γ3, u, u_cor), η = blend(γ2, η, η_pre)
            btrSsh!(etaSubCor, etaSubCur, uSubCur, uSubCor, etaSubCur, etaSubPre, etaNext,
                    bclThickEdge, C.edgesOnCell, C.edgeSignOnCell, E.dvEdge, C.areaCell,
                    E.cellsOnEdge, maxLevelEdgeTop, E.boundaryEdge, timestep,
                    Val(SE_GAMMA3), Val(SE_GAMMA2), Val(NBtr), VEOC, VGPU, ndrange=nCells)
            # accumulate the time-mean velocity and transport
            btrAcc!(uBtrNext, btrFlux, uSubCur, uSubCor, etaSubCur, etaSubCor, etaNext,
                    bclThickEdge, E.cellsOnEdge, maxLevelEdgeTop, E.boundaryEdge,
                    ndrange=nEdges)
            # rotate: the corrector output starts the next subcycle
            copy1d!(uSubCur, uSubCor, ndrange=nEdges)
            copy1d!(etaSubCur, etaSubCor, ndrange=nCells)
        end
        se_btr_average!(backend, nthreads)(uBtrNext, btrFlux, Val(NBtr), ndrange=nEdges)

        # ---- computeTransportVelocity: u = u_btr + u_bcl, flux = h_e (u + correction)
        se_transport!(backend, nthreads)(uNext, Diag.thicknessFlux, uBtrNext, uBclNext,
                                         btrFlux, hEdge, maxLevelEdgeTop, E.boundaryEdge,
                                         VNV, ndrange=nEdges)

        # ---- Stage 3: thickness (doThicknessTracerUpdate) ------------------------
        set_stage_time!(stageTime, simTime, timestep, Val(0.5), backend)
        compute_layer_thickness_tendency!(Tend, Prog, Diag, Mesh;
            thicknessForcings=thicknessForcings, stageTime=stageTime, controls=controls, nthreads=nthreads)
        substep!(hNext, hCur, Tend.tendLayerThickness, timestep, nCells,
                 Val(final ? 1.0 : 0.5), ndrange=(nCells, nVertLevels))
        if final   # reconstructNormalVelocity: u^{n+1} = 2u_bcl* - u_bcl^n + u_btr
            se_reconstruct!(backend, nthreads)(uNext, uBclNext, uBclCur, uBtrNext,
                                               maxLevelEdgeTop, E.boundaryEdge, VNV,
                                               ndrange=nEdges)
        end
        # finalizeTimeStepIterationState: BtrPressAnomalyNext from the new thickness
        ssh_kernel!(etaNext, hNext, VertMesh.restingThicknessSum, nCells, nVertLevels,
                    ndrange=nCells)
    end

    @pack! Prog = ssh, normalVelocity, layerThickness, normalBarotropicVelocity
    diagnostic_compute!(Mesh, Diag, Prog; nthreads=nthreads)
    advance_sim_time!(simTime, timestep, backend)
end

@kernel function se_copy1d!(dst, src)
    i = @index(Global, Linear)
    @inbounds dst[i] = src[i]
end

@kernel function se_zero1d!(dst)
    i = @index(Global, Linear)
    @inbounds dst[i] = 0.0
end

@kernel function se_bcl_init!(uBclCur, uBclNext, u, uBtr, arrayLength)
    e, k = @index(Global, NTuple)
    if e < arrayLength + 1
        @inbounds v = u[k, e] - uBtr[e]
        @inbounds uBclCur[k, e] = v
        @inbounds uBclNext[k, e] = v
    end
end

# updateBaroclinicVelocityWithBarotropicForcing (SplitFactor = 1): the barotropic
# forcing is the thickness-weighted column mean of the provisional full-step
# baroclinic velocity, per unit time; the baroclinic velocity goes to the stage
# midpoint with that mean removed.
@kernel function se_bcl_update!(uBclNext, btrForcing, uBclCur, iterTend, hEdge,
                                maxLevelEdgeTop, boundaryEdge, dt, ::Val{NV}) where {NV}
    e = @index(Global, Linear)
    @inbounds nLev = maxLevelEdgeTop[e]
    if boundaryEdge[e] != 1 && nLev >= 1
        @inbounds dtv = dt[1]
        thick = 0.0
        flux = 0.0
        @inbounds for k in 1:NV
            if k <= nLev
                he = hEdge[k, e]
                thick += he
                flux += he * (uBclCur[k, e] + dtv * iterTend[k, e])
            end
        end
        forcing = (flux / thick) / dtv
        @inbounds btrForcing[e] = forcing
        @inbounds for k in 1:NV
            if k <= nLev
                uBclNext[k, e] = uBclCur[k, e] + 0.5 * dtv * (iterTend[k, e] - forcing)
            end
        end
    else
        @inbounds btrForcing[e] = 0.0
    end
end

# BaroclinicPseudoThicknessEdge: column sum of the flux thickness on edges
@kernel function se_column_sum!(out, hEdge, maxLevelEdgeTop, boundaryEdge,
                                ::Val{NV}) where {NV}
    e = @index(Global, Linear)
    @inbounds nLev = maxLevelEdgeTop[e]
    acc = 0.0
    if boundaryEdge[e] != 1
        @inbounds for k in 1:NV
            if k <= nLev
                acc += hEdge[k, e]
            end
        end
    end
    @inbounds out[e] = acc
end

# Barotropic velocity predictor/corrector (btrVelocityPredictor/Corrector):
# uOut = uBase + dt_btr (Σ w f uCor - g ∇[(1-G) etaA + G etaB] + F), 0 if inactive.
@kernel function se_btr_velocity!(uOut, uBase, uCor, etaA, etaB, btrForcing, fEdge,
                                  edgesOnEdge, weightsOnEdge, cellsOnEdge, dcEdge,
                                  maxLevelEdgeTop, boundaryEdge, gravity, dt,
                                  ::Val{G}, ::Val{NSub}, ::Val{MaxEOE},
                                  ::Val{GPU}) where {G, NSub, MaxEOE, GPU}
    e = @index(Global, Linear)
    @inbounds nLev = maxLevelEdgeTop[e]
    if boundaryEdge[e] != 1 && nLev >= 1
        # neighbour loop unrolled on GPUs (a loop left in the kernel made the GPU
        # augmented forward device-malloc its cache in every thread); a plain loop
        # on the CPU, where the unrolled form slows the adjoint
        cor = maybe_static_reduce(se_btr_cor_term, 0.0, Val(MaxEOE), Val(GPU), e,
                                  edgesOnEdge, weightsOnEdge, uCor, fEdge)
        @inbounds c1 = cellsOnEdge[1, e]
        @inbounds c2 = cellsOnEdge[2, e]
        @inbounds eta1 = (1.0 - G) * etaA[c1] + G * etaB[c1]
        @inbounds eta2 = (1.0 - G) * etaA[c2] + G * etaB[c2]
        @inbounds grad = (eta2 - eta1) / dcEdge[e]
        @inbounds uOut[e] = uBase[e] + (dt[1] / NSub) * (cor - gravity[1] * grad + btrForcing[e])
    else
        @inbounds uOut[e] = 0.0
    end
end

@inline function se_btr_cor_term(i, cor, e, edgesOnEdge, weightsOnEdge, uCor, fEdge)
    @inbounds j = edgesOnEdge[e, i]
    if j != 0
        @inbounds cor += weightsOnEdge[e, i] * uCor[j] * fEdge[j]
    end
    return cor
end

# Barotropic SSH predictor/corrector (btrPressurePredictor/Corrector), centred edge
# thickness: flux = (H_bcl + ½Σ(η_blend - η_ref)) u_blend.
@kernel function se_btr_ssh!(etaOut, etaBase, uA, uB, etaA, etaB, etaRef, bclThickEdge,
                             edgesOnCell, edgeSignOnCell, dvEdge, areaCell, cellsOnEdge,
                             maxLevelEdgeTop, boundaryEdge, dt,
                             ::Val{GU}, ::Val{GE}, ::Val{NSub}, ::Val{MaxE},
                             ::Val{GPU}) where {GU, GE, NSub, MaxE, GPU}
    c = @index(Global, Linear)
    # edge loop unrolled on GPUs only, see se_btr_velocity!
    div = maybe_static_reduce(se_btr_ssh_term, 0.0, Val(MaxE), Val(GPU), c, uA, uB, etaA,
                        etaB, etaRef,
                        bclThickEdge, edgesOnCell, edgeSignOnCell, dvEdge, cellsOnEdge,
                        maxLevelEdgeTop, boundaryEdge, Val(GU), Val(GE))
    @inbounds etaOut[c] = etaBase[c] + (dt[1] / NSub) * div / areaCell[c]
end

@inline function se_btr_ssh_term(i, div, c, uA, uB, etaA, etaB, etaRef, bclThickEdge,
                                 edgesOnCell, edgeSignOnCell, dvEdge, cellsOnEdge,
                                 maxLevelEdgeTop, boundaryEdge, ::Val{GU},
                                 ::Val{GE}) where {GU, GE}
    @inbounds e = edgesOnCell[i, c]
    if e != 0
        @inbounds if boundaryEdge[e] != 1 && maxLevelEdgeTop[e] >= 1
            c1 = cellsOnEdge[1, e]
            c2 = cellsOnEdge[2, e]
            u = (1.0 - GU) * uA[e] + GU * uB[e]
            d1 = (1.0 - GE) * etaA[c1] + GE * etaB[c1] - etaRef[c1]
            d2 = (1.0 - GE) * etaA[c2] + GE * etaB[c2] - etaRef[c2]
            flux = (bclThickEdge[e] + 0.5 * (d1 + d2)) * u
            div += edgeSignOnCell[i, c] * dvEdge[e] * flux
        end
    end
    return div
end

# btrCorrectorAccumulate
@kernel function se_btr_accumulate!(uBtrNext, btrFlux, uCur, uCorr, etaCur, etaCorr, etaRef,
                                    bclThickEdge, cellsOnEdge, maxLevelEdgeTop, boundaryEdge)
    e = @index(Global, Linear)
    @inbounds uBtrNext[e] = uBtrNext[e] + uCorr[e]
    @inbounds nLev = maxLevelEdgeTop[e]
    if boundaryEdge[e] != 1 && nLev >= 1
        @inbounds c1 = cellsOnEdge[1, e]
        @inbounds c2 = cellsOnEdge[2, e]
        @inbounds d1 = (1.0 - SE_GAMMA2) * etaCur[c1] + SE_GAMMA2 * etaCorr[c1] - etaRef[c1]
        @inbounds d2 = (1.0 - SE_GAMMA2) * etaCur[c2] + SE_GAMMA2 * etaCorr[c2] - etaRef[c2]
        @inbounds u = (1.0 - SE_GAMMA3) * uCur[e] + SE_GAMMA3 * uCorr[e]
        @inbounds btrFlux[e] = btrFlux[e] + (bclThickEdge[e] + 0.5 * (d1 + d2)) * u
    end
end

# btrSubcycleAverage: 2N+1 velocity samples (initial + every corrector), 2N fluxes
@kernel function se_btr_average!(uBtrNext, btrFlux, ::Val{NSub}) where {NSub}
    e = @index(Global, Linear)
    @inbounds uBtrNext[e] = uBtrNext[e] * (1.0 / (2 * NSub + 1))
    @inbounds btrFlux[e] = btrFlux[e] * (1.0 / (2 * NSub))
end

# SplitExplicitRK2Stepper::computeTransportVelocity, fused with the thickness flux
# of computePseudoThicknessTracerAux: u = u_btr + u_bcl on active levels, and the
# transport velocity u + (F̄_btr - Σ h_e u)/Σ h_e so the column transport equals the
# time-mean barotropic transport.
@kernel function se_transport!(u, thicknessFlux, uBtr, uBcl, btrFlux, hEdge, maxLevelEdgeTop,
                               boundaryEdge, ::Val{NV}) where {NV}
    e = @index(Global, Linear)
    @inbounds nLev = maxLevelEdgeTop[e]
    if boundaryEdge[e] != 1 && nLev >= 1
        thick = 0.0
        trans = 0.0
        @inbounds for k in 1:NV
            if k <= nLev
                he = hEdge[k, e]
                thick += he
                trans += he * (uBtr[e] + uBcl[k, e])
            end
        end
        @inbounds corr = (btrFlux[e] - trans) / thick
        @inbounds for k in 1:NV
            if k <= nLev
                v = uBtr[e] + uBcl[k, e]
                u[k, e] = v
                thicknessFlux[k, e] = hEdge[k, e] * (v + corr)
            else
                thicknessFlux[k, e] = hEdge[k, e] * u[k, e]
            end
        end
    else
        @inbounds for k in 1:NV
            thicknessFlux[k, e] = hEdge[k, e] * u[k, e]
        end
    end
end

# reconstructNormalVelocity
@kernel function se_reconstruct!(u, uBclNext, uBclCur, uBtr, maxLevelEdgeTop, boundaryEdge,
                                 ::Val{NV}) where {NV}
    e = @index(Global, Linear)
    @inbounds nLev = maxLevelEdgeTop[e]
    if boundaryEdge[e] != 1 && nLev >= 1
        @inbounds for k in 1:NV
            if k <= nLev
                u[k, e] = 2.0 * uBclNext[k, e] - uBclCur[k, e] + uBtr[e]
            end
        end
    end
end
