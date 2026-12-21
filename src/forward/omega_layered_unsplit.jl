# ---------------------------------------------------------------------------
# Omega multilayer dynamics with the unsplit steppers (Milestone 4):
# RungeKutta4 and ForwardBackward.
# ---------------------------------------------------------------------------
#
# Ported from components/omega/src (e17561c):
#   timeStepping/RungeKutta4Stepper.cpp      doStep (RKA, RKB, RKProj)
#   timeStepping/ForwardBackwardStepper.cpp  doStep
#   timeStepping/TimeStepper.cpp             update*ByTend, weightTracers,
#                                            accumulateTracersUpdate,
#                                            finalizeTracersUpdate, prepareNextStep
#   ocn/AuxiliaryState.cpp                   computeAll, computePseudoThicknessAux,
#                                            computeTracerAux
#   ocn/Tendencies.cpp                       computeAllTendencies(Only) and the
#                                            per-equation tendency wrappers
#
# The tendencies are those of the split-explicit path (omega_layered.jl) with
# Omega's non-split choices: the potential-vorticity flux carries the planetary
# vorticity (no separately iterated Coriolis term) and no barotropic pressure
# term is added. Each stepper ends, as Omega's, with the implicit vertical
# mixing and `prepareNextStep` (AuxiliaryState::computeAll with
# ProjDt = FirstProjFactor * dt: RK4 1/2, ForwardBackward 1).

# a lightweight "prognostic" view: the functions of omega_layered.jl read the
# state at `[end]` of these fields
_lview(h, u, tr) = (layerThickness=(h,), normalVelocity=(u,), tracers=(tr,))

# The update kernels run one thread per (level, column) (`ndrange = (N,
# nColumns)`, workgroups `column_wg(N)`; tracer loops unrolled), as the kernels
# of omega_layered.jl.

# TimeStepper::updateVelocityByTend: uOut = uIn + (F dt) tend on the active
# layers of each edge
@kernel function olu_update_velocity!(uOut, uIn, tend, dt,
                                      minLEB, maxLET, ::Val{F},
                                      ::Val{N}) where {F, N}
    k, e = @index(Global, NTuple)
    @inbounds if k >= minLEB[e] && k <= maxLET[e]
        coeff = F * dt[1]
        uOut[k, e] = uIn[k, e] + coeff * tend[k, e]
    end
end

# updateStateByTend(State, Next, State, Next, B dt): x += (B dt) tend (in place)
@kernel function olu_accumulate!(x, tend, dt, kmin, kmax,
                                 ::Val{F}, ::Val{N}) where {F, N}
    k, i = @index(Global, NTuple)
    @inbounds if k >= kmin[i] && k <= kmax[i]
        coeff = F * dt[1]
        x[k, i] = x[k, i] + coeff * tend[k, i]
    end
end

# TimeStepper::weightTracers: acc = tr * h
@kernel function olu_weight_tracers!(acc, tr, h, minLC, maxLC,
                                     ::Val{NT}, ::Val{N}) where {NT, N}
    k, c = @index(Global, NTuple)
    @inbounds if k >= minLC[c] && k <= maxLC[c]
        static_foreach(olu_weight_tracer!, Val(NT), k, c, acc, tr, h)
    end
end

@inline function olu_weight_tracer!(l, k, c, acc, tr, h)
    @inbounds acc[l, k, c] = tr[l, k, c] * h[k, c]
    return nothing
end

# TimeStepper::accumulateTracersUpdate: acc += (B dt) tend
@kernel function olu_accumulate_tracers!(acc, tend, dt, minLC,
                                         maxLC, ::Val{F}, ::Val{NT},
                                         ::Val{N}) where {F, NT, N}
    k, c = @index(Global, NTuple)
    @inbounds if k >= minLC[c] && k <= maxLC[c]
        coeff = F * dt[1]
        static_foreach(olu_accumulate_tracer!, Val(NT), k, c, acc, tend, coeff)
    end
end

@inline function olu_accumulate_tracer!(l, k, c, acc, tend, coeff)
    @inbounds acc[l, k, c] += coeff * tend[l, k, c]
    return nothing
end

# TimeStepper::updateTracersByTend with coefficient F dt:
# out = (tr h0 + (F dt) tend) / h1
@kernel function olu_update_tracers!(out, tr, h0, h1, tend,
                                     dt, minLC, maxLC, ::Val{F},
                                     ::Val{NT}, ::Val{N}) where {F, NT, N}
    k, c = @index(Global, NTuple)
    @inbounds if k >= minLC[c] && k <= maxLC[c]
        coeff = F * dt[1]
        static_foreach(olu_update_tracer!, Val(NT), k, c, out, tr, h0, h1, tend, coeff)
    end
end

@inline function olu_update_tracer!(l, k, c, out, tr, h0, h1, tend, coeff)
    @inbounds out[l, k, c] = (tr[l, k, c] * h0[k, c] + coeff * tend[l, k, c]) / h1[k, c]
    return nothing
end

# TimeStepper::finalizeTracersUpdate: tr /= h
@kernel function olu_finalize_tracers!(tr, h, minLC, maxLC, ::Val{NT},
                                       ::Val{N}) where {NT, N}
    k, c = @index(Global, NTuple)
    @inbounds if k >= minLC[c] && k <= maxLC[c]
        static_foreach(olu_finalize_tracer!, Val(NT), k, c, tr, h)
    end
end

@inline function olu_finalize_tracer!(l, k, c, tr, h)
    @inbounds tr[l, k, c] /= h[k, c]
    return nothing
end

"""
    layered_compute_all!(L, S, Diag, Mesh, dt; proj=Val(1.0))

AuxiliaryState::computeAll of the state `S` (see [`_lview`](@ref)) with the
projection interval `proj * dt`: the momentum auxiliary variables and the
transport velocity, `ProvPseudoThickness` and transport vertical
pseudo-velocity (no split-explicit correction).
"""
function layered_compute_all!(L::OmegaLayered, S, Diag, Mesh, dt; proj::Val=Val(1.0),
                              nthreads=DEFAULT_NTHREADS)
    layered_mom_aux!(L, S, Mesh, dt; proj, nthreads)
    layered_transport_aux!(L, S.normalVelocity[end], S.layerThickness[end], Diag, Mesh, dt;
                           proj, nthreads)
    return nothing
end

_first_proj(L::OmegaLayered) = _layered_stepper(L) === :rk4 ? Val(0.5) : Val(1.0)

"""
    layered_prepare_step_unsplit!(L, Prog, Diag, Mesh, dt)

TimeStepper::prepareNextStep of the unsplit steppers: AuxiliaryState::computeAll
of the current state with ProjDt = FirstProjFactor * dt, `Prog.ssh[end]`
= `SshCell`, and the column physics of every stepper's prepareNextStep (eddy
velocity, TimeStepper::updateKPPFields).
"""
function layered_prepare_step_unsplit!(L::OmegaLayered, Prog, Diag, Mesh, dt;
                                       nthreads=DEFAULT_NTHREADS)
    S = _lview(Prog.layerThickness[end], Prog.normalVelocity[end], Prog.tracers[end])
    layered_compute_all!(L, S, Diag, Mesh, dt; proj=_first_proj(L), nthreads)
    _copy!(Prog.ssh[end], L.a.sshCell, nthreads)
    layered_column_prepare!(L, Prog, Mesh, dt; nthreads)   # eddy velocity, KPP (Milestone 4)
    return nothing
end

"""
    layered_init_unsplit!(L, Prog, Mesh, dt)

TimeStepper::prepareFirstStep of the unsplit steppers (cold start). Uses a
scratch thickness flux for the auxiliary state.
"""
function layered_init_unsplit!(L::OmegaLayered, Prog, Mesh, dt; nthreads=DEFAULT_NTHREADS)
    backend = KA.get_backend(Prog.ssh[end])
    Diag = (thicknessFlux=similar(L.a.fluxHEdge),)
    layered_prepare_step_unsplit!(L, Prog, Diag, Mesh, dt; nthreads)
    for lev in eachindex(Prog.ssh)
        _copy!(Prog.ssh[lev], L.a.sshCell, nthreads)
    end
    KA.synchronize(backend)
    return Prog
end

"""
    layered_step!(L, dt, Prog, Diag, Tend, Mesh, ::Type{ForwardBackward}; viscDel2, simTime)

One ForwardBackwardStepper::doStep of Omega's multilayer dynamics: velocity
from the current state, thickness with the new velocity, tracers with the new
velocity and thickness; then the implicit vertical mixing and prepareNextStep.
"""
function layered_step!(L::OmegaLayered, dt, Prog::PrognosticVars, Diag, Tend, Mesh,
                       ::Type{ForwardBackward}; viscDel2=nothing, simTime=nothing,
                       nthreads=DEFAULT_NTHREADS)
    a = L.a
    backend = KA.get_backend(Prog.ssh[end])
    C = Mesh.HorzMesh.PrimaryCells; E = Mesh.HorzMesh.Edges
    VN, _, _ = _val_sizes(Mesh)
    nT = size(Prog.tracers[end], 1)

    advance_time_levels!(Prog; nthreads=nthreads)
    uCur = Prog.normalVelocity[end-1]; uNext = Prog.normalVelocity[end]
    hCur = Prog.layerThickness[end-1]; hNext = Prog.layerThickness[end]
    trCur = Prog.tracers[end-1]; trNext = Prog.tracers[end]

    # velocity (auxiliary state of the current level from prepareNextStep)
    layered_velocity_tendency!(L, Tend, _lview(hCur, uCur, trCur), Diag, Mesh, nothing;
                               viscDel2=viscDel2, nthreads=nthreads)
    N = Mesh.VertMesh.nVertLevels; WG = column_wg(N)
    olu_update_velocity!(backend, WG)(uNext, uCur, Tend.tendNormalVelocity, dt, a.minLEB,
                                      a.maxLET, Val(1.0), VN, ndrange=(N, E.nEdges))

    # computePseudoThicknessTendencies(h^n, u^{n+1}): computePseudoThicknessAux
    layered_edge_thickness!(L, hCur, Mesh; nthreads)
    layered_mom_vert_aux!(L, hCur, trCur, Mesh; nthreads)
    layered_transport_aux!(L, uNext, hCur, Diag, Mesh, dt; nthreads)
    layered_thickness_tendency!(L, Tend, _lview(hCur, uNext, trCur), Mesh; nthreads)
    ol_update_thickness!(backend, WG)(hNext, hCur, Tend.tendLayerThickness, dt, a.minLC,
                                      a.maxLC, Val(1.0), VN, ndrange=(N, C.nCells))

    # computeTracerTendencies(tracers^n, h^{n+1}, u^{n+1}): computeTracerAux
    if nT > 0
        layered_edge_thickness!(L, hNext, Mesh; nthreads)
        layered_mom_vert_aux!(L, hNext, trCur, Mesh; nthreads)
        layered_transport_aux!(L, uNext, hNext, Diag, Mesh, dt; nthreads)
        layered_tracer_tendency!(L, Tend, _lview(hNext, uNext, trCur), Diag, Mesh, dt; nthreads)
        olu_update_tracers!(backend, WG)(trNext, trCur, hCur, hNext, Tend.tendTracers, dt,
                                         a.minLC, a.maxLC, Val(1.0), Val(nT), VN,
                                         ndrange=(N, C.nCells))
    end

    layered_vertical_mixing!(L, Prog, Mesh, dt; nthreads)
    advance_sim_time!(simTime, dt, backend)
    layered_prepare_step_unsplit!(L, Prog, Diag, Mesh, dt; nthreads)
    return nothing
end

"""
    omega_interval_times(c, dt) -> Float64

Omega's `TimeInterval(dt) * c` in seconds: the real factor is converted to a
fraction (TimeFrac::setSeconds, continued fractions), multiplied exactly with
the time step's fraction, and read back as `Whole + Numer/Denom`
(TimeFrac::getSeconds). E.g. 50 s / 6 is 8 + 1/3, not fl(fl(1/6) * 50).
"""
function omega_interval_times(c::Real, dt::Real)
    rc = rationalize(Int64, Float64(c); tol=1e-15)
    rdt = rationalize(Int64, Float64(dt); tol=1e-12)
    q = rc * rdt
    w = fld(numerator(q), denominator(q))
    r = q - w
    return Float64(w) + Float64(numerator(r)) / Float64(denominator(r))
end

"Device vector of the RK4 coefficients times dt: [RKB[1:4] dt; RKA[2:4] dt]."
layered_rk4_coefs(dt, backend) =
    Adapt.adapt(backend, [omega_interval_times.(OLU_RKB, dt)...,
                          omega_interval_times.(OLU_RKA[2:4], dt)...])

const OLU_RKA = (0.0, 0.5, 0.5, 1.0)
const OLU_RKB = (1.0 / 6, 1.0 / 3, 1.0 / 3, 1.0 / 6)
const OLU_RKPROJ = (0.5, 0.5, 1.0, 1.0)

# Tendencies::computeAllTendenciesOnly: thickness, velocity, tracers
function _layered_all_tendencies!(L, Tend, S, Diag, Mesh, dt; viscDel2, nthreads)
    layered_thickness_tendency!(L, Tend, S, Mesh; nthreads)
    layered_velocity_tendency!(L, Tend, S, Diag, Mesh, nothing; viscDel2=viscDel2, nthreads)
    if size(S.tracers[end], 1) > 0
        # Diag.thicknessFlux of the auxiliary state (the first stage's auxiliary
        # state comes from prepareNextStep, which may have had its own Diag)
        a = L.a
        ol_edge_flux!(KA.get_backend(a.fluxHEdge), nthreads)(Diag.thicknessFlux, a.fluxHEdge,
                                                            a.transVel, ndrange=length(a.fluxHEdge))
        layered_tracer_tendency!(L, Tend, S, Diag, Mesh, dt; nthreads)
    end
    return nothing
end

"""
    layered_step!(L, dt, Prog, Diag, Tend, Mesh, ::Type{RungeKutta4}; viscDel2, simTime)

One RungeKutta4Stepper::doStep of Omega's multilayer dynamics: the classical
four stages, each evaluated on the provisional state `Cur + RKA dt k` (the
first on the current state, with the auxiliary state of prepareNextStep), the
thickness-weighted tracers accumulated in the next level; then the implicit
vertical mixing and prepareNextStep.
"""
function layered_step!(L::OmegaLayered, dt, Prog::PrognosticVars, Diag, Tend, Mesh,
                       ::Type{RungeKutta4}; viscDel2=nothing, simTime=nothing,
                       nthreads=DEFAULT_NTHREADS)
    a = L.a; P = a.provis
    backend = KA.get_backend(Prog.ssh[end])
    C = Mesh.HorzMesh.PrimaryCells; E = Mesh.HorzMesh.Edges
    nC = C.nCells; nE = E.nEdges
    VN, _, _ = _val_sizes(Mesh)
    nT = size(Prog.tracers[end], 1)
    VNT = Val(nT)

    advance_time_levels!(Prog; nthreads=nthreads)
    uCur = Prog.normalVelocity[end-1]; uNext = Prog.normalVelocity[end]
    hCur = Prog.layerThickness[end-1]; hNext = Prog.layerThickness[end]
    trCur = Prog.tracers[end-1]; trNext = Prog.tracers[end]
    cur = _lview(hCur, uCur, trCur)
    provis = _lview(P.h, P.u, P.tr)   # P.tr has the model's number of tracers
    tU = Tend.tendNormalVelocity; tH = Tend.tendLayerThickness; tT = Tend.tendTracers
    # RKB dt and RKA dt as Omega's TimeInterval arithmetic gives them (each a
    # 1-element "dt" for the update kernels, with factor 1)
    K = P.coef
    one = Val(1.0)

    # stage 1 on the current state (auxiliary state of prepareNextStep)
    N = Mesh.VertMesh.nVertLevels; WG = column_wg(N)
    nT > 0 && olu_weight_tracers!(backend, WG)(trNext, trCur, hCur, a.minLC, a.maxLC, VNT,
                                               VN, ndrange=(N, nC))
    _layered_all_tendencies!(L, Tend, cur, Diag, Mesh, dt; viscDel2, nthreads)
    B1 = view(K, 1:1)
    ol_update_thickness!(backend, WG)(hNext, hCur, tH, B1, a.minLC, a.maxLC, one, VN,
                                      ndrange=(N, nC))
    olu_update_velocity!(backend, WG)(uNext, uCur, tU, B1, a.minLEB, a.maxLET, one, VN,
                                      ndrange=(N, nE))
    nT > 0 && olu_accumulate_tracers!(backend, WG)(trNext, tT, B1, a.minLC, a.maxLC, one,
                                                   VNT, VN, ndrange=(N, nC))
    # stages 2-4 on the provisional states (compile-time projection factors)
    _rk4_stage!(L, Prog, Diag, Tend, Mesh, dt, provis, view(K, 5:5), view(K, 2:2),
                Val(OLU_RKPROJ[2]); viscDel2, nthreads)
    _rk4_stage!(L, Prog, Diag, Tend, Mesh, dt, provis, view(K, 6:6), view(K, 3:3),
                Val(OLU_RKPROJ[3]); viscDel2, nthreads)
    _rk4_stage!(L, Prog, Diag, Tend, Mesh, dt, provis, view(K, 7:7), view(K, 4:4),
                Val(OLU_RKPROJ[4]); viscDel2, nthreads)
    nT > 0 && olu_finalize_tracers!(backend, WG)(trNext, hNext, a.minLC, a.maxLC, VNT, VN,
                                                 ndrange=(N, nC))

    layered_vertical_mixing!(L, Prog, Mesh, dt; nthreads)
    advance_sim_time!(simTime, dt, backend)
    layered_prepare_step_unsplit!(L, Prog, Diag, Mesh, dt; nthreads)
    return nothing
end

# one RK4 stage after the first: provisional state Cur + A dt k, its auxiliary
# state (ProjDt = PR dt) and tendencies, accumulated into Next with weight B
# (`Adt`, `Bdt`: 1-element arrays holding A dt and B dt)
function _rk4_stage!(L, Prog, Diag, Tend, Mesh, dt, provis, Adt, Bdt, PR::Val;
                     viscDel2=nothing, nthreads=DEFAULT_NTHREADS)
    a = L.a
    backend = KA.get_backend(Prog.ssh[end])
    nC = Mesh.HorzMesh.PrimaryCells.nCells; nE = Mesh.HorzMesh.Edges.nEdges
    VN, _, _ = _val_sizes(Mesh)
    nT = size(Prog.tracers[end], 1)
    VNT = Val(nT)
    one = Val(1.0)
    uCur = Prog.normalVelocity[end-1]; uNext = Prog.normalVelocity[end]
    hCur = Prog.layerThickness[end-1]; hNext = Prog.layerThickness[end]
    trCur = Prog.tracers[end-1]; trNext = Prog.tracers[end]
    hP = provis.layerThickness[end]; uP = provis.normalVelocity[end]; trP = provis.tracers[end]
    tU = Tend.tendNormalVelocity; tH = Tend.tendLayerThickness; tT = Tend.tendTracers
    N = Mesh.VertMesh.nVertLevels; WG = column_wg(N)
    ol_update_thickness!(backend, WG)(hP, hCur, tH, Adt, a.minLC, a.maxLC, one, VN,
                                      ndrange=(N, nC))
    olu_update_velocity!(backend, WG)(uP, uCur, tU, Adt, a.minLEB, a.maxLET, one, VN,
                                      ndrange=(N, nE))
    nT > 0 && olu_update_tracers!(backend, WG)(trP, trCur, hCur, hP, tT, Adt, a.minLC,
                                               a.maxLC, one, VNT, VN, ndrange=(N, nC))
    layered_compute_all!(L, provis, Diag, Mesh, dt; proj=PR, nthreads)
    _layered_all_tendencies!(L, Tend, provis, Diag, Mesh, dt; viscDel2, nthreads)
    olu_accumulate!(backend, WG)(hNext, tH, Bdt, a.minLC, a.maxLC, one, VN, ndrange=(N, nC))
    olu_accumulate!(backend, WG)(uNext, tU, Bdt, a.minLEB, a.maxLET, one, VN, ndrange=(N, nE))
    nT > 0 && olu_accumulate_tracers!(backend, WG)(trNext, tT, Bdt, a.minLC, a.maxLC, one,
                                                   VNT, VN, ndrange=(N, nC))
    return nothing
end
