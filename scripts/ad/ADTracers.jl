# Adjoints of the tracer-transport Polaris configurations (plan "ad-omega-configs",
# Phase 2: merry_go_round, cosine_bell, sphere_transport): tracer losses and
# controls, a switch log of the flux-corrected-transport (FCT) limiter branches
# for the Taylor tests, the correlated-tracers loss and control, and the
# backward-transport check of the adjoint.
#
# include("ADTracers.jl") defines the module `ADTracers` (it includes
# ADPolaris.jl, which includes test/enzyme/ADCheck.jl); `using .ADTracers`,
# `using .ADTracers.ADPolaris`. Needs Enzyme and Checkpointing loaded (and CUDA
# for GPU runs) before the include.
module ADTracers

using Random
using Printf
using Statistics
using Enzyme
using Checkpointing
using UnstructuredOceans
import KernelAbstractions as KA
using KernelAbstractions: @kernel, @index

const UO = UnstructuredOceans
const TT = UO.TracerTendency

isdefined(@__MODULE__, :ADPolaris) ||
    Base.include(@__MODULE__, joinpath(@__DIR__, "ADPolaris.jl"))
using .ADPolaris
using .ADPolaris.ADCheck
import .ADPolaris: control_value, set_control!, control_grad, direction

export build_tracers, tracer_index, region_indicator, final_state, tracer_losses,
       tracer_controls, shape_direction, smooth_field, with_switch_log, SwitchLog,
       record_switches!, switch_J, has_fct, CorrMix, CorrControl, corr_relation, dot_tracer,
       linear_dot, backward_transport_check, cell_coords, prescribed_velocity, dev_like

# ===========================================================================
# set-up
# ===========================================================================

"""
    build_tracers(dir; backend=KA.CPU()) -> (model, tracer names)

The model of the Polaris forward step in `dir` (as `ADPolaris.build`: the
driver's set-up, shallow-water parameters exposed) and the tracer names in
`Prog.tracers` order.
"""
function build_tracers(dir::AbstractString; backend=KA.CPU())
    cd(dir) do
        model, Setup = ocn_build_model("omega.yml"; backend=backend)
        return ocn_expose_controls(model), UO.tracer_names(Setup.config)
    end
end

"Index of the tracer `name` in `names`"
tracer_index(names, name) = (i = findfirst(==(name), names);
                             i === nothing && error("no tracer $name in $names"); i)

"The prescribed-velocity mode of a model (`nothing` if none)"
prescribed_velocity(m) = get(m.physics, :prescribeVelocity, nothing)

"An array like `x` (same backend as the model's arrays) filled from the host array `a`"
dev_like(m, a) = (y = similar(m.Prog.ssh[end], eltype(a), size(a)); copyto!(y, a); y)

"""
    cell_coords(m) -> (x, y, z, sphere::Bool, R)

Cell centres; on the sphere (Cartesian centres) also the radius."""
function cell_coords(m)
    C = m.Mesh.HorzMesh.PrimaryCells
    x = host(C.xᶜ); y = host(C.yᶜ); z = host(C.zᶜ)
    sphere = maximum(abs, z) > 0
    R = sphere ? mean(sqrt.(x .^ 2 .+ y .^ 2 .+ z .^ 2)) : 0.0
    return x, y, z, sphere, R
end

"""
    final_state(m0, nsteps) -> model

`m0` advanced `nsteps` steps (a copy)."""
function final_state(m0, nsteps)
    m = deepcopy(m0)
    for _ in 1:nsteps
        ocn_step!(m)
    end
    return m
end

"""
    layer_depth(m) -> (nVertLevels, nCells)

Depth of the layer centres below the surface (from the current layer
thicknesses), for x-z regions of the planar vertical-slice configurations."""
function layer_depth(m)
    h = host(m.Prog.layerThickness[end])
    d = similar(h)
    for c in axes(h, 2)
        s = 0.0
        for k in axes(h, 1)
            d[k, c] = s + 0.5 * h[k, c]
            s += h[k, c]
        end
    end
    return d
end

"""
    region_indicator(m, center; radius, smooth=false, depth=nothing) -> (nVertLevels, nCells)

A region weight on cells (and layers): on the sphere the cells within the
great-circle distance `radius` (m) of `center` (a Cartesian point); on a planar
mesh the cells with |x - center[1]| ≤ radius and, if `depth = (d0, dr)`, layer
depths within dr of d0 (else the whole column). `smooth = true` gives the
C¹ bump cos²(π r / 2 radius) instead of the indicator.
"""
function region_indicator(m, center; radius, smooth=false, depth=nothing)
    x, y, z, sphere, R = cell_coords(m)
    nV = m.Mesh.VertMesh.nVertLevels
    nC = length(x)
    r = if sphere
        c = center ./ sqrt(sum(abs2, center))
        [R * acos(clamp((x[i] * c[1] + y[i] * c[2] + z[i] * c[3]) / R, -1, 1)) for i in 1:nC]
    else
        abs.(x .- center[1])
    end
    f(s) = s > 1 ? 0.0 : smooth ? cospi(s / 2)^2 : 1.0
    w = zeros(nV, nC)
    dz = depth === nothing ? nothing : layer_depth(m)
    for i in 1:nC, k in 1:nV
        s = r[i] / radius
        if depth !== nothing
            s = sqrt(s^2 + ((dz[k, i] - depth[1]) / depth[2])^2)
        end
        w[k, i] = f(s)
    end
    return w
end

"""
    smooth_field(rng, x, y, z; L, nmodes=4) -> vector

A smooth random field on the points (x, y, z): the sum of `nmodes` cosines with
random wave vectors of length ≤ 2π/L and random phases, scaled to max 1."""
function smooth_field(rng, x, y, z; L, nmodes=4)
    f = zeros(length(x))
    for _ in 1:nmodes
        k = randn(rng, 3); k .*= (2π / L) * rand(rng) / sqrt(sum(abs2, k))
        θ = 2π * rand(rng)
        f .+= randn(rng) .* cos.(k[1] .* x .+ k[2] .* y .+ k[3] .* z .+ θ)
    end
    return f ./ max(maximum(abs, f), 1e-300)
end

"The most frequent value of `x` (the background of a tracer field)"
function background(x)
    cnt = Dict{Float64, Int}()
    for v in x
        cnt[v] = get(cnt, v, 0) + 1
    end
    v, n = first(sort(collect(cnt); by=p -> -p.second))
    return n > 1 ? v : 0.0
end

# true if every initial tracer is constant along y at fixed x (to round-off)
function y_invariant(m)
    xc = host(m.Mesh.HorzMesh.PrimaryCells.xᶜ)
    tr = host(m.Prog.tracers[end])
    τ = 1e-12 * max(maximum(abs, tr), floatmin())
    groups = Dict{Float64, Vector{Int}}()
    for (c, x) in enumerate(xc)
        push!(get!(groups, round(x; sigdigits=8), Int[]), c)
    end
    all(g -> all(i -> maximum(view(tr, :, :, g)[:, :, i] .- view(tr, :, :, g)[:, :, 1]; init=0.0) <= τ &&
                      minimum(view(tr, :, :, g)[:, :, i] .- view(tr, :, :, g)[:, :, 1]; init=0.0) >= -τ,
                 eachindex(g)), values(groups))
end

"""
    shape_direction(rng, m, c) -> host array

A direction of the control `c` that keeps the limiter branches at flat parts of
the field: (initial tracer) `(φ₀ - bg) ⊙ (1 + ½ r)` with `bg` the background
value and `r` a smooth random field (|r| ≤ 1), so cells at the background
stay at it (min/max ties and zero antidiffusive fluxes are kept); (initial
velocity) `u₀ ⊙ (1 + ½ r)`, which keeps the sign of every flux (the upwind and
third-order branches). On a planar mesh whose initial tracers do not vary in y
(merry_go_round), the exact ties between neighbours that are mirror images
(the FCT min/max; a genuine kink) are kept: for the velocity `r` depends on x
only, for the tracer `r` is a smooth random function of `φ₀` itself.
"""
function shape_direction(rng, m, c)
    x0 = control_value(m, c)
    xc, yc, zc, sphere, R = cell_coords(m)
    L = sphere ? 2R : (maximum(xc) - minimum(xc) + maximum(yc) - minimum(yc))
    yinv = !sphere && y_invariant(m)
    if c.kind === :u
        E = m.Mesh.HorzMesh.Edges
        ye = yinv ? zero(host(E.yᵉ)) : host(E.yᵉ)
        r = smooth_field(rng, host(E.xᵉ), ye, host(E.zᵉ); L=L)
        return x0 .* (1 .+ 0.5 .* reshape(r, 1, :))
    end
    bg = background(x0)
    if yinv
        # r a smooth random function of the initial value itself: cells with equal
        # values (the mirror symmetries of the merry_go_round tracer, in x as well
        # as y) get equal perturbations, so every tie of the min/max is kept
        lo, hi = extrema(x0); s = max(hi - lo, floatmin())
        a = 2π .* (1 .+ 2 .* rand(rng, 3)); ph = 2π .* rand(rng, 3)
        r = sum(sin.(a[i] .* (x0 .- lo) ./ s .+ ph[i]) for i in 1:3) ./ 3
        return (x0 .- bg) .* (1 .+ 0.5 .* r)
    end
    r = smooth_field(rng, xc, yc, zc; L=L)
    return (x0 .- bg) .* (1 .+ 0.5 .* reshape(r, 1, :))
end

# ===========================================================================
# losses
# ===========================================================================

"""
    CorrMix(w, a, b, la, lb)

``J = \\sum_{k,c} w_{k,c} (\\phi_{lb} - (a \\phi_{la}^2 + b))^2`` on the final
state: the departure of tracer `lb` from the nonlinear relation it starts in
with tracer `la` (sphere_transport correlated_tracers_2d: φ₃ = -0.8 φ₂² + 0.9,
Lauritzen & Thuburn 2012), a measure of the numerical mixing.
"""
struct CorrMix{LA, LB, W, V} <: UO.AbstractLoss
    w::W
    ab::V      # [a, b] on the device: a Float64 kernel argument would be Active,
    a::Float64 # which Enzyme does not support for GPU kernels
    b::Float64
end
function CorrMix(w, a, b, la::Integer, lb::Integer)
    ab = similar(w, 2); copyto!(ab, [a, b])
    return CorrMix{Int(la), Int(lb), typeof(w), typeof(ab)}(w, ab, a, b)
end

@kernel function loss_corrmix!(acc, tr, w, ab, ::Val{LA}, ::Val{LB}, nV, nC) where {LA, LB}
    @inbounds for c = 1:nC
        for k = 1:nV
            d = tr[LB, k, c] - (ab[1] * tr[LA, k, c] * tr[LA, k, c] + ab[2])
            acc[1] = acc[1] + w[k, c] * d * d
        end
    end
end

function UO.ocn_loss!(acc, loss::CorrMix{LA, LB}, model) where {LA, LB}
    tr = model.Prog.tracers[end]
    nV, nC = size(tr, 2), size(tr, 3)
    loss_corrmix!(KA.get_backend(tr), 1)(acc, tr, loss.w, loss.ab, Val(LA), Val(LB),
                                         nV, nC, ndrange=1)
    return nothing
end

"""
    corr_relation(m, la, lb) -> (a, b, max residual)

Least-squares fit φ_lb = a φ_la² + b on the initial state."""
function corr_relation(m, la, lb)
    tr = host(m.Prog.tracers[end])
    p = vec(tr[la, :, :]); q = vec(tr[lb, :, :])
    A = hcat(p .^ 2, ones(length(p)))
    ab = A \ q
    return ab[1], ab[2], maximum(abs.(A * ab .- q))
end

"""
    tracer_losses(m0, nsteps, l; seed=11, region_radius, corr=nothing) -> Vector{Pair}

The Phase 2 losses for tracer `l`:
- `Region`: `RegionTracerContent` (thickness-weighted tracer content) in the
  cells within `region_radius` of where the tracer's anomaly is largest at the
  final time (from a primal run), area-weighted and normalised by the region's
  area: the tracer mass in the region the feature reaches;
- `Misfit`: area-weighted squared misfit of the final tracer `l` to a
  reference run whose initial anomaly (from the background value) is 5 % larger;
- with `corr = (la, lb, a, b)`: `CorrMix`, the departure of tracer `lb` from
  `a φ_la² + b` at the final time, area-weighted.
Returns the losses and the region weights (host, nVertLevels x nCells).
"""
function tracer_losses(m0, nsteps::Int, l::Integer; seed=11, region_radius, corr=nothing)
    area = host(m0.Mesh.HorzMesh.PrimaryCells.areaCell)
    nTr, nV, nC = size(m0.Prog.tracers[end])
    mf = final_state(m0, nsteps)
    trN = host(mf.Prog.tracers[end])[l, :, :]
    tr0 = host(m0.Prog.tracers[end])[l, :, :]
    bg = background(tr0)
    # centre: the column of the largest anomaly at the final time
    colmax = vec(maximum(abs.(trN .- bg); dims=1))
    ic = argmax(colmax)
    x, y, z, sphere, R = cell_coords(m0)
    ind = region_indicator(m0, [x[ic], y[ic], z[ic]]; radius=region_radius)
    mask = vec(ind[1, :]) .* area
    mask ./= sum(mask)
    # reference: initial anomaly 5 % larger
    mr = deepcopy(m0)
    set_control!(mr, tracer_control(l), bg .+ 1.05 .* (tr0 .- bg))
    ref = copy(final_state(mr, nsteps).Prog.tracers[end])
    w = zeros(nTr, nV, nC)
    w[l, :, :] .= reshape(area ./ sum(area), 1, :)
    losses = Any["Region" => RegionTracerContent(dev_like(m0, mask), l),
                 "Misfit" => Misfit(:tracers, ref, dev_like(m0, w))]
    if corr !== nothing
        la, lb, a, b = corr
        wc = repeat(reshape(area ./ sum(area), 1, :), nV, 1)
        push!(losses, "CorrMix" => CorrMix(dev_like(m0, wc), a, b, la, lb))
    end
    return losses, ind
end

# ===========================================================================
# controls
# ===========================================================================

"""
    CorrControl(name, la, lb, a, b, x0)

The initial tracer `la` with tracer `lb` tied to it by `φ_lb = a φ_la² + b`
(the correlated-tracers initial condition): setting the control sets both, and
its gradient is ``g_{la} + (2 a φ_{la}) g_{lb}`` (chain rule through the
relation; `x0` = the base φ_la).
"""
struct CorrControl
    name::String
    kind::Symbol
    la::Int
    lb::Int
    a::Float64
    b::Float64
    x0::Array{Float64, 2}
end
CorrControl(name, la, lb, a, b, x0) = CorrControl(name, :corr, la, lb, a, b, x0)

control_value(m, c::CorrControl) = host(m.Prog.tracers[end])[c.la, :, :]
function set_control!(m, c::CorrControl, x)
    for t in m.Prog.tracers
        a = host(t)
        a[c.la, :, :] .= x
        a[c.lb, :, :] .= c.a .* x .^ 2 .+ c.b
        copyto!(t, a)
    end
    return m
end
control_grad(dm, c::CorrControl) =
    sum(host(t)[c.la, :, :] .+ 2 .* c.a .* c.x0 .* host(t)[c.lb, :, :] for t in dm.Prog.tracers)
direction(rng, m, c::CorrControl) = shape_direction(rng, m, tracer_control(c.la))

"""
    tracer_controls(m, l) -> Vector

Initial tracer `l`, and the initial normal velocity when the velocity is not
overwritten by an analytic prescribed flow (merry_go_round, cosine_bell,
rotation_2d: all momentum tendencies are off, so the initial velocity is the
transporting velocity of the whole run). The analytic NonDivergent/Divergent
flows (`prescribe_velocity_kernel!`) have no parameter to differentiate.
"""
function tracer_controls(m, l)
    pv = prescribed_velocity(m)
    ctl = Any[tracer_control(l)]
    (pv === nothing || pv === UO.PrescribeInit) && push!(ctl, ADPolaris.CTL_U)
    return ctl
end

# ===========================================================================
# switch log of the FCT limiters
# ===========================================================================
#
# The Taylor tests of the limited configurations need to know when a perturbed
# run takes a different branch of a min/max/clamp than the base run (then
# J(x + εd) - J(x) - ε<g,d> is not O(ε²)). Logged by running the primal with
# copies of the FCT schemes (`LoggedFCTHorz`, `LoggedFCTVert{O}`) that call the
# same kernels in the same order (the primal is bitwise the same) and, after
# the kernels, encode on the host for every logged tracer, layer and cell/edge:
# horizontal FCT: which neighbour gives the local max and min (or a tie; only
# where the in/out factor that uses it is not clamped), and per
# edge with a significant antidiffusive flux its sign, which of the two scale
# factors the rescaling compares is smaller (or a tie) and the clamp regime (0,
# interior, 1) of that one, and the sign of the thickness flux (upwind and
# third-order branches); vertical FCT: the same for the column limiter and its interfaces,
# with the sign of the vertical velocity. Ties and insignificant fluxes are
# judged with round-off guards (SW_TIE_REL, SW_FLUX_REL). A "site" is one
# encoded entry; a switch is a site whose code differs from the base run.

abstract type LoggedFCTHorz <: TT.HorzTracerAdvection end
abstract type LoggedFCTVert{O} <: TT.VertTracerAdvection end

"""
    SwitchLog(tracers)

State of the switch log: the tracer indices logged, the recorded codes of the
base run (one vector per tracer-tendency call), and in compare mode the number
of differing sites and of calls with a difference.
"""
mutable struct SwitchLog
    ltr::Vector{Int}
    record::Bool
    rec::Vector{Vector{UInt16}}
    i::Int
    nsw::Int
    ncall_sw::Int
    nsites::Int
    first_call::Int
end
SwitchLog(ltr) = SwitchLog(collect(Int, ltr), true, Vector{UInt16}[], 0, 0, 0, 0, 0)
const SLOG = Ref{Any}(nothing)

_h(x) = x isa Array ? x : Array(x)
# clamp regime of a limiter factor in [0, 1] (0, interior, 1) and which of two
# factors is smaller, with the round-off guard SW_FACTOR_TOL (defined below)
_reg(v) = v <= SW_FACTOR_TOL ? 0 : v >= 1.0 - SW_FACTOR_TOL ? 2 : 1
_sgn(v) = v > 0 ? 2 : v < 0 ? 0 : 1
_sel(a, b) = a < b - SW_FACTOR_TOL ? 1 : a > b + SW_FACTOR_TOL ? 2 : 0

function _logsig!(sig::Vector{UInt16})
    L = SLOG[]
    L === nothing && return
    L.i += 1
    if L.record
        push!(L.rec, sig)
    else
        ref = L.rec[L.i]
        n = 0
        @inbounds for j in eachindex(sig)
            n += ref[j] != sig[j]
        end
        L.nsw += n; L.nsites += length(sig)
        if n > 0
            L.ncall_sw += 1
            L.first_call == 0 && (L.first_call = L.i)
        end
    end
    return
end

function TT.horizontal_tracer_advection!(Tend, Prog, Diag, Mesh, dt, ::Type{LoggedFCTHorz};
                                         nthreads=UO.DEFAULT_NTHREADS)
    # the body of horizontal_tracer_advection!(.., FCTHorzTracerAdv), with the log
    tend = Tend.tendTracers
    backend = KA.get_backend(tend)
    S = Tend.tracerScratch
    T = Mesh.Transport
    PrimaryCells = Mesh.HorzMesh.PrimaryCells; Edges = Mesh.HorzMesh.Edges
    VNT, VNV, VME = TT._sizes(Mesh, tend)
    nC, nE = PrimaryCells.nCells, Edges.nEdges
    tracers = Prog.tracers[end]
    h = Prog.layerThickness[end]
    F = Diag.thicknessFlux
    TT.tracer_hprov!(backend, nthreads)(
        S.hProv, S.hProvInv, h, F, PrimaryCells.nEdgesOnCell, PrimaryCells.edgesOnCell,
        PrimaryCells.edgeSignOnCell, Edges.dvEdge, PrimaryCells.areaCell, dt, VNV, VME,
        ndrange=(nC, Mesh.VertMesh.nVertLevels))
    nV = Mesh.VertMesh.nVertLevels
    TT.fct_minmax!(backend, nthreads)(
        S.tracerMin, S.tracerMax, tracers, PrimaryCells.nEdgesOnCell, PrimaryCells.cellsOnCell,
        VNT, VME, ndrange=(nC, nV))
    TT.fct_edge_flux!(backend, nthreads)(
        S.hoFlux, S.loFlux, tracers, F, Edges.cellsOnEdge, Edges.boundaryEdge, Edges.dvEdge,
        T.nAdvCellsForEdge, T.advCellsForEdge, T.advCoefs, T.advCoefs3rd,
        T.advMaskHighOrder, T.coef3rd, VNT, Val(size(T.advCellsForEdge, 1)),
        ndrange=(nE, nV))
    TT.fct_flux_in_out!(backend, nthreads)(
        S.work, S.flxIn, S.flxOut, tracers, h, S.hProvInv, S.loFlux, S.hoFlux,
        S.tracerMin, S.tracerMax, PrimaryCells.nEdgesOnCell, PrimaryCells.edgesOnCell,
        PrimaryCells.edgeSignOnCell, PrimaryCells.areaCell, Edges.boundaryEdge, dt,
        VNT, VME, ndrange=(nC, nV))
    if SLOG[] !== nothing
        KA.synchronize(backend)
        _logsig!(_horz_codes(SLOG[].ltr, _h(tracers), _h(S.hoFlux), _h(S.flxIn), _h(S.flxOut),
                             _h(F), _h(PrimaryCells.nEdgesOnCell), _h(PrimaryCells.cellsOnCell),
                             _h(Edges.cellsOnEdge), _h(Edges.boundaryEdge)))
    end
    TT.fct_rescale!(backend, nthreads)(
        S.hoFlux, S.flxIn, S.flxOut, Edges.cellsOnEdge, Edges.boundaryEdge, VNT, VNV,
        ndrange=(nE, nV))
    TT.fct_accumulate!(backend, nthreads)(
        tend, S.work, S.hoFlux, PrimaryCells.nEdgesOnCell, PrimaryCells.edgesOnCell,
        PrimaryCells.edgeSignOnCell, PrimaryCells.areaCell, Edges.boundaryEdge,
        VNT, VME, ndrange=(nC, nV))
    return nothing
end

# Round-off guards: a branch whose arguments differ only at round-off does not
# change J beyond round-off, so it is not logged as a switch. Two tracer values
# within SW_TIE_REL x max|φ| are a tie; an antidiffusive flux below
# SW_FLUX_REL x max|flux| is insignificant (its edge/interface is coded 0 and
# nothing else is recorded for it: its sign, the rescaling's choice and the clamp
# regime of the factor it is scaled by only matter for a significant flux). Only
# the regime of the factor min() picks is recorded (the other one does not enter
# the derivative), unless the two tie.
# A limiter factor within SW_FACTOR_TOL of 0 or 1 counts as clamped there (in
# flat regions the factor is round-off / (FCT_EPS + tiny), e.g. 1e-7, and flips
# to 0 with any perturbation), and two factors closer than that as a tie.
const SW_TIE_REL = 1e-12
const SW_FLUX_REL = 1e-8
const SW_FACTOR_TOL = 1e-6

# The local max (min) of a cell enters J only through its in (out) factor, and
# only where that factor is unclamped and is the one the rescaling of some edge
# with a significant antidiffusive flux picks: `_pick!` marks those (rmax, rmin),
# and the neighbour choice of the max (min) is recorded only there (elsewhere a
# change of the argmax is no branch of J; recording it everywhere made the log
# flip with the clamp guard in flat regions).
function _pick!(rmax, rmin, li, k, f, sl, a, b, ca, cb, amax, bmax)
    # factors a (cell ca; a max factor if amax) and b (cell cb), sl = _sel(a, b)
    if sl != 2 && _reg(a) == 1
        amax ? (rmax[li, k, ca] = true) : (rmin[li, k, ca] = true)
    end
    if sl != 1 && _reg(b) == 1
        bmax ? (rmax[li, k, cb] = true) : (rmin[li, k, cb] = true)
    end
    return nothing
end

function _horz_codes(ltr, tr, hi, fin, fout, F, nEoC, coc, coe, bnd)
    nV, nC = size(tr, 2), size(tr, 3)
    nE = size(hi, 3)
    nl = length(ltr)
    tieτ = SW_TIE_REL * maximum(l -> maximum(abs, view(tr, l, :, :)), ltr)
    fluxτ = SW_FLUX_REL * maximum(l -> maximum(abs, view(hi, l, :, :)), ltr)
    sig = Vector{UInt16}(undef, nl * nV * (nC + nE))
    rmax = falses(nl, nV, nC); rmin = falses(nl, nV, nC)
    # edges: sign of the antidiffusive flux, the two scale factors fct_rescale!
    # compares (their clamp regimes and which is smaller), sign of the thickness flux
    j = nl * nV * nC
    @inbounds for e in 1:nE, k in 1:nV, (li, l) in enumerate(ltr)
        j += 1
        f = hi[l, k, e]
        if bnd[e] == 1 || abs(f) <= fluxτ
            sig[j] = 0
            continue
        end
        c1 = coe[1, e]; c2 = coe[2, e]
        # f > 0: min(fout[c1], fin[c2]); f < 0: min(fin[c1], fout[c2])
        a, b = f > 0 ? (fout[l, k, c1], fin[l, k, c2]) : (fin[l, k, c1], fout[l, k, c2])
        sl = _sel(a, b)
        _pick!(rmax, rmin, li, k, f, sl, a, b, c1, c2, f < 0, f > 0)
        sig[j] = UInt16(1 + _sgn(f) + 3 * sl + 9 * _sgn(F[k, e]) + 27 * _reg(sl == 2 ? b : a))
    end
    # cells: which neighbour gives the local max and min (fct_minmax!), or a tie
    j = 0
    @inbounds for c in 1:nC, k in 1:nV, (li, l) in enumerate(ltr)
        t0 = tr[l, k, c]
        vmax = t0; imax = 0; tmax = false
        vmin = t0; imin = 0; tmin = false
        for i in 1:nEoC[c]
            cc = coc[i, c]
            cc == 0 && continue
            v = tr[l, k, cc]
            if v > vmax + tieτ
                vmax = v; imax = i; tmax = false
            elseif v >= vmax - tieτ
                tmax = true; vmax = max(v, vmax)
            end
            if v < vmin - tieτ
                vmin = v; imin = i; tmin = false
            elseif v <= vmin + tieτ
                tmin = true; vmin = min(v, vmin)
            end
        end
        cmax = rmax[li, k, c] ? (tmax ? 15 : imax) : 14
        cmin = rmin[li, k, c] ? (tmin ? 15 : imin) : 14
        j += 1
        sig[j] = UInt16(1 + cmax + 16 * cmin)
    end
    return sig
end

function TT.vertical_tracer_advection!(Tend, Prog, Diag, Mesh, dt, ::Type{LoggedFCTVert{O}},
                                       pv::Val; nthreads=UO.DEFAULT_NTHREADS) where {O}
    TT.vertical_tracer_advection!(Tend, Prog, Diag, Mesh, dt, TT.FCTVertTracerAdv{O}, pv;
                                  nthreads=nthreads)
    if SLOG[] !== nothing && Mesh.VertMesh.nVertLevels > 1
        S = Tend.tracerScratch
        KA.synchronize(KA.get_backend(S.vertFlux))
        _logsig!(_vert_codes(SLOG[].ltr, _h(S.provTracers), _h(S.vertFlux), _h(S.vertVelocity),
                             _h(S.flxIn), _h(S.flxOut)))
    end
    return nothing
end

function _vert_codes(ltr, tr, flx, w, fin, fout)
    nV, nC = size(tr, 2), size(tr, 3)
    nl = length(ltr)
    tieτ = SW_TIE_REL * maximum(l -> maximum(abs, view(tr, l, :, :)), ltr)
    fluxτ = SW_FLUX_REL * maximum(l -> maximum(abs, view(flx, l, :, :)), ltr)
    sig = Vector{UInt16}(undef, nl * nV * nC)
    # interface k (top of layer k), if its antidiffusive flux is significant: its
    # sign, the two factors the rescaling compares (regimes, the smaller), the
    # sign of w (upwind and third-order branches); marks the max/min that matter
    code_i = zeros(Int, nl, nV, nC)
    rmax = falses(nl, nV, 1); rmin = falses(nl, nV, 1)
    j = 0
    @inbounds for c in 1:nC
        fill!(rmax, false); fill!(rmin, false)
        for k in 2:nV, (li, l) in enumerate(ltr)
            f = flx[l, k, c]
            abs(f) > fluxτ || continue
            # f > 0: min(fout[k], fin[k-1]); f < 0: min(fout[k-1], fin[k])
            a, b = f > 0 ? (fout[l, k, c], fin[l, k - 1, c]) : (fout[l, k - 1, c], fin[l, k, c])
            sl = _sel(a, b)
            if sl != 2 && _reg(a) == 1
                rmin[li, f > 0 ? k : k - 1, 1] = true
            end
            if sl != 1 && _reg(b) == 1
                rmax[li, f > 0 ? k - 1 : k, 1] = true
            end
            code_i[li, k, c] = 1 + _sgn(f) + 3 * sl + 9 * _sgn(w[k, c]) + 27 * _reg(sl == 2 ? b : a)
        end
        for k in 1:nV, (li, l) in enumerate(ltr)
            # the column max/min over layers k-1, k, k+1 (vert_fct_tend!), or a tie
            t = tr[l, k, c]
            smax = 0; smin = 0; vmax = t; vmin = t
            for (kk, code) in ((k - 1, 1), (k + 1, 2))
                (kk < 1 || kk > nV) && continue
                v = tr[l, kk, c]
                if v > vmax + tieτ
                    vmax = v; smax = code
                elseif v >= vmax - tieτ
                    smax = 3; vmax = max(v, vmax)
                end
                if v < vmin - tieτ
                    vmin = v; smin = code
                elseif v <= vmin + tieτ
                    smin = 3; vmin = min(v, vmin)
                end
            end
            rmax[li, k, 1] || (smax = 0)
            rmin[li, k, 1] || (smin = 0)
            j += 1
            sig[j] = UInt16(1 + smax + 4 * smin + 16 * code_i[li, k, c])
        end
    end
    return sig
end

_logged(::Type{TT.FCTHorzTracerAdv}) = LoggedFCTHorz
_logged(::Type{TT.FCTVertTracerAdv{O}}) where {O} = LoggedFCTVert{O}
_logged(x) = x

"""
    with_switch_log(m) -> model

`m` (sharing every array) with its FCT schemes replaced by the logged copies;
stepping it gives bitwise the same states and, while `ADTracers.SLOG[]` holds a
[`SwitchLog`](@ref), records or compares the limiter branches. A model without
FCT is returned unchanged (nothing to log)."""
function with_switch_log(m::OceanModel{TS}) where {TS}
    ph = m.physics
    haskey(ph, :tracerHorzAdv) || return m
    ph2 = merge(ph, (tracerHorzAdv=_logged(ph.tracerHorzAdv),
                     tracerVertAdv=_logged(get(ph, :tracerVertAdv, TT.NoVertTracerAdv))))
    return OceanModel(TS, m.Prog, m.Diag, m.Tend, m.Mesh, m.dt; viscDel2=m.viscDel2,
                      simTime=m.simTime, physics=ph2)
end

"true if the model has an FCT limiter (horizontal or vertical)"
function has_fct(m)
    v = get(m.physics, :tracerVertAdv, nothing)
    return get(m.physics, :tracerHorzAdv, nothing) === TT.FCTHorzTracerAdv ||
           (v isa Type && v <: TT.FCTVertTracerAdv)
end

"""
    record_switches!(m0, nsteps, loss, ltr) -> (SwitchLog, J)

Run the base case with the switch log recording; returns the log (left in
compare mode) and the loss value."""
function record_switches!(m0, nsteps, loss, ltr)
    L = SwitchLog(ltr)
    SLOG[] = L
    J = try
        ocn_loss_value(with_switch_log(deepcopy(m0)), nsteps; loss=loss)
    finally
        SLOG[] = nothing
    end
    L.record = false
    return L, J
end

"""
    switch_J(L, nsteps, loss; counts) -> function

`Jfun` for `ADPolaris.taylor_control`: the loss of a perturbed model run with
the switch log comparing against `L`; returns `(J, switched)` and pushes
`(nswitch sites, ncalls with a switch, nsites, first call with a switch)` to
`counts`."""
function switch_J(L::SwitchLog, nsteps, loss; counts=Any[])
    return function (m)
        L.i = 0; L.nsw = 0; L.ncall_sw = 0; L.nsites = 0; L.first_call = 0
        SLOG[] = L
        J = try
            ocn_loss_value(with_switch_log(m), nsteps; loss=loss)
        finally
            SLOG[] = nothing
        end
        push!(counts, (L.nsw, L.ncall_sw, L.nsites, L.first_call))
        return (J, L.nsw > 0)
    end
end

# ===========================================================================
# dot tests
# ===========================================================================

"""
    dot_tracer(m0, c, nsteps, w, g, d; label) -> NamedTuple

Forward/reverse dot test for the initial-tracer (or initial-velocity) control `c`: the forward-mode
tangent of the final tracers along `d` (`ocn_run_loop_fwd!`) against the
gradient `g` (host) of `WeightedSum(:tracers, w)` (`w` host)."""
function dot_tracer(m0, c, nsteps, w, g, d; label="")
    m = deepcopy(m0); dm = ocn_init_shadows(m)
    if c.kind === :u
        foreach(u -> copyto!(u, d), dm.Prog.normalVelocity)
    else
        l = ADPolaris._trindex(c)
        for t in dm.Prog.tracers
            a = host(t); a[l, :, :] .= d; copyto!(t, a)
        end
    end
    t0 = time()
    ocn_run_loop_fwd!(m, dm, nsteps)
    KA.synchronize(KA.get_backend(m.Prog.ssh[end]))
    tf = time() - t0
    r = dot_test(host(dm.Prog.tracers[end]), w, d, g; label="$label, tracers, d/d $(c.name)")
    return merge(r, (forward_s=tf,))
end

"""
    linear_dot(m0, l, nsteps, y, g, x; label) -> NamedTuple

For a linear tracer map A (order-2 fluxes, no limiter, the tracer does not
change the flow): <A x, y> from a PRIMAL run with initial tracer `l` = `x`,
against <x, Aᵀ y> with `g` the gradient of `WeightedSum(:tracers, w)` where w
holds `y` in tracer `l` (and zeros elsewhere)."""
function linear_dot(m0, l, nsteps, y, g, x; label="")
    m = set_control!(deepcopy(m0), tracer_control(l), x)
    mf = final_state(m, nsteps)
    Ax = host(mf.Prog.tracers[end])[l, :, :]
    return dot_test(Ax, y, x, g; label="$label, <Ax,y> vs <x,Aᵀy> (primal), tracer $l")
end

# ===========================================================================
# backward transport
# ===========================================================================

"""
    backward_transport_check(m0, nsteps, l, ind; label) -> NamedTuple

The adjoint of J = Σ_{k,c} A_c h^N_{k,c} ind_{k,c} φ^N_{l,k,c} (tracer `l` in the
region weight `ind` at the final time) against the backward transport of `ind`:
per unit volume, ψ_adj = (∂J/∂φ⁰) / (A h⁰) should resemble ψ_rev, the tracer
of a forward run started from φ = ind with the velocity reversed (u → -u). They
agree exactly when the discrete operator weighted by A h is skew-symmetric
(constant h, discretely divergence-free flux, centred fluxes); the differences
measure how far the discrete adjoint is from the reverse-time scheme. Returns
the norms of the difference (area- and thickness-weighted 2-norm, relative to
‖ψ_rev‖, and the max norm relative to max |ind|), the fields, and the times.
Only for a velocity that stays at its initial value (no analytic prescription).
"""
function backward_transport_check(m0, nsteps, l, ind; label="")
    pv = prescribed_velocity(m0)
    (pv === nothing || pv === UO.PrescribeInit) ||
        error("backward transport check needs a steady velocity (got $pv)")
    area = host(m0.Mesh.HorzMesh.PrimaryCells.areaCell)
    h0 = host(m0.Prog.layerThickness[end])
    mf = final_state(m0, nsteps)
    hN = host(mf.Prog.layerThickness[end])
    nTr, nV, nC = size(m0.Prog.tracers[end])
    w = zeros(nTr, nV, nC)
    w[l, :, :] .= reshape(area, 1, :) .* hN .* ind
    loss = WeightedSum(:tracers, dev_like(m0, w))
    J, dm, ta = run_adjoint(m0, nsteps, loss; nsnaps=max(2, round(Int, sqrt(nsteps))))
    g = control_grad(dm, tracer_control(l))
    ψadj = g ./ (reshape(area, 1, :) .* h0)
    # reversed velocity, tracer l = ind
    mr = set_control!(deepcopy(m0), tracer_control(l), ind)
    foreach(u -> copyto!(u, -host(u)), mr.Prog.normalVelocity)
    t0 = time()
    mrf = final_state(mr, nsteps)
    tr = time() - t0
    ψrev = host(mrf.Prog.tracers[end])[l, :, :]
    wt = reshape(area, 1, :) .* h0
    nrm(x) = sqrt(sum(wt .* x .^ 2))
    d = ψadj .- ψrev
    rel2 = nrm(d) / nrm(ψrev)
    relmax = maximum(abs, d) / maximum(abs, ind)
    # how far each is from the initial region (the transport itself)
    move = nrm(ψrev .- ind) / nrm(ind)
    hvar = maximum(abs.(hN .- h0)) / maximum(abs, h0)
    @printf("BACKWARD %s: %d steps, J %.6e; |ψadj - ψrev|_2 / |ψrev|_2 = %.3e, max|ψadj - ψrev| / max ind = %.3e; |ψrev - ind| / |ind| = %.3e (transport); max|h^N - h^0|/max h = %.2e; mass ψadj %.6e ψrev %.6e (adjoint %.1f s, reverse run %.1f s)\n",
            label, nsteps, J, rel2, relmax, move, hvar, sum(wt .* ψadj), sum(wt .* ψrev), ta, tr)
    return (rel2=rel2, relmax=relmax, move=move, hvar=hvar, J=J, ψadj=ψadj, ψrev=ψrev,
            ind=ind, t_adjoint=ta, t_reverse=tr)
end

end # module ADTracers
