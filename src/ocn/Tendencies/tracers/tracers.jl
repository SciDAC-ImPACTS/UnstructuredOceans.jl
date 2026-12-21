module TracerTendency

# Tracer transport ported from Omega (components/omega/src):
#   - horizontal advection: ocn/TendencyTerms.h `TracerHorzAdvOnCell`
#     (operator() for the unlimited flux, FCT* methods for the flux-corrected
#     transport), driven as in ocn/Tendencies.cpp `computeTracerTendenciesOnly`;
#   - vertical advection: ocn/VertAdv.cpp (`computeVerticalPseudoVelocityImpl`,
#     `computeVerticalFluxes`, `computeStdVAdvTend`, `computeFCTVAdvTend`).
#
# Array layout: tracers (nTracers, nVertLevels, nCells); fluxes on edges
# (nTracers, nVertLevels, nEdges); interface quantities (.., nVertLevels+1, nCells)
# with interface k the top of layer k. Columns are full depth (the vertical mesh
# is stacked, see VerticalMesh); an edge with a missing neighbour cell is
# inactive (Omega MaxLayerEdgeTop = -1 there).
#
# The thickness flux on edges is `Diag.thicknessFlux` = h_e u (Omega
# FluxPseudoThickEdge * NormalTransportVelocity; centred h_e).
#
# AD notes: every loop has a static (Val) bound; missing neighbours are guarded
# with `if` (no `continue`); the time step is read from a 1-element device array.
# The FCT limiter and the 3rd-order upwind blend use min/max/clamp/copysign/abs.
# These are differentiated piecewise (the derivative of the branch that is
# active), which is what Enzyme does for them; at the switching points
# (e.g. a scale factor exactly at 0 or 1, a zero flux) the derivative is
# one-sided. Two switching points of the horizontal FCT limiter are given a
# deterministic derivative that does not depend on round-off (values unchanged,
# bitwise; see `fct_redirect`, `fct_factor`): ties in the local max/min of a cell
# (Enzyme would pick an operand by its position: max -> first, min -> second) and
# limiter factors within FCT_FACTOR_TOL of 0 or 1.

export compute_tracer_tendency!, HorzTracerAdvection, NoHorzTracerAdv, StdHorzTracerAdv,
       FCTHorzTracerAdv, VertTracerAdvection, NoVertTracerAdv, StdVertTracerAdv,
       FCTVertTracerAdv

using UnstructuredOceans: static_foreach, static_reduce
using UnPack
using KernelAbstractions
using UnstructuredOceans: TendencyVars, PrognosticVars, DiagnosticVars, Mesh, DEFAULT_NTHREADS

const KA = KernelAbstractions
const FCT_EPS = 1.0e-10   # Omega TracerHorzAdvOnCell::Eps and VertAdv::Eps
# derivative-only tolerances of the horizontal FCT limiter (values are not affected)
const FCT_TIE_REL = 1.0e-12     # candidates within FCT_TIE_REL |max| of the local max/min tie
const FCT_FACTOR_TOL = 1.0e-6   # a limiter factor this close to 0 or 1 counts as clamped

"""Horizontal tracer advection scheme (compile-time choice)."""
abstract type HorzTracerAdvection end
"""No horizontal tracer advection (`TracerHorzAdvTendencyEnable = false`)."""
abstract type NoHorzTracerAdv <: HorzTracerAdvection end
"""Unlimited 2nd/3rd/4th-order flux (Omega `TracerHorzAdvOnCell::operator()`)."""
abstract type StdHorzTracerAdv <: HorzTracerAdvection end
"""Flux-corrected transport (`HorzTracerFluxLimiterEnable = true`, order 3 or 4)."""
abstract type FCTHorzTracerAdv <: HorzTracerAdvection end

"""Vertical tracer advection scheme (compile-time choice)."""
abstract type VertTracerAdvection end
"""No vertical tracer advection (disabled, or a single layer)."""
abstract type NoVertTracerAdv <: VertTracerAdvection end
"""Unlimited vertical flux of order `O` = 2, 3 or 4 (Omega `VertAdvOption::Standard`)."""
abstract type StdVertTracerAdv{O} <: VertTracerAdvection end
"""Flux-corrected vertical transport with high-order flux of order `O` (Omega `VertAdvOption::FCT`)."""
abstract type FCTVertTracerAdv{O} <: VertTracerAdvection end

vert_order(::Type{StdVertTracerAdv{O}}) where {O} = O
vert_order(::Type{FCTVertTracerAdv{O}}) where {O} = O

"""
    compute_tracer_tendency!(Tend, Prog, Diag, Mesh, dt;
                             horizontal=StdHorzTracerAdv, vertical=NoVertTracerAdv,
                             projDt=Val(1.0), nthreads)

Fill `Tend.tendTracers` with the thickness-weighted tracer tendency
``\\partial_t(h\\phi)`` at the current stage state (`Prog.tracers[end]`,
`Prog.layerThickness[end]`, `Diag.thicknessFlux`), following Omega
`Tendencies::computeTracerTendenciesOnly`: horizontal advection, then (for the
FCT vertical scheme) the provisional tracers after horizontal advection, then
vertical advection. `dt` is the full time step (1-element device array): Omega's
limiters use it in every Runge-Kutta stage. `projDt` is the stage projection
fraction of the time step (Omega `RKProj`) used in the vertical transport
velocity's ALE term.
"""
function compute_tracer_tendency!(Tend::TendencyVars, Prog::PrognosticVars,
                                  Diag::DiagnosticVars, Mesh::Mesh, dt;
                                  horizontal::Type{<:HorzTracerAdvection}=StdHorzTracerAdv,
                                  vertical::Type{<:VertTracerAdvection}=NoVertTracerAdv,
                                  projDt::Val=Val(1.0),
                                  fctDeriv::Val=Val(nothing),
                                  nthreads=DEFAULT_NTHREADS)
    tend = Tend.tendTracers
    nTr = size(tend, 1)
    nTr == 0 && return nothing
    backend = KA.get_backend(tend)
    nCells = Mesh.HorzMesh.PrimaryCells.nCells
    zero3!(backend, nthreads)(tend, ndrange=length(tend))
    # fctDeriv is passed on only when set, so that advection types defined outside the
    # package (methods without the keyword, e.g. in the tests) keep working with Stock.
    fdkw = fctDeriv isa Val{nothing} ? (;) : (; fctDeriv=fctDeriv)
    horizontal_tracer_advection!(Tend, Prog, Diag, Mesh, dt, horizontal; nthreads=nthreads, fdkw...)
    vertical_tracer_advection!(Tend, Prog, Diag, Mesh, dt, vertical, projDt; nthreads=nthreads, fdkw...)
    return nothing
end

@kernel function zero3!(a)
    i = @index(Global, Linear)
    @inbounds a[i] = 0.0
end

# common static sizes
_sizes(Mesh, tend) = (Val(size(tend, 1)), Val(Mesh.VertMesh.nVertLevels),
                      Val(size(Mesh.HorzMesh.PrimaryCells.edgesOnCell, 1)))

# ---------------------------------------------------------------------------
# Horizontal advection
# ---------------------------------------------------------------------------

horizontal_tracer_advection!(Tend, Prog, Diag, Mesh, dt, ::Type{NoHorzTracerAdv};
                             nthreads=DEFAULT_NTHREADS, fctDeriv::Val=Val(nothing)) = nothing

function horizontal_tracer_advection!(Tend, Prog, Diag, Mesh, dt, ::Type{StdHorzTracerAdv};
                                      nthreads=DEFAULT_NTHREADS, fctDeriv::Val=Val(nothing))
    tend = Tend.tendTracers
    backend = KA.get_backend(tend)
    S = Tend.tracerScratch
    T = Mesh.Transport
    @unpack PrimaryCells, Edges = Mesh.HorzMesh
    VNT, VNV, VME = _sizes(Mesh, tend)
    tracers = Prog.tracers[end]

    tracer_hadv_flux_edge!(backend, nthreads)(
        S.hoFlux, tracers, Diag.thicknessFlux, Edges.cellsOnEdge, Edges.boundaryEdge,
        Edges.dvEdge, T.nAdvCellsForEdge, T.advCellsForEdge, T.advCoefs, T.advCoefs3rd,
        T.advMaskHighOrder, T.coef3rd, VNT, Val(size(T.advCellsForEdge, 1)),
        ndrange=(Edges.nEdges, Mesh.VertMesh.nVertLevels))
    tracer_flux_div_cell!(backend, nthreads)(
        tend, S.hoFlux, PrimaryCells.nEdgesOnCell, PrimaryCells.edgesOnCell,
        PrimaryCells.edgeSignOnCell, PrimaryCells.areaCell, Edges.boundaryEdge,
        VNT, VME, ndrange=(PrimaryCells.nCells, Mesh.VertMesh.nVertLevels))
    return nothing
end

# Omega TracerHorzAdvOnCell::operator()(Team, L, IEdge, ...): 2nd-order centred
# flux where the high-order mask is 0, high-order (coefficient) flux elsewhere.
# One thread per (edge, level); the tracer and stencil loops are unrolled
# (static_foreach / static_reduce): a loop left in the kernel made Enzyme's
# augmented forward kernel device-malloc its cache in every thread (the dominant
# GPU adjoint cost). Same operations in the same order as the former
# per-edge loops over k, l, i.
@kernel function tracer_hadv_flux_edge!(hoFlux, tr, flux, cellsOnEdge,
                                        boundaryEdge, dvEdge,
                                        nAdv, advCells, coefs,
                                        coefs3, mask, coef3rd,
                                        ::Val{NT}, ::Val{MA}) where {NT, MA}
    e, k = @index(Global, NTuple)
    @inbounds if boundaryEdge[e] != 1
        c1 = cellsOnEdge[1, e]
        c2 = cellsOnEdge[2, e]
        n = nAdv[e]
        dv = dvEdge[e]
        c3 = coef3rd[1]
        f = flux[k, e]
        m = mask[k, e]
        sgn = copysign(1.0, f)
        static_foreach(hadv_flux_tracer!, Val(NT), e, k, c1, c2, n, dv, c3, f, m, sgn,
                       hoFlux, tr, advCells, coefs, coefs3, Val(MA))
    else
        static_foreach(hadv_flux_zero!, Val(NT), e, k, hoFlux)
    end
end

@inline function hadv_flux_tracer!(l, e, k, c1, c2, n, dv, c3, f, m, sgn, hoFlux, tr,
                                   advCells, coefs, coefs3, ::Val{MA}) where {MA}
    @inbounds acc = dv * 0.5 * f * (1.0 - m) * (tr[l, k, c2] + tr[l, k, c1])
    acc = static_reduce(hadv_flux_term, acc, Val(MA), l, e, k, n, c3, f, m, sgn, tr,
                        advCells, coefs, coefs3)
    @inbounds hoFlux[l, k, e] = acc
    return nothing
end

@inline function hadv_flux_term(i, acc, l, e, k, n, c3, f, m, sgn, tr, advCells, coefs,
                                coefs3)
    if i <= n
        @inbounds c = advCells[i, e]
        @inbounds acc += (coefs[i, e] + c3 * sgn * coefs3[i, e]) * f * tr[l, k, c] * m
    end
    return acc
end

@inline function hadv_flux_zero!(l, e, k, hoFlux)
    @inbounds hoFlux[l, k, e] = 0.0
    return nothing
end

# Omega TracerHorzAdvOnCell::operator()(Team, Tend, L, ICell): tend += Σ s_e F_e / A.
# One thread per (cell, level); edge and tracer loops unrolled (see
# tracer_hadv_flux_edge!). Each tend[l, k, c] gets the same sum in the same order.
@kernel function tracer_flux_div_cell!(tend, flx, nEdgesOnCell,
                                       edgesOnCell, edgeSignOnCell,
                                       areaCell, boundaryEdge,
                                       ::Val{NT}, ::Val{ME}) where {NT, ME}
    c, k = @index(Global, NTuple)
    @inbounds begin
        invA = 1.0 / areaCell[c]
        nE = nEdgesOnCell[c]
        static_foreach(flux_div_edge!, Val(ME), c, k, nE, invA, tend, flx, edgesOnCell,
                       edgeSignOnCell, boundaryEdge, Val(NT))
    end
end

@inline function flux_div_edge!(i, c, k, nE, invA, tend, flx, edgesOnCell, edgeSignOnCell,
                                boundaryEdge, ::Val{NT}) where {NT}
    @inbounds e = edgesOnCell[i, c]
    if i <= nE && e != 0
        @inbounds if boundaryEdge[e] != 1
            s = edgeSignOnCell[i, c] * invA
            static_foreach(flux_div_tracer!, Val(NT), c, k, e, s, tend, flx)
        end
    end
    return nothing
end

@inline function flux_div_tracer!(l, c, k, e, s, tend, flx)
    @inbounds tend[l, k, c] += s * flx[l, k, e]
    return nothing
end

function horizontal_tracer_advection!(Tend, Prog, Diag, Mesh, dt, ::Type{FCTHorzTracerAdv};
                                      nthreads=DEFAULT_NTHREADS, fctDeriv::Val=Val(nothing))
    tend = Tend.tendTracers
    backend = KA.get_backend(tend)
    S = Tend.tracerScratch
    T = Mesh.Transport
    @unpack PrimaryCells, Edges = Mesh.HorzMesh
    VNT, VNV, VME = _sizes(Mesh, tend)
    nC, nE = PrimaryCells.nCells, Edges.nEdges
    tracers = Prog.tracers[end]
    h = Prog.layerThickness[end]
    F = Diag.thicknessFlux

    # FCTProvisionaLayerThicknesses
    tracer_hprov!(backend, nthreads)(
        S.hProv, S.hProvInv, h, F, PrimaryCells.nEdgesOnCell, PrimaryCells.edgesOnCell,
        PrimaryCells.edgeSignOnCell, Edges.dvEdge, PrimaryCells.areaCell, dt, VNV, VME,
        ndrange=(nC, Mesh.VertMesh.nVertLevels))
    # FCTTracerCurFill + FCTTracerMinMax
    nV = Mesh.VertMesh.nVertLevels
    fct_minmax!(backend, nthreads)(
        S.tracerMin, S.tracerMax, tracers, PrimaryCells.nEdgesOnCell, PrimaryCells.cellsOnCell,
        VNT, VME, fctDeriv, ndrange=(nC, nV))
    # FCTHighAndLowOrderFlux
    fct_edge_flux!(backend, nthreads)(
        S.hoFlux, S.loFlux, tracers, F, Edges.cellsOnEdge, Edges.boundaryEdge, Edges.dvEdge,
        T.nAdvCellsForEdge, T.advCellsForEdge, T.advCoefs, T.advCoefs3rd,
        T.advMaskHighOrder, T.coef3rd, VNT, Val(size(T.advCellsForEdge, 1)),
        ndrange=(nE, nV))
    # FCTFluxInOut
    fct_flux_in_out!(backend, nthreads)(
        S.work, S.flxIn, S.flxOut, tracers, h, S.hProvInv, S.loFlux, S.hoFlux,
        S.tracerMin, S.tracerMax, PrimaryCells.nEdgesOnCell, PrimaryCells.edgesOnCell,
        PrimaryCells.edgeSignOnCell, PrimaryCells.areaCell, Edges.boundaryEdge, dt,
        VNT, VME, fctDeriv, ndrange=(nC, nV))
    # FCTRescaleHighOrderFlux
    fct_rescale!(backend, nthreads)(
        S.hoFlux, S.flxIn, S.flxOut, Edges.cellsOnEdge, Edges.boundaryEdge, VNT, VNV,
        S.loFlux, fctDeriv, ndrange=(nE, nV))
    # FCTAccumulateHighOrderFlux
    fct_accumulate!(backend, nthreads)(
        tend, S.work, S.hoFlux, PrimaryCells.nEdgesOnCell, PrimaryCells.edgesOnCell,
        PrimaryCells.edgeSignOnCell, PrimaryCells.areaCell, Edges.boundaryEdge,
        VNT, VME, ndrange=(nC, nV))
    return nothing
end

# Provisional thickness after the horizontal thickness flux over a full step
# (Omega FCTProvisionaLayerThicknesses / PseudoThicknessAuxVars::computeVarsOnCells)
# One thread per (cell, level), edge loop unrolled (see tracer_hadv_flux_edge!).
@kernel function tracer_hprov!(hProv, hProvInv, h, flux, nEdgesOnCell,
                               edgesOnCell, edgeSignOnCell, dvEdge,
                               areaCell, dt, ::Val{NV}, ::Val{ME}) where {NV, ME}
    c, k = @index(Global, NTuple)
    @inbounds begin
        dtInvA = dt[1] / areaCell[c]
        nE = nEdgesOnCell[c]
        hp = h[k, c]
        hp = static_reduce(tracer_hprov_term, hp, Val(ME), c, k, nE, dtInvA, flux,
                           edgesOnCell, edgeSignOnCell, dvEdge)
        hProv[k, c] = hp
        hProvInv[k, c] = 1.0 / hp
    end
end

@inline function tracer_hprov_term(i, hp, c, k, nE, dtInvA, flux, edgesOnCell,
                                   edgeSignOnCell, dvEdge)
    @inbounds e = edgesOnCell[i, c]
    if i <= nE && e != 0
        @inbounds hp += dtInvA * dvEdge[e] * edgeSignOnCell[i, c] * flux[k, e]
    end
    return hp
end

# FCT kernels: one thread per (cell or edge, level); tracer and neighbour loops
# unrolled (see tracer_hadv_flux_edge!: a loop left in the kernel makes the GPU
# augmented forward device-malloc its cache). Same operations per output as the
# former per-cell/per-edge loops.
@kernel function fct_minmax!(tmin, tmax, tr, nEdgesOnCell, cellsOnCell,
                             ::Val{NT}, ::Val{ME}, ::Val{FD}=Val(nothing)) where {NT, ME, FD}
    c, k = @index(Global, NTuple)
    @inbounds nE = nEdgesOnCell[c]
    static_foreach(fct_minmax_tracer!, Val(NT), c, k, nE, tmin, tmax, tr, cellsOnCell, Val(ME),
                   Val(FD))
end

# relative tie tolerance of the bounds: stock FCT_TIE_REL, else the option's tol
fct_tie_rel(::Val{nothing}) = FCT_TIE_REL
fct_tie_rel(::Val{FD}) where {FD} = FD[2]

@inline function fct_minmax_tracer!(l, c, k, nE, tmin, tmax, tr, cellsOnCell,
                                    ::Val{ME}, fd::Val) where {ME}
    @inbounds lo = tr[l, k, c]
    hi = lo
    hi, lo = static_reduce(fct_minmax_term, (hi, lo), Val(ME), l, c, k, nE, tr, cellsOnCell)
    # derivative at ties: the mean of the tied candidates (values unchanged)
    @inbounds t0 = tr[l, k, c]
    τh = fct_tie_rel(fd) * abs(hi); τl = fct_tie_rel(fd) * abs(lo)
    th = abs(t0 - hi) <= τh; tl = abs(t0 - lo) <= τl
    acc = (ifelse(th, t0, 0.0), ifelse(th, 1.0, 0.0), ifelse(tl, t0, 0.0), ifelse(tl, 1.0, 0.0))
    sh, nh, sl, nl = static_reduce(fct_tie_term, acc, Val(ME), l, c, k, nE, tr, cellsOnCell,
                                   hi, lo, τh, τl)
    @inbounds tmin[l, k, c] = fct_redirect(lo, sl / nl)
    @inbounds tmax[l, k, c] = fct_redirect(hi, sh / nh)
    return nothing
end

@inline function fct_tie_term(i, acc, l, c, k, nE, tr, cellsOnCell, hi, lo, τh, τl)
    sh, nh, sl, nl = acc
    @inbounds cc = cellsOnCell[i, c]
    if i <= nE && cc != 0
        @inbounds v = tr[l, k, cc]
        th = abs(v - hi) <= τh; tl = abs(v - lo) <= τl
        sh += ifelse(th, v, 0.0); nh += ifelse(th, 1.0, 0.0)
        sl += ifelse(tl, v, 0.0); nl += ifelse(tl, 1.0, 0.0)
    end
    return (sh, nh, sl, nl)
end

# The identity, declared inactive for Enzyme in UnstructuredOceansEnzymeExt
# (EnzymeRules.inactive): a stop-gradient. @noinline so that the rule applies
# (Enzyme.ignore_derivatives is the identity inside GPU kernels with Enzyme 0.13.221).
@noinline fct_nodiff(x) = x

# The value x with the derivative of a (a = x up to the tie tolerance): x + (a - a),
# the a's that are subtracted carrying no derivative. A zero x is returned as is
# (x + 0.0 would turn -0.0 into +0.0). The value is x bitwise.
@inline fct_redirect(x, a) = ifelse(iszero(x), x, fct_nodiff(x) + (a - fct_nodiff(a)))

# A limiter factor min(1, max(0, s)); its derivative is zero where s is within
# FCT_FACTOR_TOL of 0 or 1 or beyond (clamped). Near-flat fields give
# s = round-off / (round-off + FCT_EPS), whose derivative ~ 1/FCT_EPS would
# otherwise be switched on or off by the sign of the round-off.
@inline fct_factor(s) = (v = min(1.0, max(0.0, s));
                         ifelse((s <= FCT_FACTOR_TOL) | (s >= 1.0 - FCT_FACTOR_TOL), fct_nodiff(v), v))

# ---------------------------------------------------------------------------
# Optional derivative rules of the FCT limiters (yaml `Advection: FCTDerivative`,
# off by default). Only derivatives change: every value is computed by the stock
# expression (bitwise on the CPU; on the GPU the Band/Frozen vertical kernel was seen to
# differ from stock at round-off, ~1e-11 after 16 overflow steps: the compiler's FMA
# contraction of the larger kernel). The Stock path is the former source verbatim.
# `FD` (a compile-time Val parameter of the FCT kernels):
#   nothing        stock: Omega's operations, differentiated piecewise (the M2
#                  horizontal kernels keep the fct_factor / fct_redirect tie rules);
#   (:band, tol)   kink band: a limiter factor s = Q / D (Q = tmax - tUp or
#                  tUp - tmin, D = the antidiffusive increment + FCT_EPS) carries
#                  its derivative with weight w = clamp((d - tau) / tau, 0, 1),
#                  d = min(Q, D - Q) the distance (tracer units) to the nearer kink
#                  (s = 0 or s = 1), tau = tol * max(|tmax|, |tmin|). So the factor
#                  is held constant within tau of a kink, which is where round-off
#                  decides the branch (in quiescent water D ~ FCT_EPS and the whole
#                  [0, 1] range is within tau), the exact derivative is kept beyond
#                  2 tau, and w is continuous in between. Also: ties in the bounds
#                  tmax / tmin within tau take the mean of the tied candidates'
#                  derivatives (fct_redirect), in the horizontal and vertical limiter;
#   (:frozen, tol) frozen limiter: no limiter factor carries a derivative (the
#                  linearisation with the limiter coefficients held at their
#                  forward values); bound ties as in :band.
# Both modes also treat the sign of an antidiffusive flux A that is round-off
# (|A| <= tol |upwind flux of the same edge|, i.e. uniform tracer in moving water):
# in the in/out sums max(0, A) / min(0, A) its derivative is split half and half
# (fct_pos / fct_neg), and in the rescale A * min(factors chosen by sign(A)) the
# derivative uses the smaller of the two candidate factors (fct_rescaled); both
# blend continuously back to the exact rule by 2 tol |upwind flux|.
# Residual: in quiescent cells the forward value of a factor is itself a round-off
# ratio (round-off / FCT_EPS, <= ~1e-4) and still multiplies dA in the derivative.
# ---------------------------------------------------------------------------
"""Parse `Advection: FCTDerivative` / `FCTDerivativeTol`: `nothing` (Stock) or `(mode, tol)`."""
function fct_deriv_option(A::AbstractDict)
    mode = lowercase(string(get(A, "FCTDerivative", "Stock")))
    mode == "stock" && return nothing
    mode in ("band", "frozen") ||
        error("Advection.FCTDerivative = $(get(A, "FCTDerivative", "")): expected Stock, Band or Frozen")
    tol = Float64(get(A, "FCTDerivativeTol", 1.0e-9))
    tol > 0 || error("Advection.FCTDerivativeTol must be > 0 (got $tol)")
    return (Symbol(mode), tol)
end

# limiter factor min(1, max(0, s)), s = num / den, with the derivative rule FD
@inline fct_limit(s, num, den, sc, ::Val{nothing}) = min(1.0, max(0.0, s))
@inline function fct_limit(s, num, den, sc, ::Val{FD}) where {FD}
    v = min(1.0, max(0.0, s))
    FD[1] === :frozen && return fct_nodiff(v)
    tau = FD[2] * sc + floatmin(Float64)
    d = min(num, den - num)
    w = min(1.0, max(0.0, (d - tau) / tau))
    # value: v + w * 0.0 = v (v >= +0.0); derivative: w dv
    return ifelse(w >= 1.0, v, fct_nodiff(v) + fct_nodiff(w) * (v - fct_nodiff(v)))
end
# x with the derivative of a, for any x (also -0.0, unlike fct_redirect): x - (a - a), the
# first a carrying no derivative; a - a = +0.0 for a finite a, and x - 0.0 is x bitwise
@inline fct_redirect0(x, a) = fct_nodiff(x) - (fct_nodiff(a) - a)

# rescaled antidiffusive flux f >= 0: f * min(op, ip) (out of cell 1, into cell 2), f < 0:
# f * min(im, om) (Omega FCTRescaleHighOrderFlux). The sign of f chooses the factor; when f is
# round-off (|f| <= tau = tol |lo|, lo the upwind flux of the same edge: uniform tracer in
# moving water) the choice is round-off, so the derivative blends towards the smaller of the
# two factors (the one that keeps the flux within both cells' bounds for either sign) with
# weight 1 - u, u = clamp((|f| - tau) / tau, 0, 1). Values bitwise the stock ones.
@inline fct_rescaled(f, op, ip, im, om, lo, ::Val{nothing}) =
    max(0.0, f) * min(op, ip) + min(0.0, f) * min(im, om)
@inline function fct_rescaled(f, op, ip, im, om, lo, ::Val{FD}) where {FD}
    rp = min(op, ip); rm = min(im, om)
    v = max(0.0, f) * rp + min(0.0, f) * rm
    tau = FD[2] * abs(lo) + floatmin(Float64)
    u = fct_nodiff(min(1.0, max(0.0, (abs(f) - tau) / tau)))
    alt = f * (u * ifelse(f >= 0.0, rp, rm) + (1.0 - u) * min(rp, rm))
    return ifelse(u >= 1.0, v, fct_redirect0(v, alt))
end

# max(0, a) and min(0, a) of an antidiffusive flux a in the in/out sums of the limiter (the
# increment D). When |a| <= tau = tol |lo| (lo the upwind flux of the same edge) the sign is
# round-off, so the derivative blends towards da / 2 (each of the two sums takes half) with
# weight 1 - u, u = clamp((|a| - tau) / tau, 0, 1). Values bitwise the stock ones.
@inline fct_pos(a, lo, ::Val{nothing}) = max(0.0, a)
@inline fct_neg(a, lo, ::Val{nothing}) = min(0.0, a)
@inline function fct_posneg_weight(a, lo, FD)
    tau = FD[2] * abs(lo) + floatmin(Float64)
    return fct_nodiff(min(1.0, max(0.0, (abs(a) - tau) / tau)))
end
@inline function fct_pos(a, lo, ::Val{FD}) where {FD}
    v = max(0.0, a)
    u = fct_posneg_weight(a, lo, FD)
    return ifelse(u >= 1.0, v, fct_redirect0(v, u * v + (1.0 - u) * 0.5 * a))
end
@inline function fct_neg(a, lo, ::Val{FD}) where {FD}
    v = min(0.0, a)
    u = fct_posneg_weight(a, lo, FD)
    return ifelse(u >= 1.0, v, fct_redirect0(v, u * v + (1.0 - u) * 0.5 * a))
end

# the M2 horizontal kernels: stock keeps the fct_factor tie rule
@inline fct_limit_m2(s, num, den, sc, ::Val{nothing}) = fct_factor(s)
@inline fct_limit_m2(s, num, den, sc, fd::Val) = fct_limit(s, num, den, sc, fd)

# bound tie rule: x (= the max or min of the candidates) with the derivative of
# the mean of the candidates within tau = tol * |x| of it (cands: a tuple; x is
# one of them). Stock: x as is.
@inline fct_bound(x, cands, ::Val{nothing}) = x
@inline function fct_bound(x, cands, ::Val{FD}) where {FD}
    tau = FD[2] * abs(x)
    s, n = _fct_tie_sum(x, tau, cands...)
    return fct_redirect(x, s / n)
end
@inline _fct_tie_sum(x, tau) = (0.0, 0.0)
@inline function _fct_tie_sum(x, tau, v, rest...)
    s, n = _fct_tie_sum(x, tau, rest...)
    t = abs(v - x) <= tau
    return (s + ifelse(t, v, 0.0), n + ifelse(t, 1.0, 0.0))
end

@inline function fct_minmax_term(i, acc, l, c, k, nE, tr, cellsOnCell)
    hi, lo = acc
    @inbounds cc = cellsOnCell[i, c]
    if i <= nE && cc != 0
        @inbounds hi = max(hi, tr[l, k, cc])
        @inbounds lo = min(lo, tr[l, k, cc])
    end
    return (hi, lo)
end

# high-order flux minus the upwind (low-order) flux, and the upwind flux
@kernel function fct_edge_flux!(hi, lo, tr, flux, cellsOnEdge,
                                boundaryEdge, dvEdge, nAdv,
                                advCells, coefs, coefs3, mask,
                                coef3rd, ::Val{NT}, ::Val{MA}) where {NT, MA}
    e, k = @index(Global, NTuple)
    @inbounds if boundaryEdge[e] != 1
        c1 = cellsOnEdge[1, e]
        c2 = cellsOnEdge[2, e]
        n = nAdv[e]
        dv = dvEdge[e]
        c3 = coef3rd[1]
        f = flux[k, e]
        m = mask[k, e]
        sgn = copysign(1.0, f)
        static_foreach(fct_edge_tracer!, Val(NT), e, k, c1, c2, n, dv, c3, f, m, sgn,
                       hi, lo, tr, advCells, coefs, coefs3, Val(MA))
    else
        static_foreach(fct_edge_zero!, Val(NT), e, k, hi, lo)
    end
end

@inline function fct_edge_tracer!(l, e, k, c1, c2, n, dv, c3, f, m, sgn, hi, lo, tr,
                                  advCells, coefs, coefs3, ::Val{MA}) where {MA}
    acc = static_reduce(fct_edge_term, 0.0, Val(MA), l, e, k, n, c3, f, m, sgn, tr,
                        advCells, coefs, coefs3)
    @inbounds low = dv * (max(0.0, f) * tr[l, k, c1] + min(0.0, f) * tr[l, k, c2])
    @inbounds acc += (1.0 - m) * (dv * 0.5) * f * (tr[l, k, c1] + tr[l, k, c2])
    @inbounds lo[l, k, e] = low
    @inbounds hi[l, k, e] = acc - low
    return nothing
end

@inline function fct_edge_term(i, acc, l, e, k, n, c3, f, m, sgn, tr, advCells, coefs,
                               coefs3)
    if i <= n
        @inbounds c = advCells[i, e]
        @inbounds acc += f * (coefs[i, e] + c3 * coefs3[i, e] * sgn) * tr[l, k, c] * m
    end
    return acc
end

@inline function fct_edge_zero!(l, e, k, hi, lo)
    @inbounds lo[l, k, e] = 0.0
    @inbounds hi[l, k, e] = 0.0
    return nothing
end

@kernel function fct_flux_in_out!(work, flxIn, flxOut, tr, h, hProvInv,
                                  lo, hi, tmin, tmax,
                                  nEdgesOnCell, edgesOnCell,
                                  edgeSignOnCell, areaCell, boundaryEdge,
                                  dt, ::Val{NT}, ::Val{ME}, ::Val{FD}=Val(nothing)) where {NT, ME, FD}
    c, k = @index(Global, NTuple)
    @inbounds begin
        invA = 1.0 / areaCell[c]
        nE = nEdgesOnCell[c]
        dtv = dt[1]
        static_foreach(fct_in_out_tracer!, Val(NT), c, k, nE, invA, dtv, work, flxIn,
                       flxOut, tr, h, hProvInv, lo, hi, tmin, tmax, edgesOnCell,
                       edgeSignOnCell, boundaryEdge, Val(ME), Val(FD))
    end
end

@inline function fct_in_out_tracer!(l, c, k, nE, invA, dtv, work, flxIn, flxOut, tr, h,
                                    hProvInv, lo, hi, tmin, tmax, edgesOnCell,
                                    edgeSignOnCell, boundaryEdge, ::Val{ME}, fd::Val) where {ME}
    wt, fin, fout = static_reduce(fct_in_out_term, (0.0, 0.0, 0.0), Val(ME), l, c, k, nE,
                                  invA, lo, hi, edgesOnCell, edgeSignOnCell, boundaryEdge, fd)
    @inbounds begin
        hpi = hProvInv[k, c]
        tUp = (tr[l, k, c] * h[k, c] + dtv * wt) * hpi
        tMinNew = tUp + dtv * fout * hpi
        tMaxNew = tUp + dtv * fin * hpi
        if fd isa Val{nothing}   # stock: the former source, verbatim (GPU bitwise)
            sIn = (tmax[l, k, c] - tUp) / (tMaxNew - tUp + FCT_EPS)
            sOut = (tUp - tmin[l, k, c]) / (tUp - tMinNew + FCT_EPS)
            work[l, k, c] = wt
            flxIn[l, k, c] = fct_factor(sIn)
            flxOut[l, k, c] = fct_factor(sOut)
        else
            tmx = tmax[l, k, c]; tmn = tmin[l, k, c]
            nIn = tmx - tUp; dIn = tMaxNew - tUp + FCT_EPS
            nOut = tUp - tmn; dOut = tUp - tMinNew + FCT_EPS
            sIn = nIn / dIn
            sOut = nOut / dOut
            sc = max(abs(tmx), abs(tmn))
            work[l, k, c] = wt
            flxIn[l, k, c] = fct_limit_m2(sIn, nIn, dIn, sc, fd)
            flxOut[l, k, c] = fct_limit_m2(sOut, nOut, dOut, sc, fd)
        end
    end
    return nothing
end

@inline function fct_in_out_term(i, acc, l, c, k, nE, invA, lo, hi, edgesOnCell,
                                 edgeSignOnCell, boundaryEdge, fd::Val)
    wt, fin, fout = acc
    @inbounds e = edgesOnCell[i, c]
    if i <= nE && e != 0
        @inbounds if boundaryEdge[e] != 1
            sf = edgeSignOnCell[i, c] * invA
            if fd isa Val{nothing}   # stock: the former source, verbatim
                wt += sf * lo[l, k, e]
                fout += min(0.0, sf * hi[l, k, e])
                fin += max(0.0, sf * hi[l, k, e])
            else
                # the same wt update as stock (a second use of sf * lo would change the
                # GPU FMA contraction); |sf * lo| = |lo| invA
                wt += sf * lo[l, k, e]
                sl = abs(lo[l, k, e]) * invA
                fout += fct_neg(sf * hi[l, k, e], sl, fd)
                fin += fct_pos(sf * hi[l, k, e], sl, fd)
            end
        end
    end
    return (wt, fin, fout)
end

@kernel function fct_rescale!(hi, flxIn, flxOut, cellsOnEdge,
                              boundaryEdge, ::Val{NT}, ::Val{NV}, lo=nothing,
                              ::Val{FD}=Val(nothing)) where {NT, NV, FD}
    e, k = @index(Global, NTuple)
    @inbounds if boundaryEdge[e] != 1
        c1 = cellsOnEdge[1, e]
        c2 = cellsOnEdge[2, e]
        static_foreach(fct_rescale_tracer!, Val(NT), e, k, c1, c2, hi, flxIn, flxOut, lo,
                       Val(FD))
    end
end

@inline function fct_rescale_tracer!(l, e, k, c1, c2, hi, flxIn, flxOut, lo, fd::Val)
    @inbounds f = hi[l, k, e]
    if fd isa Val{nothing}   # stock: the former source, verbatim
        @inbounds hi[l, k, e] = max(0.0, f) * min(flxOut[l, k, c1], flxIn[l, k, c2]) +
                                min(0.0, f) * min(flxIn[l, k, c1], flxOut[l, k, c2])
    else
        @inbounds hi[l, k, e] = fct_rescaled(f, flxOut[l, k, c1], flxIn[l, k, c2],
                                             flxIn[l, k, c1], flxOut[l, k, c2],
                                             _fct_lo(lo, l, k, e), fd)
    end
    return nothing
end
# lo is not needed by the stock rule; callers outside the package may omit it
@inline _fct_lo(lo, l, k, e) = @inbounds lo[l, k, e]
@inline _fct_lo(::Nothing, l, k, e) = 0.0

@kernel function fct_accumulate!(tend, work, hi, nEdgesOnCell, edgesOnCell,
                                 edgeSignOnCell, areaCell, boundaryEdge,
                                 ::Val{NT}, ::Val{ME}) where {NT, ME}
    c, k = @index(Global, NTuple)
    @inbounds begin
        invA = 1.0 / areaCell[c]
        nE = nEdgesOnCell[c]
        static_foreach(fct_accumulate_tracer!, Val(NT), c, k, nE, invA, tend, work, hi,
                       edgesOnCell, edgeSignOnCell, boundaryEdge, Val(ME))
    end
end

@inline function fct_accumulate_tracer!(l, c, k, nE, invA, tend, work, hi, edgesOnCell,
                                        edgeSignOnCell, boundaryEdge, ::Val{ME}) where {ME}
    @inbounds wt = work[l, k, c]
    wt = static_reduce(fct_accumulate_term, wt, Val(ME), l, c, k, nE, invA, hi,
                       edgesOnCell, edgeSignOnCell, boundaryEdge)
    @inbounds work[l, k, c] = wt
    @inbounds tend[l, k, c] += wt
    return nothing
end

@inline function fct_accumulate_term(i, wt, l, c, k, nE, invA, hi, edgesOnCell,
                                     edgeSignOnCell, boundaryEdge)
    @inbounds e = edgesOnCell[i, c]
    if i <= nE && e != 0
        @inbounds if boundaryEdge[e] != 1
            wt += invA * edgeSignOnCell[i, c] * hi[l, k, e]
        end
    end
    return wt
end

# ---------------------------------------------------------------------------
# Vertical advection
# ---------------------------------------------------------------------------

vertical_tracer_advection!(Tend, Prog, Diag, Mesh, dt, ::Type{NoVertTracerAdv}, projDt;
                           nthreads=DEFAULT_NTHREADS, fctDeriv::Val=Val(nothing)) = nothing

function vertical_tracer_advection!(Tend, Prog, Diag, Mesh, dt,
                                    vertical::Type{<:Union{StdVertTracerAdv, FCTVertTracerAdv}},
                                    ::Val{P}; nthreads=DEFAULT_NTHREADS,
                                    fctDeriv::Val=Val(nothing)) where {P}
    tend = Tend.tendTracers
    Mesh.VertMesh.nVertLevels == 1 && return nothing   # Omega: single layer -> no-op
    backend = KA.get_backend(tend)
    S = Tend.tracerScratch
    T = Mesh.Transport
    @unpack PrimaryCells, Edges = Mesh.HorzMesh
    VNT, VNV, VME = _sizes(Mesh, tend)
    nC = PrimaryCells.nCells
    tracers = Prog.tracers[end]
    h = Prog.layerThickness[end]
    F = Diag.thicknessFlux
    O = vert_order(vertical)

    # TotalVerticalTransportPseudoVelocity (ALE projection over P*dt)
    nV = Mesh.VertMesh.nVertLevels
    vert_w_term!(backend, nthreads)(
        S.vertVelocity, h, F, Mesh.VertMesh.restingThickness, T.vertCoordMovementWeights,
        PrimaryCells.nEdgesOnCell, PrimaryCells.edgesOnCell, PrimaryCells.edgeSignOnCell,
        Edges.dvEdge, PrimaryCells.areaCell, Edges.boundaryEdge, dt, Val(P), VNV, VME,
        ndrange=(nC, nV + 1))
    vert_w_scan!(backend, nthreads)(S.vertVelocity, VNV, ndrange=nC)

    if vertical <: StdVertTracerAdv
        vert_flux!(backend, nthreads)(S.vertFlux, S.vertLoFlux, tracers, h, S.vertVelocity,
                                      T.vertCoef3rd, VNT, VNV, Val(O), Val(false),
                                      ndrange=(nC, nV + 1))
        vert_std_tend!(backend, nthreads)(tend, S.vertFlux, VNT, VNV, ndrange=nC)
    else
        # provisional tracers after horizontal advection alone (Tendencies.cpp)
        tracer_hprov!(backend, nthreads)(
            S.hProv, S.hProvInv, h, F, PrimaryCells.nEdgesOnCell, PrimaryCells.edgesOnCell,
            PrimaryCells.edgeSignOnCell, Edges.dvEdge, PrimaryCells.areaCell, dt, VNV, VME,
            ndrange=(nC, nV))
        prov_tracers!(backend, nthreads)(S.provTracers, tracers, h, tend, S.hProv, dt, VNT, VNV,
                                         ndrange=(nC, nV))
        vert_flux!(backend, nthreads)(S.vertFlux, S.vertLoFlux, S.provTracers, S.hProv,
                                      S.vertVelocity, T.vertCoef3rd, VNT, VNV, Val(O), Val(true),
                                      ndrange=(nC, nV + 1))
        vert_fct_tend!(backend, nthreads)(tend, S.flxIn, S.flxOut, S.work, S.provTracers,
                                          S.hProv, S.vertVelocity, S.vertFlux, S.vertLoFlux,
                                          dt, VNT, VNV, fctDeriv, ndrange=nC)
    end
    return nothing
end

# Omega VertAdv::computeVerticalPseudoVelocityImpl (Total... variant): the
# velocity through each interface that balances the layer's horizontal
# divergence plus the ALE relaxation to the target thickness
# (VertCoord::computeTargetThickness: the column-thickness anomaly is
# distributed with VertCoordMovementWeights).
# Split in two kernels so that no loop whose iterations Enzyme must cache is left
# (on the GPU such a loop makes the augmented forward kernel device-malloc a cache
# in every thread): vert_w_term! (one thread per cell and interface) stores
# divHU + ale of layer k in w[k, c] (k = 2..NV; w[1] = w[NV+1] = 0), vert_w_scan!
# accumulates them from the bottom, acc -= term, as the former single loop did.
@kernel function vert_w_term!(w, h, flux, href, wts,
                              nEdgesOnCell, edgesOnCell,
                              edgeSignOnCell, dvEdge,
                              areaCell, boundaryEdge, dt,
                              ::Val{P}, ::Val{NV}, ::Val{ME}) where {P, NV, ME}
    c, k = @index(Global, NTuple)
    @inbounds if k == 1 || k == NV + 1
        w[k, c] = 0.0
    else
        invA = 1.0 / areaCell[c]
        nE = nEdgesOnCell[c]
        projDt = P * dt[1]
        sumH, sumRef, sumWh = static_reduce(vert_w_col_sums, (0.0, 0.0, 0.0), Val(NV),
                                            c, h, href, wts)
        coeff = sumH - sumRef
        divHU = static_reduce(vert_w_div_term, 0.0, Val(ME), c, k, nE, invA, flux,
                              edgesOnCell, edgeSignOnCell, dvEdge, boundaryEdge)
        target = href[k, c] * (1.0 + coeff * wts[k] / sumWh)
        ale = (target - h[k, c]) / projDt
        w[k, c] = divHU + ale
    end
end

@inline function vert_w_col_sums(j, acc, c, h, href, wts)
    sumH, sumRef, sumWh = acc
    @inbounds sumH += h[j, c]
    @inbounds sumRef += href[j, c]
    @inbounds sumWh += wts[j] * href[j, c]
    return (sumH, sumRef, sumWh)
end

@inline function vert_w_div_term(i, divHU, c, k, nE, invA, flux, edgesOnCell,
                                 edgeSignOnCell, dvEdge, boundaryEdge)
    @inbounds e = edgesOnCell[i, c]
    if i <= nE && e != 0
        @inbounds if boundaryEdge[e] != 1
            divHU -= dvEdge[e] * edgeSignOnCell[i, c] * flux[k, e] * invA
        end
    end
    return divHU
end

@kernel function vert_w_scan!(w, ::Val{NV}) where {NV}
    c = @index(Global, Linear)
    acc = 0.0
    @inbounds for kk in 1:NV-1
        k = NV + 1 - kk                     # k = NV, ..., 2
        acc -= w[k, c]
        w[k, c] = acc
    end
end

# Omega VertAdv::computeVerticalFluxes. Interfaces 1 and NV+1 carry no flux;
# 2 and NV use the thickness-weighted 2nd-order flux; interior interfaces the
# requested order. With FCT the upwind flux is stored in `lo` and removed from
# the high-order flux.
# One thread per (cell, interface k = 1..NV+1); tracer loop unrolled.
@kernel function vert_flux!(flx, lo, tr, h, w, coef3rd,
                            ::Val{NT}, ::Val{NV}, ::Val{O}, ::Val{FCT}) where {NT, NV, O, FCT}
    c, k = @index(Global, NTuple)
    @inbounds if k == 1 || k == NV + 1
        static_foreach(vert_flux_zero!, Val(NT), c, k, flx, lo)
    else
        c3 = coef3rd[1]
        wk = w[k, c]
        invSum = 1.0 / (h[k - 1, c] + h[k, c])
        wK = h[k - 1, c] * invSum
        wKm1 = h[k, c] * invSum
        static_foreach(vert_flux_tracer!, Val(NT), c, k, c3, wk, wK, wKm1, flx, lo, tr,
                       Val(NV), Val(O), Val(FCT))
    end
end

@inline function vert_flux_zero!(l, c, k, flx, lo)
    @inbounds flx[l, k, c] = 0.0
    @inbounds lo[l, k, c] = 0.0
    return nothing
end

@inline function vert_flux_tracer!(l, c, k, c3, wk, wK, wKm1, flx, lo, tr, ::Val{NV},
                                   ::Val{O}, ::Val{FCT}) where {NV, O, FCT}
    @inbounds begin
        f = 0.0
        if O == 2 || k == 2 || k == NV
            f = wk * (wK * tr[l, k, c] + wKm1 * tr[l, k - 1, c])
        elseif O == 3
            f = (wk * (7.0 * (tr[l, k, c] + tr[l, k - 1, c]) -
                       (tr[l, k + 1, c] + tr[l, k - 2, c])) -
                 c3 * abs(wk) * ((tr[l, k + 1, c] - tr[l, k - 2, c]) -
                                 3.0 * (tr[l, k, c] - tr[l, k - 1, c]))) / 12.0
        else
            f = wk * (7.0 * (tr[l, k, c] + tr[l, k - 1, c]) -
                      (tr[l, k + 1, c] + tr[l, k - 2, c])) / 12.0
        end
        if FCT
            low = min(0.0, wk) * tr[l, k - 1, c] + max(0.0, wk) * tr[l, k, c]
            lo[l, k, c] = low
            flx[l, k, c] = f - low
        else
            flx[l, k, c] = f
        end
    end
    return nothing
end

# Omega VertAdv::computeStdVAdvTend
@kernel function vert_std_tend!(tend, flx, ::Val{NT}, ::Val{NV}) where {NT, NV}
    c = @index(Global, Linear)
    @inbounds for k in 1:NV, l in 1:NT
        tend[l, k, c] += flx[l, k + 1, c] - flx[l, k, c]
    end
end

# One thread per (cell, level), tracer loop unrolled.
@kernel function prov_tracers!(prov, tr, h, tend, hProv, dt,
                               ::Val{NT}, ::Val{NV}) where {NT, NV}
    c, k = @index(Global, NTuple)
    static_foreach(prov_tracer!, Val(NT), c, k, prov, tr, h, tend, hProv, dt)
end

@inline function prov_tracer!(l, c, k, prov, tr, h, tend, hProv, dt)
    @inbounds prov[l, k, c] = (tr[l, k, c] * h[k, c] + dt[1] * tend[l, k, c]) / hProv[k, c]
    return nothing
end

# Omega VertAdv::computeFCTVAdvTend: column-wise limiter of the remaining
# high-order vertical flux (bounds from the provisional tracers in the layer and
# its vertical neighbours).
@kernel function vert_fct_tend!(tend, flxIn, flxOut, work, tr, hProv, w,
                                flx, lo, dt,
                                ::Val{NT}, ::Val{NV}, ::Val{FD}=Val(nothing)) where {NT, NV, FD}
    c = @index(Global, Linear)
    @inbounds begin
        dtv = dt[1]
        for k in 1:NV
            invNew = 1.0 / (hProv[k, c] + dtv * (w[k + 1, c] - w[k, c]))
            for l in 1:NT
                t = tr[l, k, c]
                tmax = t
                tmin = t
                if k > 1
                    tmax = max(tmax, tr[l, k - 1, c])
                    tmin = min(tmin, tr[l, k - 1, c])
                end
                if k < NV
                    tmax = max(tmax, tr[l, k + 1, c])
                    tmin = min(tmin, tr[l, k + 1, c])
                end
                if FD !== nothing
                    # bound ties (absent neighbours: NaN, never tied)
                    tu = k > 1 ? tr[l, k - 1, c] : NaN
                    tb = k < NV ? tr[l, k + 1, c] : NaN
                    tmax = fct_bound(tmax, (t, tu, tb), Val(FD))
                    tmin = fct_bound(tmin, (t, tu, tb), Val(FD))
                end
                wt = lo[l, k + 1, c] - lo[l, k, c]
                if FD === nothing   # stock: the former source, verbatim (GPU bitwise)
                    fin = max(0.0, flx[l, k + 1, c]) - min(0.0, flx[l, k, c])
                    fout = min(0.0, flx[l, k + 1, c]) - max(0.0, flx[l, k, c])
                else
                    fin = fct_pos(flx[l, k + 1, c], lo[l, k + 1, c], Val(FD)) -
                          fct_neg(flx[l, k, c], lo[l, k, c], Val(FD))
                    fout = fct_neg(flx[l, k + 1, c], lo[l, k + 1, c], Val(FD)) -
                           fct_pos(flx[l, k, c], lo[l, k, c], Val(FD))
                end
                th = t * hProv[k, c]
                tMinNew = (th + dtv * (wt + fout)) * invNew
                tMaxNew = (th + dtv * (wt + fin)) * invNew
                tUp = (th + dtv * wt) * invNew
                if FD === nothing
                    sIn = (tmax - tUp) / (tMaxNew - tUp + FCT_EPS)
                    sOut = (tUp - tmin) / (tUp - tMinNew + FCT_EPS)
                    work[l, k, c] = wt
                    flxIn[l, k, c] = min(1.0, max(0.0, sIn))
                    flxOut[l, k, c] = min(1.0, max(0.0, sOut))
                else
                    nIn = tmax - tUp; dIn = tMaxNew - tUp + FCT_EPS
                    nOut = tUp - tmin; dOut = tUp - tMinNew + FCT_EPS
                    sIn = nIn / dIn
                    sOut = nOut / dOut
                    sc = max(abs(tmax), abs(tmin))
                    work[l, k, c] = wt
                    flxIn[l, k, c] = fct_limit(sIn, nIn, dIn, sc, Val(FD))
                    flxOut[l, k, c] = fct_limit(sOut, nOut, dOut, sc, Val(FD))
                end
            end
        end
        for k in 1:NV, l in 1:NT
            # rescaled fluxes through the top (k) and bottom (k+1) interfaces
            rTop = 0.0
            if k > 1
                f = flx[l, k, c]
                if FD === nothing
                    rTop = max(0.0, f) * min(flxOut[l, k, c], flxIn[l, k - 1, c]) +
                           min(0.0, f) * min(flxOut[l, k - 1, c], flxIn[l, k, c])
                else
                    rTop = fct_rescaled(f, flxOut[l, k, c], flxIn[l, k - 1, c],
                                        flxOut[l, k - 1, c], flxIn[l, k, c], lo[l, k, c], Val(FD))
                end
            end
            rBot = 0.0
            if k < NV
                f = flx[l, k + 1, c]
                if FD === nothing
                    rBot = max(0.0, f) * min(flxOut[l, k + 1, c], flxIn[l, k, c]) +
                           min(0.0, f) * min(flxOut[l, k, c], flxIn[l, k + 1, c])
                else
                    rBot = fct_rescaled(f, flxOut[l, k + 1, c], flxIn[l, k, c], flxOut[l, k, c],
                                        flxIn[l, k + 1, c], lo[l, k + 1, c], Val(FD))
                end
            end
            tend[l, k, c] += work[l, k, c] + rBot - rTop
        end
    end
end

end
