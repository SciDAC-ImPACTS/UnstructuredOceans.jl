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
# one-sided.

export compute_tracer_tendency!, HorzTracerAdvection, NoHorzTracerAdv, StdHorzTracerAdv,
       FCTHorzTracerAdv, VertTracerAdvection, NoVertTracerAdv, StdVertTracerAdv,
       FCTVertTracerAdv

using UnPack
using KernelAbstractions
using UnstructuredOceans: TendencyVars, PrognosticVars, DiagnosticVars, Mesh, DEFAULT_NTHREADS

const KA = KernelAbstractions
const FCT_EPS = 1.0e-10   # Omega TracerHorzAdvOnCell::Eps and VertAdv::Eps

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
                                  nthreads=DEFAULT_NTHREADS)
    tend = Tend.tendTracers
    nTr = size(tend, 1)
    nTr == 0 && return nothing
    backend = KA.get_backend(tend)
    nCells = Mesh.HorzMesh.PrimaryCells.nCells
    zero3!(backend, nthreads)(tend, ndrange=length(tend))
    horizontal_tracer_advection!(Tend, Prog, Diag, Mesh, dt, horizontal; nthreads=nthreads)
    vertical_tracer_advection!(Tend, Prog, Diag, Mesh, dt, vertical, projDt; nthreads=nthreads)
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
                             nthreads=DEFAULT_NTHREADS) = nothing

function horizontal_tracer_advection!(Tend, Prog, Diag, Mesh, dt, ::Type{StdHorzTracerAdv};
                                      nthreads=DEFAULT_NTHREADS)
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
        T.advMaskHighOrder, T.coef3rd, VNT, VNV, Val(size(T.advCellsForEdge, 1)),
        ndrange=Edges.nEdges)
    tracer_flux_div_cell!(backend, nthreads)(
        tend, S.hoFlux, PrimaryCells.nEdgesOnCell, PrimaryCells.edgesOnCell,
        PrimaryCells.edgeSignOnCell, PrimaryCells.areaCell, Edges.boundaryEdge,
        VNT, VNV, VME, ndrange=PrimaryCells.nCells)
    return nothing
end

# Omega TracerHorzAdvOnCell::operator()(Team, L, IEdge, ...): 2nd-order centred
# flux where the high-order mask is 0, high-order (coefficient) flux elsewhere.
@kernel function tracer_hadv_flux_edge!(hoFlux, @Const(tr), @Const(flux), @Const(cellsOnEdge),
                                        @Const(boundaryEdge), @Const(dvEdge),
                                        @Const(nAdv), @Const(advCells), @Const(coefs),
                                        @Const(coefs3), @Const(mask), @Const(coef3rd),
                                        ::Val{NT}, ::Val{NV}, ::Val{MA}) where {NT, NV, MA}
    e = @index(Global, Linear)
    @inbounds if boundaryEdge[e] != 1
        c1 = cellsOnEdge[1, e]
        c2 = cellsOnEdge[2, e]
        n = nAdv[e]
        dv = dvEdge[e]
        c3 = coef3rd[1]
        for k in 1:NV
            f = flux[k, e]
            m = mask[k, e]
            sgn = copysign(1.0, f)
            for l in 1:NT
                acc = dv * 0.5 * f * (1.0 - m) * (tr[l, k, c2] + tr[l, k, c1])
                for i in 1:MA
                    if i <= n
                        c = advCells[i, e]
                        acc += (coefs[i, e] + c3 * sgn * coefs3[i, e]) * f * tr[l, k, c] * m
                    end
                end
                hoFlux[l, k, e] = acc
            end
        end
    else
        for k in 1:NV, l in 1:NT
            hoFlux[l, k, e] = 0.0
        end
    end
end

# Omega TracerHorzAdvOnCell::operator()(Team, Tend, L, ICell): tend += Σ s_e F_e / A
@kernel function tracer_flux_div_cell!(tend, @Const(flx), @Const(nEdgesOnCell),
                                       @Const(edgesOnCell), @Const(edgeSignOnCell),
                                       @Const(areaCell), @Const(boundaryEdge),
                                       ::Val{NT}, ::Val{NV}, ::Val{ME}) where {NT, NV, ME}
    c = @index(Global, Linear)
    @inbounds begin
        invA = 1.0 / areaCell[c]
        nE = nEdgesOnCell[c]
        for i in 1:ME
            e = edgesOnCell[i, c]
            if i <= nE && e != 0
                if boundaryEdge[e] != 1
                    s = edgeSignOnCell[i, c] * invA
                    for k in 1:NV, l in 1:NT
                        tend[l, k, c] += s * flx[l, k, e]
                    end
                end
            end
        end
    end
end

function horizontal_tracer_advection!(Tend, Prog, Diag, Mesh, dt, ::Type{FCTHorzTracerAdv};
                                      nthreads=DEFAULT_NTHREADS)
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
        ndrange=nC)
    # FCTTracerCurFill + FCTTracerMinMax
    fct_minmax!(backend, nthreads)(
        S.tracerMin, S.tracerMax, tracers, PrimaryCells.nEdgesOnCell, PrimaryCells.cellsOnCell,
        VNT, VNV, VME, ndrange=nC)
    # FCTHighAndLowOrderFlux
    fct_edge_flux!(backend, nthreads)(
        S.hoFlux, S.loFlux, tracers, F, Edges.cellsOnEdge, Edges.boundaryEdge, Edges.dvEdge,
        T.nAdvCellsForEdge, T.advCellsForEdge, T.advCoefs, T.advCoefs3rd,
        T.advMaskHighOrder, T.coef3rd, VNT, VNV, Val(size(T.advCellsForEdge, 1)),
        ndrange=nE)
    # FCTFluxInOut
    fct_flux_in_out!(backend, nthreads)(
        S.work, S.flxIn, S.flxOut, tracers, h, S.hProvInv, S.loFlux, S.hoFlux,
        S.tracerMin, S.tracerMax, PrimaryCells.nEdgesOnCell, PrimaryCells.edgesOnCell,
        PrimaryCells.edgeSignOnCell, PrimaryCells.areaCell, Edges.boundaryEdge, dt,
        VNT, VNV, VME, ndrange=nC)
    # FCTRescaleHighOrderFlux
    fct_rescale!(backend, nthreads)(
        S.hoFlux, S.flxIn, S.flxOut, Edges.cellsOnEdge, Edges.boundaryEdge, VNT, VNV,
        ndrange=nE)
    # FCTAccumulateHighOrderFlux
    fct_accumulate!(backend, nthreads)(
        tend, S.work, S.hoFlux, PrimaryCells.nEdgesOnCell, PrimaryCells.edgesOnCell,
        PrimaryCells.edgeSignOnCell, PrimaryCells.areaCell, Edges.boundaryEdge,
        VNT, VNV, VME, ndrange=nC)
    return nothing
end

# Provisional thickness after the horizontal thickness flux over a full step
# (Omega FCTProvisionaLayerThicknesses / PseudoThicknessAuxVars::computeVarsOnCells)
@kernel function tracer_hprov!(hProv, hProvInv, @Const(h), @Const(flux), @Const(nEdgesOnCell),
                               @Const(edgesOnCell), @Const(edgeSignOnCell), @Const(dvEdge),
                               @Const(areaCell), @Const(dt), ::Val{NV}, ::Val{ME}) where {NV, ME}
    c = @index(Global, Linear)
    @inbounds begin
        dtInvA = dt[1] / areaCell[c]
        nE = nEdgesOnCell[c]
        for k in 1:NV
            hp = h[k, c]
            for i in 1:ME
                e = edgesOnCell[i, c]
                if i <= nE && e != 0
                    hp += dtInvA * dvEdge[e] * edgeSignOnCell[i, c] * flux[k, e]
                end
            end
            hProv[k, c] = hp
            hProvInv[k, c] = 1.0 / hp
        end
    end
end

@kernel function fct_minmax!(tmin, tmax, @Const(tr), @Const(nEdgesOnCell), @Const(cellsOnCell),
                             ::Val{NT}, ::Val{NV}, ::Val{ME}) where {NT, NV, ME}
    c = @index(Global, Linear)
    @inbounds begin
        nE = nEdgesOnCell[c]
        for k in 1:NV, l in 1:NT
            lo = tr[l, k, c]
            hi = lo
            for i in 1:ME
                cc = cellsOnCell[i, c]
                if i <= nE && cc != 0
                    hi = max(hi, tr[l, k, cc])
                    lo = min(lo, tr[l, k, cc])
                end
            end
            tmin[l, k, c] = lo
            tmax[l, k, c] = hi
        end
    end
end

# high-order flux minus the upwind (low-order) flux, and the upwind flux
@kernel function fct_edge_flux!(hi, lo, @Const(tr), @Const(flux), @Const(cellsOnEdge),
                                @Const(boundaryEdge), @Const(dvEdge), @Const(nAdv),
                                @Const(advCells), @Const(coefs), @Const(coefs3), @Const(mask),
                                @Const(coef3rd), ::Val{NT}, ::Val{NV}, ::Val{MA}) where {NT, NV, MA}
    e = @index(Global, Linear)
    @inbounds if boundaryEdge[e] != 1
        c1 = cellsOnEdge[1, e]
        c2 = cellsOnEdge[2, e]
        n = nAdv[e]
        dv = dvEdge[e]
        c3 = coef3rd[1]
        for k in 1:NV
            f = flux[k, e]
            m = mask[k, e]
            sgn = copysign(1.0, f)
            for l in 1:NT
                acc = 0.0
                for i in 1:MA
                    if i <= n
                        c = advCells[i, e]
                        acc += f * (coefs[i, e] + c3 * coefs3[i, e] * sgn) * tr[l, k, c] * m
                    end
                end
                low = dv * (max(0.0, f) * tr[l, k, c1] + min(0.0, f) * tr[l, k, c2])
                acc += (1.0 - m) * (dv * 0.5) * f * (tr[l, k, c1] + tr[l, k, c2])
                lo[l, k, e] = low
                hi[l, k, e] = acc - low
            end
        end
    else
        for k in 1:NV, l in 1:NT
            lo[l, k, e] = 0.0
            hi[l, k, e] = 0.0
        end
    end
end

@kernel function fct_flux_in_out!(work, flxIn, flxOut, @Const(tr), @Const(h), @Const(hProvInv),
                                  @Const(lo), @Const(hi), @Const(tmin), @Const(tmax),
                                  @Const(nEdgesOnCell), @Const(edgesOnCell),
                                  @Const(edgeSignOnCell), @Const(areaCell), @Const(boundaryEdge),
                                  @Const(dt), ::Val{NT}, ::Val{NV}, ::Val{ME}) where {NT, NV, ME}
    c = @index(Global, Linear)
    @inbounds begin
        invA = 1.0 / areaCell[c]
        nE = nEdgesOnCell[c]
        dtv = dt[1]
        for k in 1:NV, l in 1:NT
            wt = 0.0
            fin = 0.0
            fout = 0.0
            for i in 1:ME
                e = edgesOnCell[i, c]
                if i <= nE && e != 0
                    if boundaryEdge[e] != 1
                        sf = edgeSignOnCell[i, c] * invA
                        wt += sf * lo[l, k, e]
                        fout += min(0.0, sf * hi[l, k, e])
                        fin += max(0.0, sf * hi[l, k, e])
                    end
                end
            end
            hpi = hProvInv[k, c]
            tUp = (tr[l, k, c] * h[k, c] + dtv * wt) * hpi
            tMinNew = tUp + dtv * fout * hpi
            tMaxNew = tUp + dtv * fin * hpi
            sIn = (tmax[l, k, c] - tUp) / (tMaxNew - tUp + FCT_EPS)
            sOut = (tUp - tmin[l, k, c]) / (tUp - tMinNew + FCT_EPS)
            work[l, k, c] = wt
            flxIn[l, k, c] = min(1.0, max(0.0, sIn))
            flxOut[l, k, c] = min(1.0, max(0.0, sOut))
        end
    end
end

@kernel function fct_rescale!(hi, @Const(flxIn), @Const(flxOut), @Const(cellsOnEdge),
                              @Const(boundaryEdge), ::Val{NT}, ::Val{NV}) where {NT, NV}
    e = @index(Global, Linear)
    @inbounds if boundaryEdge[e] != 1
        c1 = cellsOnEdge[1, e]
        c2 = cellsOnEdge[2, e]
        for k in 1:NV, l in 1:NT
            f = hi[l, k, e]
            hi[l, k, e] = max(0.0, f) * min(flxOut[l, k, c1], flxIn[l, k, c2]) +
                          min(0.0, f) * min(flxIn[l, k, c1], flxOut[l, k, c2])
        end
    end
end

@kernel function fct_accumulate!(tend, work, @Const(hi), @Const(nEdgesOnCell), @Const(edgesOnCell),
                                 @Const(edgeSignOnCell), @Const(areaCell), @Const(boundaryEdge),
                                 ::Val{NT}, ::Val{NV}, ::Val{ME}) where {NT, NV, ME}
    c = @index(Global, Linear)
    @inbounds begin
        invA = 1.0 / areaCell[c]
        nE = nEdgesOnCell[c]
        for k in 1:NV, l in 1:NT
            wt = work[l, k, c]
            for i in 1:ME
                e = edgesOnCell[i, c]
                if i <= nE && e != 0
                    if boundaryEdge[e] != 1
                        wt += invA * edgeSignOnCell[i, c] * hi[l, k, e]
                    end
                end
            end
            work[l, k, c] = wt
            tend[l, k, c] += wt
        end
    end
end

# ---------------------------------------------------------------------------
# Vertical advection
# ---------------------------------------------------------------------------

vertical_tracer_advection!(Tend, Prog, Diag, Mesh, dt, ::Type{NoVertTracerAdv}, projDt;
                           nthreads=DEFAULT_NTHREADS) = nothing

function vertical_tracer_advection!(Tend, Prog, Diag, Mesh, dt,
                                    vertical::Type{<:Union{StdVertTracerAdv, FCTVertTracerAdv}},
                                    ::Val{P}; nthreads=DEFAULT_NTHREADS) where {P}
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
    vert_transport_velocity!(backend, nthreads)(
        S.vertVelocity, h, F, Mesh.VertMesh.restingThickness, T.vertCoordMovementWeights,
        PrimaryCells.nEdgesOnCell, PrimaryCells.edgesOnCell, PrimaryCells.edgeSignOnCell,
        Edges.dvEdge, PrimaryCells.areaCell, Edges.boundaryEdge, dt, Val(P), VNV, VME,
        ndrange=nC)

    if vertical <: StdVertTracerAdv
        vert_flux!(backend, nthreads)(S.vertFlux, S.vertLoFlux, tracers, h, S.vertVelocity,
                                      T.vertCoef3rd, VNT, VNV, Val(O), Val(false), ndrange=nC)
        vert_std_tend!(backend, nthreads)(tend, S.vertFlux, VNT, VNV, ndrange=nC)
    else
        # provisional tracers after horizontal advection alone (Tendencies.cpp)
        tracer_hprov!(backend, nthreads)(
            S.hProv, S.hProvInv, h, F, PrimaryCells.nEdgesOnCell, PrimaryCells.edgesOnCell,
            PrimaryCells.edgeSignOnCell, Edges.dvEdge, PrimaryCells.areaCell, dt, VNV, VME,
            ndrange=nC)
        prov_tracers!(backend, nthreads)(S.provTracers, tracers, h, tend, S.hProv, dt, VNT, VNV,
                                         ndrange=nC)
        vert_flux!(backend, nthreads)(S.vertFlux, S.vertLoFlux, S.provTracers, S.hProv,
                                      S.vertVelocity, T.vertCoef3rd, VNT, VNV, Val(O), Val(true),
                                      ndrange=nC)
        vert_fct_tend!(backend, nthreads)(tend, S.flxIn, S.flxOut, S.work, S.provTracers,
                                          S.hProv, S.vertVelocity, S.vertFlux, S.vertLoFlux,
                                          dt, VNT, VNV, ndrange=nC)
    end
    return nothing
end

# Omega VertAdv::computeVerticalPseudoVelocityImpl (Total... variant): the
# velocity through each interface that balances the layer's horizontal
# divergence plus the ALE relaxation to the target thickness
# (VertCoord::computeTargetThickness: the column-thickness anomaly is
# distributed with VertCoordMovementWeights).
@kernel function vert_transport_velocity!(w, @Const(h), @Const(flux), @Const(href), @Const(wts),
                                          @Const(nEdgesOnCell), @Const(edgesOnCell),
                                          @Const(edgeSignOnCell), @Const(dvEdge),
                                          @Const(areaCell), @Const(boundaryEdge), @Const(dt),
                                          ::Val{P}, ::Val{NV}, ::Val{ME}) where {P, NV, ME}
    c = @index(Global, Linear)
    @inbounds begin
        invA = 1.0 / areaCell[c]
        nE = nEdgesOnCell[c]
        projDt = P * dt[1]
        sumH = 0.0
        sumRef = 0.0
        sumWh = 0.0
        for k in 1:NV
            sumH += h[k, c]
            sumRef += href[k, c]
            sumWh += wts[k] * href[k, c]
        end
        coeff = sumH - sumRef
        w[1, c] = 0.0
        w[NV + 1, c] = 0.0
        acc = 0.0
        for kk in 1:NV-1
            k = NV + 1 - kk                     # k = NV, ..., 2
            divHU = 0.0
            for i in 1:ME
                e = edgesOnCell[i, c]
                if i <= nE && e != 0
                    if boundaryEdge[e] != 1
                        divHU -= dvEdge[e] * edgeSignOnCell[i, c] * flux[k, e] * invA
                    end
                end
            end
            target = href[k, c] * (1.0 + coeff * wts[k] / sumWh)
            ale = (target - h[k, c]) / projDt
            acc -= divHU + ale
            w[k, c] = acc
        end
    end
end

# Omega VertAdv::computeVerticalFluxes. Interfaces 1 and NV+1 carry no flux;
# 2 and NV use the thickness-weighted 2nd-order flux; interior interfaces the
# requested order. With FCT the upwind flux is stored in `lo` and removed from
# the high-order flux.
@kernel function vert_flux!(flx, lo, @Const(tr), @Const(h), @Const(w), @Const(coef3rd),
                            ::Val{NT}, ::Val{NV}, ::Val{O}, ::Val{FCT}) where {NT, NV, O, FCT}
    c = @index(Global, Linear)
    @inbounds begin
        c3 = coef3rd[1]
        for l in 1:NT
            flx[l, 1, c] = 0.0
            flx[l, NV + 1, c] = 0.0
            lo[l, 1, c] = 0.0
            lo[l, NV + 1, c] = 0.0
        end
        for k in 2:NV
            wk = w[k, c]
            invSum = 1.0 / (h[k - 1, c] + h[k, c])
            wK = h[k - 1, c] * invSum
            wKm1 = h[k, c] * invSum
            for l in 1:NT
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
        end
    end
end

# Omega VertAdv::computeStdVAdvTend
@kernel function vert_std_tend!(tend, @Const(flx), ::Val{NT}, ::Val{NV}) where {NT, NV}
    c = @index(Global, Linear)
    @inbounds for k in 1:NV, l in 1:NT
        tend[l, k, c] += flx[l, k + 1, c] - flx[l, k, c]
    end
end

@kernel function prov_tracers!(prov, @Const(tr), @Const(h), @Const(tend), @Const(hProv), @Const(dt),
                               ::Val{NT}, ::Val{NV}) where {NT, NV}
    c = @index(Global, Linear)
    @inbounds for k in 1:NV, l in 1:NT
        prov[l, k, c] = (tr[l, k, c] * h[k, c] + dt[1] * tend[l, k, c]) / hProv[k, c]
    end
end

# Omega VertAdv::computeFCTVAdvTend: column-wise limiter of the remaining
# high-order vertical flux (bounds from the provisional tracers in the layer and
# its vertical neighbours).
@kernel function vert_fct_tend!(tend, flxIn, flxOut, work, @Const(tr), @Const(hProv), @Const(w),
                                @Const(flx), @Const(lo), @Const(dt),
                                ::Val{NT}, ::Val{NV}) where {NT, NV}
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
                wt = lo[l, k + 1, c] - lo[l, k, c]
                fin = max(0.0, flx[l, k + 1, c]) - min(0.0, flx[l, k, c])
                fout = min(0.0, flx[l, k + 1, c]) - max(0.0, flx[l, k, c])
                th = t * hProv[k, c]
                tMinNew = (th + dtv * (wt + fout)) * invNew
                tMaxNew = (th + dtv * (wt + fin)) * invNew
                tUp = (th + dtv * wt) * invNew
                sIn = (tmax - tUp) / (tMaxNew - tUp + FCT_EPS)
                sOut = (tUp - tmin) / (tUp - tMinNew + FCT_EPS)
                work[l, k, c] = wt
                flxIn[l, k, c] = min(1.0, max(0.0, sIn))
                flxOut[l, k, c] = min(1.0, max(0.0, sOut))
            end
        end
        for k in 1:NV, l in 1:NT
            # rescaled fluxes through the top (k) and bottom (k+1) interfaces
            rTop = 0.0
            if k > 1
                f = flx[l, k, c]
                rTop = max(0.0, f) * min(flxOut[l, k, c], flxIn[l, k - 1, c]) +
                       min(0.0, f) * min(flxOut[l, k - 1, c], flxIn[l, k, c])
            end
            rBot = 0.0
            if k < NV
                f = flx[l, k + 1, c]
                rBot = max(0.0, f) * min(flxOut[l, k + 1, c], flxIn[l, k, c]) +
                       min(0.0, f) * min(flxOut[l, k, c], flxIn[l, k + 1, c])
            end
            tend[l, k, c] += work[l, k, c] + rBot - rTop
        end
    end
end

end
