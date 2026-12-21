# ---------------------------------------------------------------------------
# Omega multilayer dynamics: horizontal tracer advection on the active layers
# (Milestone 4: columns with different numbers of layers).
# ---------------------------------------------------------------------------
#
# Ported from components/omega/src/ocn/TendencyTerms.h (e17561c),
# TracerHorzAdvOnCell: the standard flux (operator() on edges and cells) and
# the flux-corrected transport (FCTProvisionaLayerThicknesses, FCTTracerMinMax,
# FCTHighAndLowOrderFlux, FCTFluxInOut, FCTRescaleHighOrderFlux,
# FCTAccumulateHighOrderFlux). Edge loops run over [MinLayerEdgeBot,
# MaxLayerEdgeTop] (empty on walls), cell loops over [MinLayerCell,
# MaxLayerCell], the min/max over the layers active in both cells, and the
# high-order stencil over the layers active in each stencil cell.
#
# On full-depth columns the FCT kernels perform the operations of the
# Milestone 2 kernels (TracerTendency.fct_*), which the column tasks were
# validated with. The standard (non-FCT) flux divergence follows Omega's order
# (accumulate s F / A per layer, then add to the tendency).
# `F` is FluxPseudoThickEdge * NormalTransportVelocity (`Diag.thicknessFlux`).
# One thread per (level, edge|cell) (`ndrange = (N, n)`, workgroups
# `column_wg(N)`), tracer and neighbour loops unrolled at compile time on GPUs
# (maybe_static_foreach / maybe_static_reduce with unroll_on: no loop is left
# for Enzyme's reverse kernels to cache; loops on the CPU, where unrolling makes
# the reverse kernels slower), and every output gets the same operations in
# the same order as in the former per-column loops.

@kernel function olt_std_flux_edge!(hoFlux, tr, flux, cellsOnEdge,
                                    dvEdge, nAdv, advCells, coefs,
                                    coefs3, mask, coef3rd,
                                    minLEB, maxLET,
                                    ::Val{NT}, ::Val{NV}, ::Val{MA}) where {NT, NV, MA}
    k, e = @index(Global, NTuple)
    @inbounds if k >= minLEB[e] && k <= maxLET[e]
        c1 = cellsOnEdge[1, e]; c2 = cellsOnEdge[2, e]
        f = flux[k, e]
        m = mask[k, e]
        sgn = copysign(1.0, f)
        maybe_static_foreach(olt_std_flux_tracer!, Val(NT), unroll_on(tr), k, e, hoFlux, tr, f, m,
                             sgn,
                             dvEdge[e], coef3rd[1], c1, c2, nAdv[e], advCells, coefs, coefs3,
                             Val(MA))
    else
        maybe_static_foreach(olt_zero_tracer!, Val(NT), unroll_on(tr), k, e, hoFlux)
    end
end

@inline function olt_zero_tracer!(l, k, i, x)
    @inbounds x[l, k, i] = 0.0
    return nothing
end

@inline function olt_std_flux_tracer!(l, k, e, hoFlux, tr, f, m, sgn, dv, c3, c1, c2, n,
                                      advCells, coefs, coefs3, ::Val{MA}) where {MA}
    @inbounds begin
        acc = dv * 0.5 * f * (1.0 - m) * (tr[l, k, c2] + tr[l, k, c1])
        hoFlux[l, k, e] = maybe_static_reduce(olt_std_flux_term, acc, Val(MA), unroll_on(advCells),
                                              l, k, e, n, f, m,
                                              sgn, c3, advCells, coefs, coefs3, tr)
    end
    return nothing
end

@inline function olt_std_flux_term(i, acc, l, k, e, n, f, m, sgn, c3, advCells, coefs,
                                   coefs3, tr)
    @inbounds if i <= n
        c = advCells[i, e]
        acc += (coefs[i, e] + c3 * sgn * coefs3[i, e]) * f * tr[l, k, c] * m
    end
    return acc
end

@kernel function olt_std_flux_div!(tend, flx, nEdgesOnCell, edgesOnCell,
                                   edgeSignOnCell, areaCell, minLEB,
                                   maxLET, minLC, maxLC,
                                   ::Val{NT}, ::Val{NV}, ::Val{ME}) where {NT, NV, ME}
    k, c = @index(Global, NTuple)
    @inbounds if k >= minLC[c] && k <= maxLC[c]
        invA = 1.0 / areaCell[c]
        maybe_static_foreach(olt_std_flux_div_tracer!, Val(NT), unroll_on(flx), k, c, tend, flx,
                             nEdgesOnCell[c],
                             edgesOnCell, edgeSignOnCell, invA, minLEB, maxLET, Val(ME))
    end
end

@inline function olt_std_flux_div_tracer!(l, k, c, tend, flx, nE, edgesOnCell,
                                          edgeSignOnCell, invA, minLEB, maxLET,
                                          ::Val{ME}) where {ME}
    @inbounds tend[l, k, c] += maybe_static_reduce(olt_div_term, 0.0, Val(ME),
                                                   unroll_on(edgesOnCell), l, k, c, nE,
                                                   edgesOnCell, edgeSignOnCell, invA, minLEB,
                                                   maxLET, flx)
    return nothing
end

@inline function olt_div_term(i, acc, l, k, c, nE, edgesOnCell, edgeSignOnCell, invA,
                              minLEB, maxLET, flx)
    @inbounds if i <= nE
        e = edgesOnCell[i, c]
        if k >= minLEB[e] && k <= maxLET[e]
            acc += edgeSignOnCell[i, c] * flx[l, k, e] * invA
        end
    end
    return acc
end

# FCTProvisionaLayerThicknesses (HProv, HProvInv)
@kernel function olt_hprov!(hProv, hProvInv, h, flux, nEdgesOnCell,
                            edgesOnCell, edgeSignOnCell, dvEdge,
                            areaCell, dt, minLC, maxLC,
                            ::Val{NV}, ::Val{ME}) where {NV, ME}
    k, c = @index(Global, NTuple)
    @inbounds if k >= minLC[c] && k <= maxLC[c]
        dtInvA = dt[1] / areaCell[c]
        hp = maybe_static_reduce(olt_hprov_term, h[k, c], Val(ME), unroll_on(edgesOnCell), k, c,
                                 nEdgesOnCell[c],
                                 edgesOnCell, edgeSignOnCell, dvEdge, dtInvA, flux)
        hProv[k, c] = hp
        hProvInv[k, c] = 1.0 / hp
    end
end

@inline function olt_hprov_term(i, hp, k, c, nE, edgesOnCell, edgeSignOnCell, dvEdge,
                                dtInvA, flux)
    @inbounds begin
        e = edgesOnCell[i, c]
        if i <= nE && e != 0
            hp += dtInvA * dvEdge[e] * edgeSignOnCell[i, c] * flux[k, e]
        end
    end
    return hp
end

# FCTTracerCurFill + FCTTracerMinMax
@kernel function olt_minmax!(tmin, tmax, tr, nEdgesOnCell, cellsOnCell,
                             minLC, maxLC, ::Val{NT}, ::Val{NV},
                             ::Val{ME}, ::Val{FD}=Val(nothing)) where {NT, NV, ME, FD}
    k, c = @index(Global, NTuple)
    @inbounds if k >= minLC[c] && k <= maxLC[c]
        maybe_static_foreach(olt_minmax_tracer!, Val(NT), unroll_on(tr), k, c, tmin, tmax, tr,
                             nEdgesOnCell[c],
                             cellsOnCell, minLC, maxLC, Val(ME), Val(FD))
    end
end

@inline function olt_minmax_tracer!(l, k, c, tmin, tmax, tr, nE, cellsOnCell, minLC, maxLC,
                                    ::Val{ME}, ::Val{FD}) where {ME, FD}
    @inbounds begin
        t = tr[l, k, c]
        lo, hi = maybe_static_reduce(olt_minmax_term, (t, t), Val(ME), unroll_on(cellsOnCell), l,
                                     k, c, nE, cellsOnCell,
                                     minLC, maxLC, tr)
        if FD !== nothing
            # bound ties (TracerTendency.fct_bound): mean of the candidates within tol |bound|;
            # derivative only
            τh = FD[2] * abs(hi); τl = FD[2] * abs(lo)
            th = abs(t - hi) <= τh; tl = abs(t - lo) <= τl
            acc = (ifelse(th, t, 0.0), ifelse(th, 1.0, 0.0), ifelse(tl, t, 0.0), ifelse(tl, 1.0, 0.0))
            sh, nh, sl, nl = maybe_static_reduce(olt_minmax_tie_term, acc, Val(ME),
                                                 unroll_on(cellsOnCell), l, k, c, nE,
                                                 cellsOnCell, minLC, maxLC, tr, hi, lo, τh, τl)
            lo = TracerTendency.fct_redirect(lo, sl / nl)
            hi = TracerTendency.fct_redirect(hi, sh / nh)
        end
        tmin[l, k, c] = lo
        tmax[l, k, c] = hi
    end
    return nothing
end

@inline function olt_minmax_tie_term(i, acc, l, k, c, nE, cellsOnCell, minLC, maxLC, tr, hi, lo,
                                     τh, τl)
    sh, nh, sl, nl = acc
    @inbounds begin
        cc = cellsOnCell[i, c]
        if i <= nE && cc != 0
            if k >= minLC[cc] && k <= maxLC[cc]
                v = tr[l, k, cc]
                th = abs(v - hi) <= τh; tl = abs(v - lo) <= τl
                sh += ifelse(th, v, 0.0); nh += ifelse(th, 1.0, 0.0)
                sl += ifelse(tl, v, 0.0); nl += ifelse(tl, 1.0, 0.0)
            end
        end
    end
    return (sh, nh, sl, nl)
end

@inline function olt_minmax_term(i, acc, l, k, c, nE, cellsOnCell, minLC, maxLC, tr)
    lo, hi = acc
    @inbounds begin
        cc = cellsOnCell[i, c]
        if i <= nE && cc != 0
            if k >= minLC[cc] && k <= maxLC[cc]
                hi = max(hi, tr[l, k, cc])
                lo = min(lo, tr[l, k, cc])
            end
        end
    end
    return (lo, hi)
end

# FCTHighAndLowOrderFlux
@kernel function olt_fct_edge_flux!(hi, lo, tr, flux, cellsOnEdge,
                                    dvEdge, nAdv, advCells,
                                    coefs, coefs3, mask, coef3rd,
                                    minLEB, maxLET, minLC, maxLC,
                                    ::Val{NT}, ::Val{NV}, ::Val{MA}) where {NT, NV, MA}
    k, e = @index(Global, NTuple)
    @inbounds if k >= minLEB[e] && k <= maxLET[e]
        c1 = cellsOnEdge[1, e]; c2 = cellsOnEdge[2, e]
        f = flux[k, e]
        m = mask[k, e]
        sgn = copysign(1.0, f)
        maybe_static_foreach(olt_fct_edge_flux_tracer!, Val(NT), unroll_on(tr), k, e, hi, lo, tr,
                             f, m, sgn,
                             dvEdge[e], coef3rd[1], c1, c2, nAdv[e], advCells, coefs, coefs3,
                             minLC, maxLC, Val(MA))
    else
        maybe_static_foreach(olt_zero_tracer!, Val(NT), unroll_on(tr), k, e, lo)
        maybe_static_foreach(olt_zero_tracer!, Val(NT), unroll_on(tr), k, e, hi)
    end
end

@inline function olt_fct_edge_flux_tracer!(l, k, e, hi, lo, tr, f, m, sgn, dv, c3, c1, c2,
                                           n, advCells, coefs, coefs3, minLC, maxLC,
                                           ::Val{MA}) where {MA}
    @inbounds begin
        acc = maybe_static_reduce(olt_fct_ho_term, 0.0, Val(MA), unroll_on(advCells), l, k, e, n,
                                  f, m, sgn, c3,
                                  advCells, coefs, coefs3, minLC, maxLC, tr)
        low = dv * (max(0.0, f) * tr[l, k, c1] + min(0.0, f) * tr[l, k, c2])
        acc += (1.0 - m) * (dv * 0.5) * f * (tr[l, k, c1] + tr[l, k, c2])
        lo[l, k, e] = low
        hi[l, k, e] = acc - low
    end
    return nothing
end

@inline function olt_fct_ho_term(i, acc, l, k, e, n, f, m, sgn, c3, advCells, coefs, coefs3,
                                 minLC, maxLC, tr)
    @inbounds if i <= n
        c = advCells[i, e]
        if k >= minLC[c] && k <= maxLC[c]
            acc += f * (coefs[i, e] + c3 * coefs3[i, e] * sgn) * tr[l, k, c] * m
        end
    end
    return acc
end

# FCTFluxInOut
@kernel function olt_fct_in_out!(work, flxIn, flxOut, tr, h, hProvInv,
                                 lo, hi, tmin, tmax,
                                 nEdgesOnCell, edgesOnCell, edgeSignOnCell,
                                 areaCell, dt, minLEB, maxLET,
                                 minLC, maxLC, ::Val{NT}, ::Val{NV},
                                 ::Val{ME}, ::Val{FD}=Val(nothing)) where {NT, NV, ME, FD}
    k, c = @index(Global, NTuple)
    @inbounds if k >= minLC[c] && k <= maxLC[c]
        invA = 1.0 / areaCell[c]
        maybe_static_foreach(olt_fct_in_out_tracer!, Val(NT), unroll_on(tr), k, c, work, flxIn,
                             flxOut, tr,
                             h[k, c], hProvInv[k, c], lo, hi, tmin, tmax, nEdgesOnCell[c],
                             edgesOnCell, edgeSignOnCell, invA, dt[1], minLEB, maxLET, Val(ME),
                             Val(FD))
    end
end

@inline function olt_fct_in_out_tracer!(l, k, c, work, flxIn, flxOut, tr, hk, hpi, lo, hi,
                                        tmin, tmax, nE, edgesOnCell, edgeSignOnCell, invA,
                                        dtv, minLEB, maxLET, ::Val{ME}, ::Val{FD}) where {ME, FD}
    @inbounds begin
        wt, fin, fout = maybe_static_reduce(olt_in_out_term, (0.0, 0.0, 0.0), Val(ME),
                                            unroll_on(edgesOnCell), l, k, c,
                                            nE, edgesOnCell, edgeSignOnCell, invA, minLEB,
                                            maxLET, lo, hi, Val(FD))
        tUp = (tr[l, k, c] * hk + dtv * wt) * hpi
        tMinNew = tUp + dtv * fout * hpi
        tMaxNew = tUp + dtv * fin * hpi
        if FD === nothing   # stock: the former source, verbatim (GPU bitwise)
            sIn = (tmax[l, k, c] - tUp) / (tMaxNew - tUp + TracerTendency.FCT_EPS)
            sOut = (tUp - tmin[l, k, c]) / (tUp - tMinNew + TracerTendency.FCT_EPS)
            work[l, k, c] = wt
            flxIn[l, k, c] = min(1.0, max(0.0, sIn))
            flxOut[l, k, c] = min(1.0, max(0.0, sOut))
        else
            tmx = tmax[l, k, c]; tmn = tmin[l, k, c]
            nIn = tmx - tUp; dIn = tMaxNew - tUp + TracerTendency.FCT_EPS
            nOut = tUp - tmn; dOut = tUp - tMinNew + TracerTendency.FCT_EPS
            sIn = nIn / dIn
            sOut = nOut / dOut
            sc = max(abs(tmx), abs(tmn))
            work[l, k, c] = wt
            flxIn[l, k, c] = TracerTendency.fct_limit(sIn, nIn, dIn, sc, Val(FD))
            flxOut[l, k, c] = TracerTendency.fct_limit(sOut, nOut, dOut, sc, Val(FD))
        end
    end
    return nothing
end

@inline function olt_in_out_term(i, acc, l, k, c, nE, edgesOnCell, edgeSignOnCell, invA,
                                 minLEB, maxLET, lo, hi, fd::Val=Val(nothing))
    wt, fin, fout = acc
    @inbounds if i <= nE
        e = edgesOnCell[i, c]
        if k >= minLEB[e] && k <= maxLET[e]
            sf = edgeSignOnCell[i, c] * invA
            if fd isa Val{nothing}   # stock: the former source, verbatim (GPU bitwise)
                wt += sf * lo[l, k, e]
                fout += min(0.0, sf * hi[l, k, e])
                fin += max(0.0, sf * hi[l, k, e])
            else
                # the same wt update as stock (a second use of sf * lo would change the
                # GPU FMA contraction); |sf * lo| = |lo| invA
                wt += sf * lo[l, k, e]
                sl = abs(lo[l, k, e]) * invA
                fout += TracerTendency.fct_neg(sf * hi[l, k, e], sl, fd)
                fin += TracerTendency.fct_pos(sf * hi[l, k, e], sl, fd)
            end
        end
    end
    return (wt, fin, fout)
end

# FCTRescaleHighOrderFlux
@kernel function olt_fct_rescale!(hi, flxIn, flxOut, cellsOnEdge,
                                  minLEB, maxLET, ::Val{NT}, ::Val{NV}, lo=nothing,
                                  ::Val{FD}=Val(nothing)) where {NT, NV, FD}
    k, e = @index(Global, NTuple)
    @inbounds if k >= minLEB[e] && k <= maxLET[e]
        maybe_static_foreach(olt_fct_rescale_tracer!, Val(NT), unroll_on(hi), k, e, hi, flxIn,
                             flxOut,
                             cellsOnEdge[1, e], cellsOnEdge[2, e], lo, Val(FD))
    end
end

@inline function olt_fct_rescale_tracer!(l, k, e, hi, flxIn, flxOut, c1, c2, lo, ::Val{FD}) where {FD}
    @inbounds begin
        f = hi[l, k, e]
        if FD === nothing
            hi[l, k, e] = max(0.0, f) * min(flxOut[l, k, c1], flxIn[l, k, c2]) +
                          min(0.0, f) * min(flxIn[l, k, c1], flxOut[l, k, c2])
        else
            hi[l, k, e] = TracerTendency.fct_rescaled(f, flxOut[l, k, c1], flxIn[l, k, c2],
                                                      flxIn[l, k, c1], flxOut[l, k, c2],
                                                      lo[l, k, e], Val(FD))
        end
    end
    return nothing
end

# FCTAccumulateHighOrderFlux
@kernel function olt_fct_accumulate!(tend, work, hi, nEdgesOnCell,
                                     edgesOnCell, edgeSignOnCell, areaCell,
                                     minLEB, maxLET, minLC, maxLC,
                                     ::Val{NT}, ::Val{NV}, ::Val{ME}) where {NT, NV, ME}
    k, c = @index(Global, NTuple)
    @inbounds if k >= minLC[c] && k <= maxLC[c]
        invA = 1.0 / areaCell[c]
        maybe_static_foreach(olt_fct_accumulate_tracer!, Val(NT), unroll_on(hi), k, c, tend, work,
                             hi,
                             nEdgesOnCell[c], edgesOnCell, edgeSignOnCell, invA, minLEB, maxLET,
                             Val(ME))
    end
end

@inline function olt_fct_accumulate_tracer!(l, k, c, tend, work, hi, nE, edgesOnCell,
                                            edgeSignOnCell, invA, minLEB, maxLET,
                                            ::Val{ME}) where {ME}
    @inbounds begin
        wt = maybe_static_reduce(olt_accumulate_term, work[l, k, c], Val(ME),
                                 unroll_on(edgesOnCell), l, k, c, nE,
                                 edgesOnCell, edgeSignOnCell, invA, minLEB, maxLET, hi)
        work[l, k, c] = wt
        tend[l, k, c] += wt
    end
    return nothing
end

@inline function olt_accumulate_term(i, wt, l, k, c, nE, edgesOnCell, edgeSignOnCell, invA,
                                     minLEB, maxLET, hi)
    @inbounds if i <= nE
        e = edgesOnCell[i, c]
        if k >= minLEB[e] && k <= maxLET[e]
            wt += invA * edgeSignOnCell[i, c] * hi[l, k, e]
        end
    end
    return wt
end

"""
    layered_tracer_hadv!(L, Tend, tr, h, Diag, Mesh, dt)

Tendencies::computeTracerTendenciesOnly, horizontal advection part
(TracerHorzAdvOnCell, standard or FCT per the options) on the active layers.
"""
function layered_tracer_hadv!(L, Tend, tr, h, Diag, Mesh, dt; nthreads=DEFAULT_NTHREADS)
    o = layered_options(L); a = L.a
    VFD = Val(get(o, :fctDeriv, nothing))   # Advection.FCTDerivative (nothing = stock)
    o.trHAdv === :none && return nothing
    tend = Tend.tendTracers
    backend = KA.get_backend(tend)
    S = Tend.tracerScratch
    T = Mesh.Transport
    C = Mesh.HorzMesh.PrimaryCells; E = Mesh.HorzMesh.Edges
    nC, nE = C.nCells, E.nEdges
    N = Mesh.VertMesh.nVertLevels; WG = column_wg(N)
    VNT = Val(size(tend, 1)); VNV = Val(N)
    VME = Val(size(C.edgesOnCell, 1)); VMA = Val(size(T.advCellsForEdge, 1))
    F = Diag.thicknessFlux
    if o.trHAdv === :std
        olt_std_flux_edge!(backend, WG)(S.hoFlux, tr, F, E.cellsOnEdge, E.dvEdge,
                                        T.nAdvCellsForEdge, T.advCellsForEdge, T.advCoefs,
                                        T.advCoefs3rd, T.advMaskHighOrder, T.coef3rd,
                                        a.minLEB, a.maxLET, VNT, VNV, VMA, ndrange=(N, nE))
        olt_std_flux_div!(backend, WG)(tend, S.hoFlux, C.nEdgesOnCell, C.edgesOnCell,
                                       C.edgeSignOnCell, C.areaCell, a.minLEB, a.maxLET,
                                       a.minLC, a.maxLC, VNT, VNV, VME, ndrange=(N, nC))
        return nothing
    end
    olt_hprov!(backend, WG)(S.hProv, S.hProvInv, h, F, C.nEdgesOnCell, C.edgesOnCell,
                            C.edgeSignOnCell, E.dvEdge, C.areaCell, dt, a.minLC, a.maxLC,
                            VNV, VME, ndrange=(N, nC))
    olt_minmax!(backend, WG)(S.tracerMin, S.tracerMax, tr, C.nEdgesOnCell, C.cellsOnCell,
                             a.minLC, a.maxLC, VNT, VNV, VME, VFD, ndrange=(N, nC))
    olt_fct_edge_flux!(backend, WG)(S.hoFlux, S.loFlux, tr, F, E.cellsOnEdge, E.dvEdge,
                                    T.nAdvCellsForEdge, T.advCellsForEdge, T.advCoefs,
                                    T.advCoefs3rd, T.advMaskHighOrder, T.coef3rd, a.minLEB,
                                    a.maxLET, a.minLC, a.maxLC, VNT, VNV, VMA, ndrange=(N, nE))
    olt_fct_in_out!(backend, WG)(S.work, S.flxIn, S.flxOut, tr, h, S.hProvInv, S.loFlux,
                                 S.hoFlux, S.tracerMin, S.tracerMax, C.nEdgesOnCell,
                                 C.edgesOnCell, C.edgeSignOnCell, C.areaCell, dt, a.minLEB,
                                 a.maxLET, a.minLC, a.maxLC, VNT, VNV, VME, VFD, ndrange=(N, nC))
    olt_fct_rescale!(backend, WG)(S.hoFlux, S.flxIn, S.flxOut, E.cellsOnEdge, a.minLEB,
                                  a.maxLET, VNT, VNV, S.loFlux, VFD, ndrange=(N, nE))
    olt_fct_accumulate!(backend, WG)(tend, S.work, S.hoFlux, C.nEdgesOnCell, C.edgesOnCell,
                                     C.edgeSignOnCell, C.areaCell, a.minLEB, a.maxLET,
                                     a.minLC, a.maxLC, VNT, VNV, VME, ndrange=(N, nC))
    return nothing
end
