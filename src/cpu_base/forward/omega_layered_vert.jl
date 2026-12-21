# ---------------------------------------------------------------------------
# Omega multilayer dynamics: vertical tracer advection on each column's active
# layers [MinLayerCell, MaxLayerCell] (Milestone 4: meshes whose columns have
# different numbers of layers).
# ---------------------------------------------------------------------------
#
# Ported from components/omega/src/ocn/VertAdv.cpp (e17561c):
# computeVerticalFluxes, computeStdVAdvTend, computeFCTVAdvTend. On a full
# column (KMin = 1, KMax = N) these kernels perform the operations of the
# Milestone 2 kernels TracerTendency.vert_flux!, vert_std_tend! and
# vert_fct_tend!, except that the FCT tendency adds the rescaled flux
# difference as Omega does (work + (rBot - rTop)). Interfaces outside
# [KMin + 1, KMax] carry no flux.

@kernel function olv_vert_flux!(flx, lo, tr, h, w, coef3rd,
                                minLC, maxLC, ::Val{NT}, ::Val{NV}, ::Val{O},
                                ::Val{FCT}) where {NT, NV, O, FCT}
    c = @index(Global, Linear)
    @inbounds begin
        c3 = coef3rd[1]
        kmin = minLC[c]; kmax = maxLC[c]
        for l in 1:NT
            flx[l, 1, c] = 0.0
            lo[l, 1, c] = 0.0
        end
        for k in 2:NV + 1
            if k >= kmin + 1 && k <= kmax
                wk = w[k, c]
                invSum = 1.0 / (h[k - 1, c] + h[k, c])
                wK = h[k - 1, c] * invSum
                wKm1 = h[k, c] * invSum
                for l in 1:NT
                    f = 0.0
                    if O == 2 || k == kmin + 1 || k == kmax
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
            else
                for l in 1:NT
                    flx[l, k, c] = 0.0
                    lo[l, k, c] = 0.0
                end
            end
        end
    end
end

@kernel function olv_vert_std_tend!(tend, flx, minLC, maxLC,
                                    ::Val{NT}, ::Val{NV}) where {NT, NV}
    c = @index(Global, Linear)
    @inbounds for k in 1:NV, l in 1:NT
        if k >= minLC[c] && k <= maxLC[c]
            tend[l, k, c] += flx[l, k + 1, c] - flx[l, k, c]
        end
    end
end

@kernel function olv_vert_fct_tend!(tend, flxIn, flxOut, work, tr, hProv,
                                    w, flx, lo, dt,
                                    minLC, maxLC, ::Val{NT},
                                    ::Val{NV}, ::Val{FD}=Val(nothing)) where {NT, NV, FD}
    c = @index(Global, Linear)
    @inbounds begin
        dtv = dt[1]
        kmin = minLC[c]; kmax = maxLC[c]
        for k in 1:NV
            if k >= kmin && k <= kmax
                invNew = 1.0 / (hProv[k, c] + dtv * (w[k + 1, c] - w[k, c]))
                for l in 1:NT
                    t = tr[l, k, c]
                    tmax = t
                    tmin = t
                    if k > kmin
                        tmax = max(tmax, tr[l, k - 1, c])
                        tmin = min(tmin, tr[l, k - 1, c])
                    end
                    if k < kmax
                        tmax = max(tmax, tr[l, k + 1, c])
                        tmin = min(tmin, tr[l, k + 1, c])
                    end
                    if FD !== nothing
                        # bound ties (absent neighbours: NaN, never tied)
                        tu = k > kmin ? tr[l, k - 1, c] : NaN
                        tb = k < kmax ? tr[l, k + 1, c] : NaN
                        tmax = TracerTendency.fct_bound(tmax, (t, tu, tb), Val(FD))
                        tmin = TracerTendency.fct_bound(tmin, (t, tu, tb), Val(FD))
                    end
                    wt = lo[l, k + 1, c] - lo[l, k, c]
                    if FD === nothing   # stock: the former source, verbatim (GPU bitwise)
                        fin = max(0.0, flx[l, k + 1, c]) - min(0.0, flx[l, k, c])
                        fout = min(0.0, flx[l, k + 1, c]) - max(0.0, flx[l, k, c])
                    else
                        fin = TracerTendency.fct_pos(flx[l, k + 1, c], lo[l, k + 1, c], Val(FD)) -
                              TracerTendency.fct_neg(flx[l, k, c], lo[l, k, c], Val(FD))
                        fout = TracerTendency.fct_neg(flx[l, k + 1, c], lo[l, k + 1, c], Val(FD)) -
                               TracerTendency.fct_pos(flx[l, k, c], lo[l, k, c], Val(FD))
                    end
                    th = t * hProv[k, c]
                    tMinNew = (th + dtv * (wt + fout)) * invNew
                    tMaxNew = (th + dtv * (wt + fin)) * invNew
                    tUp = (th + dtv * wt) * invNew
                    if FD === nothing
                        sIn = (tmax - tUp) / (tMaxNew - tUp + TracerTendency.FCT_EPS)
                        sOut = (tUp - tmin) / (tUp - tMinNew + TracerTendency.FCT_EPS)
                        work[l, k, c] = wt
                        flxIn[l, k, c] = min(1.0, max(0.0, sIn))
                        flxOut[l, k, c] = min(1.0, max(0.0, sOut))
                    else
                        nIn = tmax - tUp; dIn = tMaxNew - tUp + TracerTendency.FCT_EPS
                        nOut = tUp - tmin; dOut = tUp - tMinNew + TracerTendency.FCT_EPS
                        sIn = nIn / dIn
                        sOut = nOut / dOut
                        sc = max(abs(tmax), abs(tmin))
                        work[l, k, c] = wt
                        flxIn[l, k, c] = TracerTendency.fct_limit(sIn, nIn, dIn, sc, Val(FD))
                        flxOut[l, k, c] = TracerTendency.fct_limit(sOut, nOut, dOut, sc, Val(FD))
                    end
                end
            end
        end
        for k in 1:NV, l in 1:NT
            if k >= kmin && k <= kmax
                # rescaled fluxes through the top (k) and bottom (k+1) interfaces
                rTop = 0.0
                if k > kmin
                    f = flx[l, k, c]
                    if FD === nothing
                        rTop = max(0.0, f) * min(flxOut[l, k, c], flxIn[l, k - 1, c]) +
                               min(0.0, f) * min(flxOut[l, k - 1, c], flxIn[l, k, c])
                    else
                        rTop = TracerTendency.fct_rescaled(f, flxOut[l, k, c], flxIn[l, k - 1, c],
                                                           flxOut[l, k - 1, c], flxIn[l, k, c],
                                                           lo[l, k, c], Val(FD))
                    end
                end
                rBot = 0.0
                if k < kmax
                    f = flx[l, k + 1, c]
                    if FD === nothing
                        rBot = max(0.0, f) * min(flxOut[l, k + 1, c], flxIn[l, k, c]) +
                               min(0.0, f) * min(flxOut[l, k, c], flxIn[l, k + 1, c])
                    else
                        rBot = TracerTendency.fct_rescaled(f, flxOut[l, k + 1, c], flxIn[l, k, c],
                                                           flxOut[l, k, c], flxIn[l, k + 1, c],
                                                           lo[l, k + 1, c], Val(FD))
                    end
                end
                # Omega: WorkTend(K) += RescaledFlux(K+1) - RescaledFlux(K)
                tend[l, k, c] += work[l, k, c] + (rBot - rTop)
            end
        end
    end
end
