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

# olv_vert_flux! and olv_vert_std_tend! run one thread per (interface|level,
# column) (`ndrange = (N + 1, nC)` and `(N, nC)`, workgroups `column_wg`),
# tracer loops unrolled on GPUs (maybe_static_foreach); olv_vert_fct_tend! keeps one thread
# per column (the GPU path uses its 2-D split olv_vert_fct_bounds! + olv_vert_fct_apply!).

@kernel function olv_vert_flux!(flx, lo, tr, h, w, coef3rd,
                                minLC, maxLC, ::Val{NT}, ::Val{NV}, ::Val{O},
                                ::Val{FCT}) where {NT, NV, O, FCT}
    k, c = @index(Global, NTuple)
    @inbounds begin
        kmin = minLC[c]; kmax = maxLC[c]
        if k >= 2 && k >= kmin + 1 && k <= kmax
            wk = w[k, c]
            invSum = 1.0 / (h[k - 1, c] + h[k, c])
            wK = h[k - 1, c] * invSum
            wKm1 = h[k, c] * invSum
            maybe_static_foreach(olv_vert_flux_tracer!, Val(NT), unroll_on(tr), k, c, flx, lo, tr,
                                 wk, wK, wKm1,
                                 coef3rd[1], kmin, kmax, Val(O), Val(FCT))
        else
            maybe_static_foreach(olv_zero_tracer!, Val(NT), unroll_on(tr), k, c, flx, lo)
        end
    end
end

@inline function olv_zero_tracer!(l, k, c, flx, lo)
    @inbounds begin
        flx[l, k, c] = 0.0
        lo[l, k, c] = 0.0
    end
    return nothing
end

@inline function olv_vert_flux_tracer!(l, k, c, flx, lo, tr, wk, wK, wKm1, c3, kmin, kmax,
                                       ::Val{O}, ::Val{FCT}) where {O, FCT}
    @inbounds begin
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
    return nothing
end

@kernel function olv_vert_std_tend!(tend, flx, minLC, maxLC,
                                    ::Val{NT}, ::Val{NV}) where {NT, NV}
    k, c = @index(Global, NTuple)
    @inbounds if k >= minLC[c] && k <= maxLC[c]
        maybe_static_foreach(olv_vert_std_tend_tracer!, Val(NT), unroll_on(flx), k, c, tend, flx)
    end
end

@inline function olv_vert_std_tend_tracer!(l, k, c, tend, flx)
    @inbounds tend[l, k, c] += flx[l, k + 1, c] - flx[l, k, c]
    return nothing
end

# olv_vert_fct_bounds! + olv_vert_fct_apply!: olv_vert_fct_tend! split into its two
# passes, one thread per (level, column) (`ndrange = (N, nC)`, `column_wg(N)`), tracer
# loop unrolled on GPUs. Pass 1 (work, flxIn, flxOut) of a level depends only on the
# inputs, pass 2 (tend) only on pass 1 of the level and its two neighbours, so the
# column loops carry no dependency: each element gets exactly the operations of
# olv_vert_fct_tend!. The launch is split instead of looped so Enzyme's reverse kernel
# needs no device-malloc'd per-thread cache of the column loop (olv_vert_fct_tend!
# was 98% of the bc10 GPU adjoint, perf_3d section 4). olv_vert_fct_tend! is kept (CPU
# tests launch it directly).
@kernel function olv_vert_fct_bounds!(flxIn, flxOut, work, tr, hProv, w, flx, lo, dt,
                                      minLC, maxLC, ::Val{NT}, ::Val{NV},
                                      ::Val{FD}=Val(nothing)) where {NT, NV, FD}
    k, c = @index(Global, NTuple)
    @inbounds begin
        kmin = minLC[c]; kmax = maxLC[c]
        if k >= kmin && k <= kmax
            dtv = dt[1]
            # explicit fma: the contraction NVPTX applies to these sums in olv_vert_fct_tend!
            # (fma(dt, x, h) and fma(dt, x, t h) with t h rounded first); left to the compiler,
            # the unrolled tracer loop here is contracted differently for the first tracer
            # (fma(t, h, dt x)), which changes the limiter factors at round-off. GPU only.
            invNew = 1.0 / fma(dtv, w[k + 1, c] - w[k, c], hProv[k, c])
            maybe_static_foreach(olv_vert_fct_bounds_tracer!, Val(NT), unroll_on(tr), k, c,
                                 flxIn, flxOut, work, tr, hProv, flx, lo, dtv, invNew, kmin, kmax,
                                 Val(FD), unroll_on(tr))
        end
    end
end

# FD: Advection.FCTDerivative (TracerTendency.fct_deriv_option). Stock (nothing) is the
# adperf arithmetic verbatim; Band/Frozen change derivatives only (the rules of
# olv_vert_fct_tend!, see the comment block after TracerTendency.fct_factor), every value
# is the stock expression (same fma form).
@inline function olv_vert_fct_bounds_tracer!(l, k, c, flxIn, flxOut, work, tr, hProv, flx, lo,
                                             dtv, invNew, kmin, kmax, ::Val{FD},
                                             ::Val{DEV}=Val(true)) where {FD, DEV}
    @inbounds begin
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
        if FD === nothing   # stock: the adperf source, verbatim
            fin = max(0.0, flx[l, k + 1, c]) - min(0.0, flx[l, k, c])
            fout = min(0.0, flx[l, k + 1, c]) - max(0.0, flx[l, k, c])
        else
            fin = TracerTendency.fct_pos(flx[l, k + 1, c], lo[l, k + 1, c], Val(FD)) -
                  TracerTendency.fct_neg(flx[l, k, c], lo[l, k, c], Val(FD))
            fout = TracerTendency.fct_neg(flx[l, k + 1, c], lo[l, k + 1, c], Val(FD)) -
                   TracerTendency.fct_pos(flx[l, k, c], lo[l, k, c], Val(FD))
        end
        th = t * hProv[k, c]
        XMin = fma(dtv, wt + fout, th)
        tMinNew = XMin * invNew
        tUp = fma(dtv, wt, th) * invNew
        # tMaxNew - tUp as one fma, fma(XMax, invNew, -tUp) with XMax * invNew = tMaxNew: the
        # contraction ptxas applies here in the plain kernel (checked bitwise against host
        # emulations on overflow, release/fix REPORT P2). Left implicit, the Enzyme
        # forward-mode kernel is contracted differently (tMaxNew and tUp rounded, then
        # subtracted), so its primal limiter factor flxIn differed from the plain one by an
        # ulp, and GPU JVPs followed another FCT-tie trajectory. GPU only.
        dMax = fma(fma(dtv, wt + fin, th), invNew, -tUp)
        if FD === nothing
            sIn = (tmax - tUp) / (dMax + TracerTendency.FCT_EPS)
            sOut = (tUp - tmin) / (tUp - tMinNew + TracerTendency.FCT_EPS)
            work[l, k, c] = wt
            flxIn[l, k, c] = min(1.0, max(0.0, sIn))
            flxOut[l, k, c] = min(1.0, max(0.0, sOut))
        else
            # Device arrays (DEV = unroll_on(tr), compile time): tUp - tMinNew as one fma,
            # fma(-XMin, invNew, tUp) with XMin * invNew = tMinNew, the contraction ptxas applies
            # here in the plain Band/Frozen kernel (the Stock kernel rounds both; checked bitwise
            # against host emulations on overflow, release/fix REPORT, open item 1). Left
            # implicit, the Enzyme reverse kernel's augmented primal rounded both, so its flxOut
            # differed from the plain one by an ulp and GPU reverse-mode gradients followed
            # another trajectory. Host arrays keep the stock rounding (the CPU does not
            # contract), so on the CPU every Band/Frozen value stays bitwise the Stock one.
            nIn = tmax - tUp; dIn = dMax + TracerTendency.FCT_EPS
            nOut = tUp - tmin
            dOut = (DEV ? fma(-XMin, invNew, tUp) : tUp - tMinNew) + TracerTendency.FCT_EPS
            sIn = nIn / dIn
            sOut = nOut / dOut
            sc = max(abs(tmax), abs(tmin))
            work[l, k, c] = wt
            flxIn[l, k, c] = TracerTendency.fct_limit(sIn, nIn, dIn, sc, Val(FD))
            flxOut[l, k, c] = TracerTendency.fct_limit(sOut, nOut, dOut, sc, Val(FD))
        end
    end
    return nothing
end

# `lo` (the upwind flux) is read only with Band/Frozen (sign rule of fct_rescaled)
@kernel function olv_vert_fct_apply!(tend, flxIn, flxOut, work, flx, minLC, maxLC,
                                     ::Val{NT}, ::Val{NV}, ::Val{FD}=Val(nothing),
                                     lo=nothing) where {NT, NV, FD}
    k, c = @index(Global, NTuple)
    @inbounds begin
        kmin = minLC[c]; kmax = maxLC[c]
        if k >= kmin && k <= kmax
            maybe_static_foreach(olv_vert_fct_apply_tracer!, Val(NT), unroll_on(tend), k, c,
                                 tend, flxIn, flxOut, work, flx, kmin, kmax, lo, Val(FD))
        end
    end
end

@inline function olv_vert_fct_apply_tracer!(l, k, c, tend, flxIn, flxOut, work, flx, kmin, kmax,
                                            lo, ::Val{FD}) where {FD}
    @inbounds begin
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
    return nothing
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
