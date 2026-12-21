"""
    OmegaPGrad

Horizontal pressure gradient ported from Omega
`components/omega/src/ocn/{PGrad.h, PGrad.cpp, PGradRecon.h, PGradFiniteVolume.h}`.

- `pgrad_centered!`  -- `PressureGradCentered`: Montgomery-potential form,
  `-grad(M) + pMid_e * grad(alpha) - grad(tidal + SAL)` with
  `M = p_interface * alpha_k + g z_interface` averaged over the layer's two
  interfaces.
- `pgrad_finite_volume!` -- `PressureGradFiniteVolume`: layer mean of the
  fixed-pressure geopotential difference across the edge,
  `-(g/dc) <dz>_k - grad(tidal + SAL)`, built from
  1. mean-preserving linear reconstruction of Ct, Sa in pressure
     (`recon_slopes!`, PGradRecon.h);
  2. a per-edge column scan (`fv_column_scan!`, PressureGrad::computeColumnScan):
     Gauss-Legendre quadrature of the matched-pressure specific-volume contrast
     with one EOS expansion shared by both columns (PGradFiniteVolume.h
     `buildEdgeEos`), anchored at the sea floor and accumulated upward;
  3. the per-layer assembly (`fv_tendency_kernel!`).
- `pgrad_barotropic!` -- `BarotropicPressureGradOnEdge` (split-explicit).

All tendencies are *added* to `Tend` (`(N, nEdges)`), multiplied by the edge
mask (active layers `minLayerEdgeBot[e]:maxLayerEdgeTop[e]`). Edge direction is
`cellsOnEdge[1,e] -> cellsOnEdge[2,e]` (Omega's ICell0 -> ICell1).

Differences from Omega that are not arithmetic:
- `findLayerForPress` walks from a hint with `while` loops; here
  `find_layer_for_press` is a fixed-iteration binary search (static bound from
  `Val(N)`, AD-friendly). Both return the layer whose interfaces bracket the
  pressure, clamped to the column; at an exact tie with an interface pressure
  this one picks the deeper layer (as the Polaris Python oracle's
  `searchsorted(..., side='right')` does), Omega's walk picks depending on the
  hint. Ties have measure zero for Gauss points.
- Non-smooth operations (documented for AD): the layer lookup (integer, no
  derivative; the FV result is piecewise smooth in the state, with kinks where
  a quadrature pressure crosses a column interface), the
  `DeltaPress > 0` test, and the zero slope for a single-layer column.
"""
module OmegaPGrad

using KernelAbstractions
const KA = KernelAbstractions
using ..OmegaConstants
import ..static_reduce, ..static_foreach, ..maybe_static_reduce, ..unroll_on, ..column_wg

export pgrad_centered!, pgrad_finite_volume!, pgrad_barotropic!, PGradFVWorkspace,
       recon_slopes!, fv_column_scan!, gauss_legendre, find_layer_for_press

const NTHREADS = 64

# ---------------------------------------------------------------------------
# Centered
# ---------------------------------------------------------------------------
@kernel function centered_kernel!(Tend, PressureMid, PressureInterface,
                                  GeomZInterface, TidalPotential,
                                  SelfAttractionLoading, SpecVol,
                                  cellsOnEdge, dcEdge,
                                  minLayerEdgeBot, maxLayerEdgeTop,
                                  ::Val{N}) where {N}
    k, iEdge = @index(Global, NTuple)
    @inbounds if k >= minLayerEdgeBot[iEdge] && k <= maxLayerEdgeTop[iEdge]
        c0 = cellsOnEdge[1, iEdge]
        c1 = cellsOnEdge[2, iEdge]
        InvDcEdge = 1.0 / dcEdge[iEdge]
        GradGeoPot = (TidalPotential[c1] - TidalPotential[c0]) * InvDcEdge +
                     (SelfAttractionLoading[c1] - SelfAttractionLoading[c0]) * InvDcEdge
        M0k = PressureInterface[k, c0] * SpecVol[k, c0] + Gravity * GeomZInterface[k, c0]
        M1k = PressureInterface[k, c1] * SpecVol[k, c1] + Gravity * GeomZInterface[k, c1]
        GradMk = (M1k - M0k) * InvDcEdge
        M0kp1 = PressureInterface[k+1, c0] * SpecVol[k, c0] +
                Gravity * GeomZInterface[k+1, c0]
        M1kp1 = PressureInterface[k+1, c1] * SpecVol[k, c1] +
                Gravity * GeomZInterface[k+1, c1]
        GradMkp1 = (M1kp1 - M0kp1) * InvDcEdge
        GradM = 0.5 * (GradMk + GradMkp1)
        PGradAlpha = 0.5 * (PressureMid[k, c1] + PressureMid[k, c0]) *
                     (SpecVol[k, c1] - SpecVol[k, c0]) * InvDcEdge
        Tend[k, iEdge] += -GradM + PGradAlpha - GradGeoPot
    end
end

"""
    pgrad_centered!(Tend, PressureMid, PressureInterface, GeomZInterface, SpecVol,
                    TidalPotential, SelfAttractionLoading, cellsOnEdge, dcEdge,
                    minLayerEdgeBot, maxLayerEdgeTop)

Add Omega's centered pressure-gradient tendency to `Tend`.
"""
function pgrad_centered!(Tend, PressureMid, PressureInterface, GeomZInterface, SpecVol,
                         TidalPotential, SelfAttractionLoading, cellsOnEdge, dcEdge,
                         minLayerEdgeBot, maxLayerEdgeTop; nthreads=NTHREADS)
    backend = KA.get_backend(Tend)
    N, nEdges = size(Tend)
    centered_kernel!(backend, column_wg(N))(Tend, PressureMid, PressureInterface, GeomZInterface,
                                            TidalPotential, SelfAttractionLoading, SpecVol,
                                            cellsOnEdge, dcEdge, minLayerEdgeBot, maxLayerEdgeTop,
                                            Val(N); ndrange=(N, nEdges))
    return Tend
end

# ---------------------------------------------------------------------------
# FiniteVolume helpers (PGradRecon.h, PGradFiniteVolume.h)
# ---------------------------------------------------------------------------

"Gauss-Legendre nodes and weights on [-1,1] (PGradFiniteVolume.h `gaussLegendreRule`)."
@inline gauss_legendre(::Val{1}) = ((0.0,), (2.0,))
@inline gauss_legendre(::Val{2}) = ((-0.57735026918962576451, 0.57735026918962576451), (1.0, 1.0))
@inline gauss_legendre(::Val{3}) = ((-0.77459666924148337704, 0.0, 0.77459666924148337704),
                                    (0.55555555555555555556, 0.88888888888888888889,
                                     0.55555555555555555556))
@inline gauss_legendre(::Val{4}) = ((-0.86113631159405257522, -0.33998104358485626480,
                                     0.33998104358485626480, 0.86113631159405257522),
                                    (0.34785484513745385737, 0.65214515486254614263,
                                     0.65214515486254614263, 0.34785484513745385737))

"""
    linear_recon_slope(vlo, vhi, plo, phi, same=false)

`linearReconSlope`: `(vhi - vlo) / (phi - plo)`, zero when the two mid pressures
coincide. `same` (`klo == khi`, a single-layer column) adds 1 to the
denominator, which is then exactly 1 (`plo == phi`) over a numerator of exactly
0: the same value 0, but the reverse pass never sees `0/0` (a select of
`dp != 0` alone is folded by LLVM back into a division by the zero `dp`, and
`0 * (1/0)` made the single-layer adjoint NaN). Elsewhere it adds `+0.0`, so the
values are unchanged.
"""
@inline function linear_recon_slope(vlo, vhi, plo, phi, same::Bool=false)
    dp = (phi - plo) + Float64(same)
    return dp != 0.0 ? (vhi - vlo) / dp : zero(dp)
end

"""
    find_layer_for_press(PressInterface, iCell, kmin, kmax, press, Val(N))

Layer of column `iCell` whose interfaces bracket `press`, clamped to
`[kmin, kmax]`: `kmin + #{j in kmin+1:kmax : PressInterface[j] <= press}`,
evaluated by a binary search with a static iteration count.
"""
@inline function find_layer_for_press(PI, iCell, kmin, kmax, press, ::Val{N}) where {N}
    # invariant: answer in [lo, hi]; answer = largest K with K == kmin or PI[K] <= press
    lo, _ = static_reduce(layer_below_step, (kmin, kmax), Val(64 - leading_zeros(N)), PI,
                          iCell, press)
    return lo
end

# One step of the binary searches (unrolled by static_reduce: no loop left for
# Enzyme's reverse kernels to cache).
@inline function layer_below_step(_, st, PI, iCell, press)
    lo, hi = st
    mid = (lo + hi + 1) >> 1
    go = (lo < hi) && (@inbounds PI[mid, iCell] <= press)
    stay = (lo < hi) && !go
    return (go ? mid : lo, stay ? mid - 1 : hi)
end

# smallest K in [kmin, kmax] with K == kmax or PI[K+1] >= press
@inline function layer_above_step(_, st, PI, iCell, press)
    lo, hi = st
    mid = (lo + hi) >> 1
    down = (lo < hi) && (@inbounds PI[mid+1, iCell] >= press)
    up = (lo < hi) && !down
    return (up ? mid + 1 : lo, down ? mid : hi)
end

"""
    find_layer_hinted(PressInterface, iCell, kmin, kmax, press, khint, Val(N))

Omega's `findLayerForPress` exactly (PGradRecon.h): start at `khint` clamped to
`[kmin, kmax]`, step up while `press < PI[k]`, then down while `press > PI[k+1]`.
Differs from `find_layer_for_press` only when `press` sits exactly on an
interface, which happens for the sea-floor anchor (e17561c, bbdf6170cc).
Evaluated without loops (see the comment in the body).
"""
@inline function find_layer_hinted(PI, iCell, kmin, kmax, press, khint, ::Val{N}) where {N}
    # PI is non-decreasing in K, so the downward walk from k0 stops at
    # min(k0, B), B = the largest K with K == kmin or PI[K] <= press, and the
    # upward walk from there at max(., A), A = the smallest K with K == kmax or
    # PI[K+1] >= press: two binary searches with a static iteration count give
    # the walks' index (no loop left for Enzyme's reverse kernels to cache).
    k0 = min(max(khint, kmin), kmax)
    nb = Val(64 - leading_zeros(N))
    B, _ = static_reduce(layer_below_step, (kmin, kmax), nb, PI, iCell, press)
    A, _ = static_reduce(layer_above_step, (kmin, kmax), nb, PI, iCell, press)
    return max(min(k0, B), A)
end

@kernel function recon_slopes_kernel!(SlopeCt, SlopeSa, Ct, Sa,
                                      PressureMid, minLayerCell,
                                      maxLayerCell, ::Val{N}) where {N}
    k, iCell = @index(Global, NTuple)
    @inbounds begin
        kmin = minLayerCell[iCell]
        kmax = maxLayerCell[iCell]
        if k >= kmin && k <= kmax
            klo = k > kmin ? k - 1 : k
            khi = k < kmax ? k + 1 : k
            same = klo == khi
            SlopeCt[k, iCell] = linear_recon_slope(Ct[klo, iCell], Ct[khi, iCell],
                                                   PressureMid[klo, iCell], PressureMid[khi, iCell],
                                                   same)
            SlopeSa[k, iCell] = linear_recon_slope(Sa[klo, iCell], Sa[khi, iCell],
                                                   PressureMid[klo, iCell], PressureMid[khi, iCell],
                                                   same)
        end
    end
end

"PressureGrad::computeReconSlopes: d(Ct)/dp, d(Sa)/dp per cell and layer."
function recon_slopes!(SlopeCt, SlopeSa, Ct, Sa, PressureMid, minLayerCell, maxLayerCell;
                       nthreads=NTHREADS)
    backend = KA.get_backend(SlopeCt)
    N, nCells = size(SlopeCt)
    recon_slopes_kernel!(backend, column_wg(N))(SlopeCt, SlopeSa, Ct, Sa, PressureMid,
                                                minLayerCell, maxLayerCell, Val(N);
                                                ndrange=(N, nCells))
    return nothing
end

"buildEdgeEos: edge-shared expansion (alpha0, aCt, aSa, aP, Ct0, Sa0, p0)."
@inline function edge_eos(SV, SVdT, SVdS, SVdP, Ct, Sa, PM, c0, c1, k)
    @inbounds return (0.5 * (SV[k, c0] + SV[k, c1]),
                      0.5 * (SVdT[k, c0] + SVdT[k, c1]),
                      0.5 * (SVdS[k, c0] + SVdS[k, c1]),
                      0.5 * (SVdP[k, c0] + SVdP[k, c1]),
                      0.5 * (Ct[k, c0] + Ct[k, c1]),
                      0.5 * (Sa[k, c0] + Sa[k, c1]),
                      0.5 * (PM[k, c0] + PM[k, c1]))
end

"buildEdgeEos (two-layer form): layer `k0` of `c0` paired with layer `k1` of `c1`."
@inline function edge_eos(SV, SVdT, SVdS, SVdP, Ct, Sa, PM, c0, k0, c1, k1)
    @inbounds return (0.5 * (SV[k0, c0] + SV[k1, c1]),
                      0.5 * (SVdT[k0, c0] + SVdT[k1, c1]),
                      0.5 * (SVdS[k0, c0] + SVdS[k1, c1]),
                      0.5 * (SVdP[k0, c0] + SVdP[k1, c1]),
                      0.5 * (Ct[k0, c0] + Ct[k1, c1]),
                      0.5 * (Sa[k0, c0] + Sa[k1, c1]),
                      0.5 * (PM[k0, c0] + PM[k1, c1]))
end

@inline function recon_at_hinted(Ct, Sa, SlopeCt, SlopeSa, PM, PI, c, kminc, kmaxc, p, khint, n)
    kf = find_layer_hinted(PI, c, kminc, kmaxc, p, khint, n)
    @inbounds begin
        t = Ct[kf, c] + SlopeCt[kf, c] * (p - PM[kf, c])
        s = Sa[kf, c] + SlopeSa[kf, c] * (p - PM[kf, c])
    end
    return t, s
end

"edgeSpecVol: one column's expanded specific volume at pressure `p`."
@inline edge_specvol(E, ct, sa, p) = E[1] + E[2] * (ct - E[5]) + E[3] * (sa - E[6]) +
                                     E[4] * (p - E[7])

# `find_layer_for_press` with a first guess: the edge layer's own index `khint`
# is accepted when it already is the answer (the largest K with K == kmin or
# PI[K] <= press, PI non-decreasing in K), else the binary search runs. Same
# result as the binary search alone; two loads instead of log2(N) dependent ones
# in the common case.
@inline function find_layer_guess(PI, c, kmin, kmax, press, khint, n)
    kh = min(max(khint, kmin), kmax)
    @inbounds ok = (kh == kmin || PI[kh, c] <= press) && (kh == kmax || PI[kh+1, c] > press)
    return ok ? kh : find_layer_for_press(PI, c, kmin, kmax, press, n)
end

@inline function recon_at(Ct, Sa, SlopeCt, SlopeSa, PM, PI, c, kminc, kmaxc, p, khint, n)
    kf = find_layer_guess(PI, c, kminc, kmaxc, p, khint, n)
    @inbounds begin
        t = Ct[kf, c] + SlopeCt[kf, c] * (p - PM[kf, c])
        s = Sa[kf, c] + SlopeSa[kf, c] * (p - PM[kf, c])
    end
    return t, s
end

# The column scan in two kernels (GPU performance, no loop left for Enzyme's
# reverse kernels to cache): pass one (matched-pressure integrals) is
# independent per edge layer and runs one thread per (layer, edge); pass two
# (sea-floor anchor, then the upward accumulation of pass one's increments) one
# thread per edge. The quadrature and level loops are unrolled at compile time;
# the arithmetic of every output is that of the former single kernel.
@kernel function fv_incr_kernel!(DeltaZIncr, DeltaZMoment,
                                 PressureMid, PressureInterface, Ct, Sa,
                                 SlopeCt, SlopeSa,
                                 SpecVol, SpecVolDCt, SpecVolDSa,
                                 SpecVolDP, cellsOnEdge,
                                 minLayerCell, maxLayerCell,
                                 minLayerEdgeBot, maxLayerEdgeTop,
                                 n::Val{N}, nq::Val{NQ}) where {N, NQ}
    k, iEdge = @index(Global, NTuple)
    @inbounds if k >= minLayerEdgeBot[iEdge] && k <= maxLayerEdgeTop[iEdge]
        c0 = cellsOnEdge[1, iEdge]
        c1 = cellsOnEdge[2, iEdge]
        kmin0 = minLayerCell[c0]; kmax0 = maxLayerCell[c0]
        kmin1 = minLayerCell[c1]; kmax1 = maxLayerCell[c1]
        invg = 1.0 / Gravity
        E = edge_eos(SpecVol, SpecVolDCt, SpecVolDSa, SpecVolDP, Ct, Sa,
                     PressureMid, c0, c1, k)
        EdgeTop = 0.5 * (PressureInterface[k, c0] + PressureInterface[k, c1])
        EdgeBot = 0.5 * (PressureInterface[k+1, c0] + PressureInterface[k+1, c1])
        EdgeMid = 0.5 * (EdgeTop + EdgeBot)
        EdgeHalf = 0.5 * (EdgeBot - EdgeTop)
        incr, moment = maybe_static_reduce(fv_incr_term, (0.0, 0.0), nq, unroll_on(cellsOnEdge),
                                           nq, EdgeMid, EdgeHalf,
                                           EdgeTop, E, Ct, Sa, SlopeCt, SlopeSa, PressureMid,
                                           PressureInterface, c0, kmin0, kmax0, c1, kmin1, kmax1, k,
                                           n)
        DeltaZIncr[k, iEdge] = invg * incr
        DeltaZMoment[k, iEdge] = invg * moment
    end
end

@inline function fv_incr_term(iq, acc, nq, EdgeMid, EdgeHalf, EdgeTop, E, Ct, Sa, SlopeCt,
                              SlopeSa, PM, PI, c0, kmin0, kmax0, c1, kmin1, kmax1, k, n)
    incr, moment = acc
    nodes, weights = gauss_legendre(nq)
    p = EdgeMid + EdgeHalf * nodes[iq]
    w = EdgeHalf * weights[iq]
    t0, s0 = recon_at(Ct, Sa, SlopeCt, SlopeSa, PM, PI, c0, kmin0, kmax0, p, k, n)
    t1, s1 = recon_at(Ct, Sa, SlopeCt, SlopeSa, PM, PI, c1, kmin1, kmax1, p, k, n)
    dsv = E[2] * (t1 - t0) + E[3] * (s1 - s0)   # matchedPressSpecVolDiff
    incr += w * dsv
    moment += w * (p - EdgeTop) * dsv
    return (incr, moment)
end

@kernel function fv_anchor_kernel!(DeltaZFixedP, DeltaZIncr,
                                   PressureMid, PressureInterface,
                                   GeomZInterface, Ct, Sa,
                                   SlopeCt, SlopeSa,
                                   SpecVol, SpecVolDCt, SpecVolDSa,
                                   SpecVolDP, cellsOnEdge,
                                   minLayerCell, maxLayerCell,
                                   minLayerEdgeBot, maxLayerEdgeTop,
                                   n::Val{N}, nq::Val{NQ}) where {N, NQ}
    iEdge = @index(Global, Linear)
    @inbounds begin
        KTop = minLayerEdgeBot[iEdge]
        KBot = maxLayerEdgeTop[iEdge]
        if KBot >= KTop
            c0 = cellsOnEdge[1, iEdge]
            c1 = cellsOnEdge[2, iEdge]
            kmin0 = minLayerCell[c0]; kmax0 = maxLayerCell[c0]
            kmin1 = minLayerCell[c1]; kmax1 = maxLayerCell[c1]
            invg = 1.0 / Gravity

            # pass two: anchor near the sea floor, then accumulate up
            # (Omega e17561c, commit bbdf6170cc). The shallower column's floor is
            # the deepest shared interface; the deeper column is represented by
            # its own interface at or just below that floor's pressure, so no
            # shift to a common pressure spans more than one layer. On flat
            # floors KDeep == KBot and this reduces to the original anchor.
            FloorPress0 = PressureInterface[KBot+1, c0]
            FloorPress1 = PressureInterface[KBot+1, c1]
            Shallow0 = FloorPress0 <= FloorPress1
            IDeep = Shallow0 ? c1 : c0
            KDeep = find_layer_hinted(PressureInterface, IDeep, minLayerCell[IDeep],
                                      maxLayerCell[IDeep],
                                      Shallow0 ? FloorPress0 : FloorPress1, KBot, n)
            KAnchor0 = Shallow0 ? KBot : KDeep
            KAnchor1 = Shallow0 ? KDeep : KBot
            AnchorPress = 0.5 * (PressureInterface[KAnchor0+1, c0] +
                                 PressureInterface[KAnchor1+1, c1])
            EA = edge_eos(SpecVol, SpecVolDCt, SpecVolDSa, SpecVolDP, Ct, Sa, PressureMid,
                          c0, KAnchor0, c1, KAnchor1)
            anchor = GeomZInterface[KAnchor1+1, c1] - GeomZInterface[KAnchor0+1, c0]
            anchor = maybe_static_reduce(fv_anchor_side, anchor, Val(2), unroll_on(cellsOnEdge),
                                         c0, kmin0, kmax0, KAnchor0,
                                         c1, kmin1, kmax1, KAnchor1, AnchorPress, EA, invg, Ct, Sa,
                                         SlopeCt, SlopeSa, PressureMid, PressureInterface, n, nq)
            # anchor above the edge's deepest interface: carry it down to the
            # floor with the matched-pressure integrand
            if KDeep != KBot
                EF = edge_eos(SpecVol, SpecVolDCt, SpecVolDSa, SpecVolDP, Ct, Sa,
                              PressureMid, c0, c1, KBot)
                FloorPress = 0.5 * (FloorPress0 + FloorPress1)
                Mid  = 0.5 * (AnchorPress + FloorPress)
                Half = 0.5 * (FloorPress - AnchorPress)
                integral = maybe_static_reduce(fv_floor_term, 0.0, nq, unroll_on(cellsOnEdge), nq,
                                               Mid, Half, EF, Ct, Sa,
                                               SlopeCt, SlopeSa, PressureMid, PressureInterface, c0,
                                               kmin0, kmax0, c1, kmin1, kmax1, KBot, n)
                anchor -= invg * integral
            end
            DeltaZFixedP[KBot+1, iEdge] = anchor
            maybe_static_reduce(fv_accum_step, 0.0, n, unroll_on(cellsOnEdge), iEdge, KTop, KBot,
                                anchor, DeltaZFixedP,
                                DeltaZIncr, n)
        end
    end
end

@inline function fv_anchor_side(side, anchor, c0, kmin0, kmax0, KAnchor0, c1, kmin1, kmax1,
                                KAnchor1, AnchorPress, EA, invg, Ct, Sa, SlopeCt, SlopeSa, PM,
                                PI, n, nq)
    c     = side == 1 ? c0 : c1
    kminc = side == 1 ? kmin0 : kmin1
    kmaxc = side == 1 ? kmax0 : kmax1
    KAnc  = side == 1 ? KAnchor0 : KAnchor1
    sgn   = side == 1 ? -1.0 : 1.0
    @inbounds ColPress = PI[KAnc+1, c]
    Mid  = 0.5 * (AnchorPress + ColPress)
    Half = 0.5 * (ColPress - AnchorPress)
    integral = maybe_static_reduce(fv_side_term, 0.0, nq, unroll_on(PI), nq, Mid, Half, EA, Ct, Sa,
                                   SlopeCt, SlopeSa,
                                   PM, PI, c, kminc, kmaxc, KAnc, n)
    anchor += sgn * invg * integral
    return anchor
end

@inline function fv_side_term(iq, integral, nq, Mid, Half, EA, Ct, Sa, SlopeCt, SlopeSa, PM, PI,
                              c, kminc, kmaxc, KAnc, n)
    nodes, weights = gauss_legendre(nq)
    p = Mid + Half * nodes[iq]
    w = Half * weights[iq]
    t, s = recon_at_hinted(Ct, Sa, SlopeCt, SlopeSa, PM, PI, c, kminc, kmaxc, p, KAnc, n)
    integral += w * edge_specvol(EA, t, s, p)
    return integral
end

@inline function fv_floor_term(iq, integral, nq, Mid, Half, EF, Ct, Sa, SlopeCt, SlopeSa, PM, PI,
                               c0, kmin0, kmax0, c1, kmin1, kmax1, KBot, n)
    nodes, weights = gauss_legendre(nq)
    p = Mid + Half * nodes[iq]
    w = Half * weights[iq]
    t0, s0 = recon_at_hinted(Ct, Sa, SlopeCt, SlopeSa, PM, PI, c0, kmin0, kmax0, p, KBot, n)
    t1, s1 = recon_at_hinted(Ct, Sa, SlopeCt, SlopeSa, PM, PI, c1, kmin1, kmax1, p, KBot, n)
    integral += w * (EF[2] * (t1 - t0) + EF[3] * (s1 - s0))
    return integral
end

@inline function fv_accum_step(kk, accum, iEdge, KTop, KBot, anchor, DeltaZFixedP, DeltaZIncr,
                               ::Val{N}) where {N}
    k = N + 1 - kk
    @inbounds if k >= KTop && k <= KBot
        accum += DeltaZIncr[k, iEdge]
        DeltaZFixedP[k, iEdge] = anchor + accum
    end
    return accum
end

@kernel function fv_tendency_kernel!(Tend, PressureInterface, DeltaZFixedP,
                                     DeltaZMoment, TidalPotential,
                                     SelfAttractionLoading, cellsOnEdge,
                                     dcEdge, minLayerEdgeBot,
                                     maxLayerEdgeTop, ::Val{N}) where {N}
    k, iEdge = @index(Global, NTuple)
    @inbounds if k >= minLayerEdgeBot[iEdge] && k <= maxLayerEdgeTop[iEdge]
        c0 = cellsOnEdge[1, iEdge]
        c1 = cellsOnEdge[2, iEdge]
        InvDcEdge = 1.0 / dcEdge[iEdge]
        GradGeoPot = (TidalPotential[c1] - TidalPotential[c0]) * InvDcEdge +
                     (SelfAttractionLoading[c1] - SelfAttractionLoading[c0]) * InvDcEdge
        DeltaPress = 0.5 * ((PressureInterface[k+1, c0] - PressureInterface[k, c0]) +
                            (PressureInterface[k+1, c1] - PressureInterface[k, c1]))
        LayerMean = DeltaZFixedP[k+1, iEdge]
        if DeltaPress > 0.0
            LayerMean += DeltaZMoment[k, iEdge] / DeltaPress
        end
        Tend[k, iEdge] += -Gravity * InvDcEdge * LayerMean - GradGeoPot
    end
end

"""
    PGradFVWorkspace(backend, N, nCells, nEdges)

Work arrays of the FiniteVolume scheme (Omega allocates the same five only
when FiniteVolume is selected): `SlopeCt, SlopeSa (N,nCells)`,
`DeltaZIncr, DeltaZMoment (N,nEdges)`, `DeltaZFixedP (N+1,nEdges)`.
"""
function PGradFVWorkspace(backend, N, nCells, nEdges; T=Float64)
    z(d...) = KA.zeros(backend, T, d...)
    return (SlopeCt=z(N, nCells), SlopeSa=z(N, nCells), DeltaZIncr=z(N, nEdges),
            DeltaZMoment=z(N, nEdges), DeltaZFixedP=z(N + 1, nEdges))
end

"""
    fv_column_scan!(work, PressureMid, PressureInterface, GeomZInterface, Ct, Sa,
                    SpecVol, SpecVolDCt, SpecVolDSa, SpecVolDP, cellsOnEdge,
                    minLayerCell, maxLayerCell, minLayerEdgeBot, maxLayerEdgeTop;
                    quadrature_points=2)

PressureGrad::computeColumnScan (requires `recon_slopes!` first). Fills
`work.DeltaZIncr`, `work.DeltaZMoment`, `work.DeltaZFixedP`.
"""
function fv_column_scan!(work, PressureMid, PressureInterface, GeomZInterface, Ct, Sa,
                         SpecVol, SpecVolDCt, SpecVolDSa, SpecVolDP, cellsOnEdge,
                         minLayerCell, maxLayerCell, minLayerEdgeBot, maxLayerEdgeTop;
                         quadrature_points::Int=2, nthreads=NTHREADS)
    1 <= quadrature_points <= 4 || error("QuadraturePoints must be in 1:4")
    backend = KA.get_backend(work.DeltaZIncr)
    N, nEdges = size(work.DeltaZIncr)
    fv_incr_kernel!(backend, column_wg(N))(work.DeltaZIncr, work.DeltaZMoment, PressureMid,
                                           PressureInterface, Ct, Sa, work.SlopeCt,
                                           work.SlopeSa, SpecVol, SpecVolDCt, SpecVolDSa,
                                           SpecVolDP, cellsOnEdge, minLayerCell, maxLayerCell,
                                           minLayerEdgeBot, maxLayerEdgeTop, Val(N),
                                           Val(quadrature_points); ndrange=(N, nEdges))
    fv_anchor_kernel!(backend, nthreads)(work.DeltaZFixedP, work.DeltaZIncr, PressureMid,
                                         PressureInterface, GeomZInterface, Ct, Sa,
                                         work.SlopeCt, work.SlopeSa, SpecVol, SpecVolDCt,
                                         SpecVolDSa, SpecVolDP, cellsOnEdge, minLayerCell,
                                         maxLayerCell, minLayerEdgeBot, maxLayerEdgeTop,
                                         Val(N), Val(quadrature_points); ndrange=nEdges)
    return nothing
end

"""
    pgrad_finite_volume!(Tend, work, PressureMid, PressureInterface, GeomZInterface,
                         Ct, Sa, SpecVol, SpecVolDCt, SpecVolDSa, SpecVolDP,
                         TidalPotential, SelfAttractionLoading, cellsOnEdge, dcEdge,
                         minLayerCell, maxLayerCell, minLayerEdgeBot, maxLayerEdgeTop;
                         quadrature_points=2)

Add Omega's FiniteVolume pressure-gradient tendency to `Tend`. `SpecVol*` are
the EOS value and derivatives at layer midpoints
(`OmegaEos.compute_specvol_and_derivs!`). Only HorzOrder 2 and linear vertical
reconstruction exist in Omega, and only those are ported.
"""
function pgrad_finite_volume!(Tend, work, PressureMid, PressureInterface, GeomZInterface,
                              Ct, Sa, SpecVol, SpecVolDCt, SpecVolDSa, SpecVolDP,
                              TidalPotential, SelfAttractionLoading, cellsOnEdge, dcEdge,
                              minLayerCell, maxLayerCell, minLayerEdgeBot, maxLayerEdgeTop;
                              quadrature_points::Int=2, nthreads=NTHREADS)
    backend = KA.get_backend(Tend)
    N, nEdges = size(Tend)
    recon_slopes!(work.SlopeCt, work.SlopeSa, Ct, Sa, PressureMid, minLayerCell, maxLayerCell;
                  nthreads)
    fv_column_scan!(work, PressureMid, PressureInterface, GeomZInterface, Ct, Sa, SpecVol,
                    SpecVolDCt, SpecVolDSa, SpecVolDP, cellsOnEdge, minLayerCell, maxLayerCell,
                    minLayerEdgeBot, maxLayerEdgeTop; quadrature_points, nthreads)
    fv_tendency_kernel!(backend, column_wg(N))(Tend, PressureInterface, work.DeltaZFixedP,
                                               work.DeltaZMoment, TidalPotential,
                                               SelfAttractionLoading, cellsOnEdge, dcEdge,
                                               minLayerEdgeBot, maxLayerEdgeTop, Val(N);
                                               ndrange=(N, nEdges))
    return Tend
end

# ---------------------------------------------------------------------------
# Barotropic (split-explicit)
# ---------------------------------------------------------------------------
@kernel function barotropic_kernel!(Tend, BtrPressAnomaly, DepthMeanSpecVol,
                                    cellsOnEdge, dcEdge,
                                    minLayerEdgeBot, maxLayerEdgeTop,
                                    ::Val{N}) where {N}
    k, iEdge = @index(Global, NTuple)
    @inbounds if k >= minLayerEdgeBot[iEdge] && k <= maxLayerEdgeTop[iEdge]
        c0 = cellsOnEdge[1, iEdge]
        c1 = cellsOnEdge[2, iEdge]
        MeanSpecVol = 0.5 * (DepthMeanSpecVol[c0] + DepthMeanSpecVol[c1])
        t = MeanSpecVol * (BtrPressAnomaly[c1] - BtrPressAnomaly[c0]) * (1.0 / dcEdge[iEdge])
        Tend[k, iEdge] += t
    end
end

"BarotropicPressureGradOnEdge: add `alpha_bar_e * grad(p'_btr)` to every active layer."
function pgrad_barotropic!(Tend, BtrPressAnomaly, DepthMeanSpecVol, cellsOnEdge, dcEdge,
                           minLayerEdgeBot, maxLayerEdgeTop; nthreads=NTHREADS)
    backend = KA.get_backend(Tend)
    N, nEdges = size(Tend)
    barotropic_kernel!(backend, column_wg(N))(Tend, BtrPressAnomaly, DepthMeanSpecVol,
                                              cellsOnEdge, dcEdge, minLayerEdgeBot,
                                              maxLayerEdgeTop, Val(N); ndrange=(N, nEdges))
    return Tend
end

end # module OmegaPGrad
