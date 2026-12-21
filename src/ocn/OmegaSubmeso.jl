"""
    OmegaSubmeso

Submesoscale eddy (mixed-layer eddy, Fox-Kemper et al. 2011) parameterization
and the density-threshold mixed-layer depth it needs, ported from Omega
e17561c `components/omega/src/ocn/{SubmesoEddies.{h,cpp},
auxiliaryVars/MixedLayerAuxVars.h}`:

- [`mixed_layer_depth!`](@ref) (`MixedLayerAuxVars::computeVarsOnCell`): the
  first layer below the 10 m reference depth whose displaced specific volume
  (at 1e5 Pa) differs from the 10 m value by the 0.03 threshold, with the depth
  interpolated between that layer and the one above.
- [`submeso_buoyancy_gradient!`](@ref) (`computeBuoyGrad`): the buoyancy
  gradient along the layers, interpolated to interfaces and corrected to the
  geopotential slope (`+ dz/dx RhoSw SpecVol N^2`).
- [`submeso_eddy_velocity!`](@ref) (`computeEddyVelocity`): mixed-layer
  averages of the buoyancy gradient and N, the frontal width
  `Lf = max(LfMin, |b_x| H / T^2, N H / T)`, the stream function
  `Ce Ds/Lf H^2 b_x / T mu(z)` and the eddy velocity `-dPsi/dz` on edges, added
  to the transport velocity.

Arithmetic follows the C++ operation by operation; Julia indices are Omega's
plus one (the mixed-layer index too).

AD: the mixed-layer index search and the `clamp` of the depth are piecewise
(index fixed), `max(Tiny, N^2)`, `max(LfMin, ...)`, `|b_x|` and the `max(0, .)`
of the shape function are differentiated on their active branch.
"""
module OmegaSubmeso

using KernelAbstractions
const KA = KernelAbstractions
using ..OmegaConstants
import ..static_reduce, ..static_foreach, ..column_wg, ..maybe_static_reduce,
       ..maybe_static_foreach, ..unroll_on

export mixed_layer_depth!, submeso_buoyancy_gradient!, submeso_eddy_velocity!,
       submeso_time_scale

const NTHREADS = 64
const ReferenceDepth = 10.0
const ReferencePressureVal = 1e5
const DenThreshold = 0.03
const SubTiny = 1e-12

@inline function linear_interp(x, y1, x1, y2, x2)
    if x1 == x2
        return y1
    end
    A = (y1 - y2) / (x1 - x2)
    B = y1 - A * x1
    return A * x + B
end

# Kokkos::clamp(v, lo, hi)
@inline _kclamp(v, lo, hi) = v < lo ? lo : (hi < v ? hi : v)

@inline function shape_function(Z, H)
    Tmp = (2 * Z) / H + 1
    TmpSq = Tmp * Tmp                               # Math::pow<2> (Omega #598)
    v = (1 - TmpSq) * (1 + 5 * TmpSq / 21)
    return 0.0 < v ? v : 0.0
end

"`TimeScale = sqrt(f_e^2 + 1/Tau^2)` on edges (host vector)."
submeso_time_scale(fEdge, Tau) = [sqrt(f * f + 1.0 / (Tau * Tau)) for f in Array(fEdge)]

# ---------------------------------------------------------------------------
# MixedLayerAuxVars::computeVarsOnCell
# ---------------------------------------------------------------------------
@kernel function mixed_layer_kernel!(mlIdx, mlDepth, svDisp, zInt, zMid,
                                     minLC, maxLC, ::Val{N}) where {N}
    c = @index(Global, Linear)
    @inbounds begin
        KMin = Int(minLC[c]); KMax = Int(maxLC[c])
        SSH = zInt[KMin, c]
        # (level searches unrolled at compile time: no loop in reverse mode)
        KRef = maybe_static_reduce(ml_ref_term, 0, Val(N), unroll_on(zInt), c, KMin, KMax, SSH,
                                   zInt)
        if KRef == 0
            mlIdx[c] = KMax
            mlDepth[c] = SSH - zMid[KMax, c]
        else
            KRefM1 = max(KRef - 1, KMin)
            DepthKRef = SSH - zMid[KRef, c]
            DepthKRefM1 = SSH - zMid[KRefM1, c]
            RefSV = linear_interp(ReferenceDepth, svDisp[KRef, c], DepthKRef, svDisp[KRefM1, c],
                                  DepthKRefM1)
            KDen = maybe_static_reduce(ml_den_term, 0, Val(N), unroll_on(svDisp), c, KRefM1, KMax,
                                       RefSV, svDisp)
            if KDen == 0
                mlIdx[c] = KMax
                mlDepth[c] = SSH - zMid[KMax, c]
            else
                KDenM1 = max(KDen - 1, KMin)
                DepthKDen = SSH - zMid[KDen, c]
                DepthKDenM1 = SSH - zMid[KDenM1, c]
                FactorKDen = RefSV / svDisp[KDen, c] - 1
                FactorKDenM1 = RefSV / svDisp[KDenM1, c] - 1
                MLD = linear_interp(DenThreshold * RefSV, DepthKDen, FactorKDen, DepthKDenM1,
                                    FactorKDenM1)
                MLD = _kclamp(MLD, DepthKDenM1, DepthKDen)
                mlIdx[c] = KDen
                mlDepth[c] = MLD
            end
        end
    end
end

@inline function ml_ref_term(K, KRef, c, KMin, KMax, SSH, zInt)
    @inbounds if K >= KMin + 1 && K <= KMax && KRef == 0
        if SSH - zInt[K, c] >= ReferenceDepth
            KRef = K
        end
    end
    return KRef
end

@inline function ml_den_term(K, KDen, c, KRefM1, KMax, RefSV, svDisp)
    @inbounds if K >= KRefM1 && K <= KMax && KDen == 0
        if (RefSV / svDisp[K, c] - 1) >= DenThreshold * RefSV
            KDen = K
        end
    end
    return KDen
end

"""
    mixed_layer_depth!(mlIdx, mlDepth, svDisp, zInt, zMid, minLC, maxLC)

MixedLayerAuxVars::computeVarsOnCell; `svDisp` is the specific volume at the
reference pressure `1e5` Pa (Eos::computeSpecVolDisp with ReferencePressure).
"""
function mixed_layer_depth!(mlIdx, mlDepth, svDisp, zInt, zMid, minLC, maxLC; nthreads=NTHREADS)
    N, nC = size(zMid)
    mixed_layer_kernel!(KA.get_backend(mlDepth), nthreads)(mlIdx, mlDepth, svDisp, zInt, zMid,
                                                          minLC, maxLC, Val(N), ndrange=nC)
    return nothing
end

# ---------------------------------------------------------------------------
# SubmesoEddies::computeBuoyGrad
# ---------------------------------------------------------------------------
@inline _bvf_edge(bvf, K, c0, c1) = 0.5 * (bvf[K, c1] + bvf[K, c0])
@inline _sv_edge(sv, K, c0, c1) = 0.5 * (sv[K, c1] + sv[K, c0])
@inline _gz_edge(zMid, K, c0, c1, inv) = inv * (zMid[K, c1] - zMid[K, c0])
@inline _gb_edge(sv, K, c0, c1, inv) = -Gravity * RhoSw * inv * (sv[K, c1] - sv[K, c0])

@kernel function buoy_grad_kernel!(gbI, sv, meanH, zMid, bvf,
                                   cellsOnEdge, dcEdge, minLEB,
                                   maxLET, ::Val{N}) where {N}
    K, e = @index(Global, NTuple)
    @inbounds begin
        kmin = Int(minLEB[e]); kmax = Int(maxLET[e])
        if kmax >= kmin && K >= kmin && K <= kmax + 1
            c0 = cellsOnEdge[1, e]; c1 = cellsOnEdge[2, e]
            inv = 1.0 / dcEdge[e]
            if K == kmin
                SVI = _sv_edge(sv, kmin, c0, c1)
                GZI = _gz_edge(zMid, kmin, c0, c1, inv)
                GBI = _gb_edge(sv, kmin, c0, c1, inv)
            elseif K == kmax + 1
                SVI = _sv_edge(sv, kmax, c0, c1)
                GZI = _gz_edge(zMid, kmax, c0, c1, inv)
                GBI = _gb_edge(sv, kmax, c0, c1, inv)
            else
                hm1 = meanH[K-1, e]; hk = meanH[K, e]
                CoeffKm1 = hm1 / (hm1 + hk)
                CoeffK = hk / (hm1 + hk)
                GZI = CoeffKm1 * _gz_edge(zMid, K - 1, c0, c1, inv) +
                      CoeffK * _gz_edge(zMid, K, c0, c1, inv)
                SVI = CoeffKm1 * _sv_edge(sv, K - 1, c0, c1) + CoeffK * _sv_edge(sv, K, c0, c1)
                GBI = CoeffKm1 * _gb_edge(sv, K - 1, c0, c1, inv) +
                      CoeffK * _gb_edge(sv, K, c0, c1, inv)
            end
            gbI[K, e] = GBI + GZI * RhoSw * SVI * _bvf_edge(bvf, K, c0, c1)
        end
    end
end

"""
    submeso_buoyancy_gradient!(gbI, sv, meanH, zMid, bvf, cellsOnEdge, dcEdge, minLEB, maxLET)

SubmesoEddies::computeBuoyGrad: `GradBuoyEdgeInterface (N+1, nEdges)`.
"""
function submeso_buoyancy_gradient!(gbI, sv, meanH, zMid, bvf, cellsOnEdge, dcEdge, minLEB,
                                    maxLET; nthreads=NTHREADS)
    N = size(sv, 1)
    buoy_grad_kernel!(KA.get_backend(gbI), column_wg(N + 1))(gbI, sv, meanH, zMid, bvf,
                                                             cellsOnEdge, dcEdge, minLEB, maxLET,
                                                             Val(N), ndrange=(N + 1, size(gbI, 2)))
    return gbI
end

# ---------------------------------------------------------------------------
# SubmesoEddies::computeEddyVelocity
# ---------------------------------------------------------------------------
@inline function _stream(zInt, K, c0, c1, mlc0, mlc1, Factor, MLD)
    ZEdge = 0.5 * (zInt[K, c0] - zInt[mlc0, c0] + zInt[K, c1] - zInt[mlc1, c1])
    return Factor * shape_function(ZEdge, MLD)
end

@kernel function eddy_velocity_kernel!(ev, mlDepth, mlIdx, bvf,
                                       meanH, gbI, ts, zInt,
                                       cellsOnEdge, dcEdge, minLC,
                                       minLEB, maxLET, P,
                                       ::Val{N}) where {N}
    e = @index(Global, Linear)
    @inbounds begin
        kmin = Int(minLEB[e]); kmax = Int(maxLET[e])
        if kmax >= kmin
            Ce = P[1]; LfMin = P[2]; DsMax = P[3]
            c0 = cellsOnEdge[1, e]; c1 = cellsOnEdge[2, e]
            mlc0 = Int(minLC[c0]); mlc1 = Int(minLC[c1])
            IndexMLEdge = min(Int(mlIdx[c0]), Int(mlIdx[c1]))
            # (level loops unrolled at compile time: no loop in reverse mode)
            thick, gb, bv = maybe_static_reduce(eddy_ml_term, (0.0, 0.0, 0.0), Val(N),
                                                unroll_on(meanH), e, kmin,
                                                IndexMLEdge, c0, c1, meanH, bvf, gbI)
            gb /= thick
            bv /= thick
            MLD = min(mlDepth[c0], mlDepth[c1])
            TScale = ts[e]
            Ds = min(dcEdge[e], DsMax)
            # Omega develop (#598): |gb| MLD Math::pow<-2>(TScale), Math::pow<2>(MLD)
            Lf1 = abs(gb) * MLD * (1.0 / (TScale * TScale))
            Lf2 = bv * MLD / TScale
            m12 = Lf1 < Lf2 ? Lf2 : Lf1
            Lf = LfMin < m12 ? m12 : LfMin
            Factor = Ce * Ds / Lf * (MLD * MLD) * gb / TScale
            maybe_static_foreach(eddy_vel_level!, Val(N), unroll_on(ev), e, kmin, kmax, c0, c1,
                                 mlc0, mlc1, Factor,
                                 MLD, zInt, ev)
        end
    end
end

@inline function eddy_ml_term(K, acc, e, kmin, IndexMLEdge, c0, c1, meanH, bvf, gbI)
    thick, gb, bv = acc
    # branch-free (select) form: same sums, no chain of branch-merged values for
    # Enzyme to recompute in the reverse pass
    @inbounds begin
        on = K >= kmin && K <= IndexMLEdge
        hkm1 = (K - 1) >= kmin ? meanH[K-1, e] : 0.0
        hk = meanH[K, e]
        havg = 0.5 * (hkm1 + hk)
        b0 = bvf[K, c0]; b1 = bvf[K, c1]
        BVFEdge = sqrt(0.5 * ((SubTiny < b0 ? b0 : SubTiny) + (SubTiny < b1 ? b1 : SubTiny)))
        thick1 = thick + havg
        gb1 = gb + havg * gbI[K, e]
        bv1 = bv + havg * BVFEdge
    end
    return (ifelse(on, thick1, thick), ifelse(on, gb1, gb), ifelse(on, bv1, bv))
end

@inline function eddy_vel_level!(K, e, kmin, kmax, c0, c1, mlc0, mlc1, Factor, MLD, zInt, ev)
    @inbounds if K >= kmin && K <= kmax
        DZ = 0.5 * (zInt[K, c0] - zInt[K+1, c0] + zInt[K, c1] - zInt[K+1, c1])
        sK = _stream(zInt, K, c0, c1, mlc0, mlc1, Factor, MLD)
        sK1 = _stream(zInt, K + 1, c0, c1, mlc0, mlc1, Factor, MLD)
        ev[K, e] = -(sK - sK1) / DZ
    end
    return nothing
end

"""
    submeso_eddy_velocity!(ev, mlDepth, mlIdx, bvf, meanH, gbI, timeScale, zInt, cellsOnEdge,
                           dcEdge, minLC, minLEB, maxLET, params)

SubmesoEddies::computeEddyVelocity, `params = [Ce, LfMin, DsMax]` (device).
"""
function submeso_eddy_velocity!(ev, mlDepth, mlIdx, bvf, meanH, gbI, ts, zInt, cellsOnEdge, dcEdge,
                                minLC, minLEB, maxLET, P; nthreads=NTHREADS)
    N = size(ev, 1)
    eddy_velocity_kernel!(KA.get_backend(ev), nthreads)(ev, mlDepth, mlIdx, bvf, meanH, gbI, ts,
                                                        zInt, cellsOnEdge, dcEdge, minLC, minLEB,
                                                        maxLET, P, Val(N), ndrange=size(ev, 2))
    return ev
end

end # module OmegaSubmeso
