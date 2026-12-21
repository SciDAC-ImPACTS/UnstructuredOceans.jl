"""
    OmegaVertCoord

Diagnostic vertical-coordinate computations ported from Omega
`components/omega/src/ocn/VertCoord.{h,cpp}`:

- `compute_pressure!`        (VertCoord::computePressure)
- `compute_geom_z!`          (VertCoord::computeGeomZHeight, also SshCell)
- `compute_total_pseudo_thickness!` (VertCoord::computeTotalPseudoThickness)
- `compute_geopotential!`    (VertCoord::computeGeopotential)
- `compute_target_thickness!` (VertCoord::computeTargetThickness, the ALE
  target pseudo-thickness)
- `edge_layer_ranges`        (VertCoord::minMaxLayerEdge, host helper)

Omega's prognostic layer variable is the *pseudo-thickness* `h~ = dp/(g RhoSw)`
(m). Pressure follows from a top-down sum of `g RhoSw h~` starting at the
(relative) surface pressure; geometric height from a bottom-up sum of
`RhoSw * SpecVol * h~` starting at `-BottomGeomDepth`.

Conventions (1-based): layer fields `(N, nCells)`, interface fields
`(N+1, nCells)` with interface `k` the top of layer `k`; `minLayerCell`,
`maxLayerCell` 1-based. Loops are static (`1:N`, `N` as `Val`) and masked.
"""
module OmegaVertCoord

using KernelAbstractions
const KA = KernelAbstractions
using ..OmegaConstants
import ..static_reduce, ..static_foreach, ..column_wg, ..maybe_static_reduce,
       ..maybe_static_foreach, ..unroll_on

export compute_pressure!, compute_geom_z!, compute_total_pseudo_thickness!,
       compute_geopotential!, compute_target_thickness!, edge_layer_ranges

const NTHREADS = 64

@kernel function pressure_kernel!(PressureInterface, PressureMid, PseudoThickness,
                                  SurfacePressure, minLayerCell,
                                  maxLayerCell, ::Val{N}) where {N}
    iCell = @index(Global, Linear)
    @inbounds begin
        kmin = minLayerCell[iCell]
        kmax = maxLayerCell[iCell]
        ps = SurfacePressure[iCell]
        PressureInterface[kmin, iCell] = ps
        # (level loop unrolled at compile time: no loop cache in reverse mode)
        maybe_static_reduce(pressure_step, zero(eltype(PressureMid)), Val(N),
                            unroll_on(PressureMid), iCell, kmin, kmax, ps,
                            PressureInterface, PressureMid, PseudoThickness)
    end
end

@inline function pressure_step(k, accum, iCell, kmin, kmax, ps, PressureInterface, PressureMid,
                               PseudoThickness)
    @inbounds if k >= kmin && k <= kmax
        inc = Gravity * RhoSw * PseudoThickness[k, iCell]
        accum += inc
        PressureInterface[k+1, iCell] = ps + accum
        PressureMid[k, iCell] = ps + accum - 0.5 * inc
    end
    return accum
end

"""
    compute_pressure!(PressureInterface, PressureMid, PseudoThickness, SurfacePressure,
                      minLayerCell, maxLayerCell)

Relative (gauge) pressure at interfaces `(N+1,nCells)` and layer midpoints
`(N,nCells)`: `p_top = SurfacePressure`, `p_{k+1} = p_k + g RhoSw h~_k`,
`pMid_k = p_{k+1} - g RhoSw h~_k / 2`.
"""
function compute_pressure!(PressureInterface, PressureMid, PseudoThickness, SurfacePressure,
                           minLayerCell, maxLayerCell; nthreads=NTHREADS)
    backend = KA.get_backend(PressureMid)
    N, nCells = size(PressureMid)
    pressure_kernel!(backend, nthreads)(PressureInterface, PressureMid, PseudoThickness,
                                        SurfacePressure, minLayerCell, maxLayerCell, Val(N);
                                        ndrange=nCells)
    return nothing
end

@kernel function geom_z_kernel!(GeomZInterface, GeomZMid, SshCell, PseudoThickness,
                                SpecVol, BottomGeomDepth,
                                minLayerCell, maxLayerCell,
                                ::Val{N}) where {N}
    iCell = @index(Global, Linear)
    @inbounds begin
        kmin = minLayerCell[iCell]
        kmax = maxLayerCell[iCell]
        zb = -BottomGeomDepth[iCell]
        GeomZInterface[kmax+1, iCell] = zb
        kmax + 1 != N + 1 && (GeomZInterface[N+1, iCell] = FillValueReal)
        maybe_static_reduce(geom_z_step, zero(eltype(GeomZMid)), Val(N), unroll_on(GeomZMid),
                            iCell, kmin, kmax, zb,
                            GeomZInterface, GeomZMid, SpecVol, PseudoThickness, Val(N))
        SshCell[iCell] = GeomZInterface[kmin, iCell]
    end
end

@inline function geom_z_step(kk, accum, iCell, kmin, kmax, zb, GeomZInterface, GeomZMid, SpecVol,
                             PseudoThickness, ::Val{N}) where {N}
    k = N + 1 - kk            # bottom-up
    @inbounds if k >= kmin && k <= kmax
        dz = RhoSw * SpecVol[k, iCell] * PseudoThickness[k, iCell]
        accum += dz
        GeomZInterface[k, iCell] = zb + accum
        GeomZMid[k, iCell] = zb + accum - 0.5 * dz
    else
        # inactive: Omega's fill value (see compute_geom_z!)
        GeomZMid[k, iCell] = FillValueReal
        k != kmax + 1 && (GeomZInterface[k, iCell] = FillValueReal)
    end
    return accum
end

"""
    compute_geom_z!(GeomZInterface, GeomZMid, SshCell, PseudoThickness, SpecVol,
                    BottomGeomDepth, minLayerCell, maxLayerCell)

Geometric height, integrated upward from `z = -BottomGeomDepth` with layer
thickness `dz_k = RhoSw * SpecVol_k * h~_k`; `SshCell = GeomZInterface[kmin]`.

Entries outside the active range (interfaces `k < kmin` or `k > kmax + 1`,
midpoints `k < kmin` or `k > kmax`) are set to Omega's `FillValueReal`
(9.969209968386869e36). In Omega these arrays are filled with it when they are
attached to their IO fields (`Field::attachData`) and `computeGeomZHeight` never
writes there, so they hold it at every step. KPP's per-edge surface-layer
average reads them: past a shallower neighbour's floor its loop test
`SshEdge - (z_c + z_nbr)/2 < SurfLayerDepth` stays true, the first such layer
gets a ~5e36 m thickness and the following ones 0 (`(z + Fill)/2` rounds to
`Fill/2`), so the edge average becomes the edge's bottom velocity and its
resolved shear ~0. Zeros instead (the earlier behaviour) added one spurious
O(10 m) layer (u-oi240 NormalVelocity after 1 day: 1.4e-6 from Omega with
zeros, bitwise with the fill value and Omega's libm/operation order elsewhere).
The values stay finite: forward quantities reach ~5e36 (SumThickE); the reverse
pass forms SumThickE^2 ~ 2.5e73 and 1/SumThickE^2 ~ 4e-74, far from
overflow/underflow, so no Inf or NaN arises in the forward or the adjoint.
"""
function compute_geom_z!(GeomZInterface, GeomZMid, SshCell, PseudoThickness, SpecVol,
                         BottomGeomDepth, minLayerCell, maxLayerCell; nthreads=NTHREADS)
    backend = KA.get_backend(GeomZMid)
    N, nCells = size(GeomZMid)
    geom_z_kernel!(backend, nthreads)(GeomZInterface, GeomZMid, SshCell, PseudoThickness,
                                      SpecVol, BottomGeomDepth, minLayerCell, maxLayerCell,
                                      Val(N); ndrange=nCells)
    return nothing
end

@kernel function total_thickness_kernel!(Total, PseudoThickness, minLayerCell,
                                         maxLayerCell, ::Val{N}) where {N}
    iCell = @index(Global, Linear)
    @inbounds begin
        kmin = minLayerCell[iCell]
        kmax = maxLayerCell[iCell]
        Total[iCell] = maybe_static_reduce(total_thickness_term, zero(eltype(Total)), Val(N),
                                           unroll_on(Total), iCell,
                                           kmin, kmax, PseudoThickness)
    end
end

"VertCoord::computeTotalPseudoThickness: column sum of active `h~`."
function compute_total_pseudo_thickness!(Total, PseudoThickness, minLayerCell, maxLayerCell;
                                         nthreads=NTHREADS)
    backend = KA.get_backend(Total)
    N, nCells = size(PseudoThickness)
    total_thickness_kernel!(backend, nthreads)(Total, PseudoThickness, minLayerCell,
                                               maxLayerCell, Val(N); ndrange=nCells)
    return Total
end

@kernel function geopotential_kernel!(GeopotMid, GeomZMid, TidalPotential,
                                      SelfAttractionLoading, minLayerCell,
                                      maxLayerCell, ::Val{N}) where {N}
    k, iCell = @index(Global, NTuple)
    @inbounds if k >= minLayerCell[iCell] && k <= maxLayerCell[iCell]
        GeopotMid[k, iCell] = Gravity * GeomZMid[k, iCell] + TidalPotential[iCell] +
                              SelfAttractionLoading[iCell]
    end
end

"VertCoord::computeGeopotential: `g z_mid + tidal + SAL` (the last two default to zero)."
function compute_geopotential!(GeopotMid, GeomZMid, TidalPotential, SelfAttractionLoading,
                               minLayerCell, maxLayerCell; nthreads=NTHREADS)
    backend = KA.get_backend(GeopotMid)
    N, nCells = size(GeomZMid)
    geopotential_kernel!(backend, column_wg(N))(GeopotMid, GeomZMid, TidalPotential,
                                                SelfAttractionLoading, minLayerCell,
                                                maxLayerCell, Val(N); ndrange=(N, nCells))
    return GeopotMid
end

@kernel function target_thickness_kernel!(Target, PressureInterface,
                                          RefPseudoThickness, MovementWeights,
                                          minLayerCell, maxLayerCell,
                                          ::Val{N}) where {N}
    iCell = @index(Global, Linear)
    @inbounds begin
        kmin = minLayerCell[iCell]
        kmax = maxLayerCell[iCell]
        coeff = (PressureInterface[kmax+1, iCell] - PressureInterface[kmin, iCell]) /
                (Gravity * RhoSw)
        sumWh, sumRefH = maybe_static_reduce(target_sums_term,
                                             (zero(eltype(Target)), zero(eltype(Target))),
                                             Val(N), unroll_on(Target), iCell, kmin, kmax,
                                             RefPseudoThickness, MovementWeights)
        coeff -= sumRefH
        maybe_static_foreach(target_apply!, Val(N), unroll_on(Target), iCell, kmin, kmax, coeff,
                             sumWh, Target,
                             RefPseudoThickness, MovementWeights)
    end
end

"""
    compute_target_thickness!(Target, PressureInterface, RefPseudoThickness,
                              VertCoordMovementWeights, minLayerCell, maxLayerCell)

VertCoord::computeTargetThickness: distribute the column's pseudo-thickness
anomaly `(p_bot - p_top)/(g RhoSw) - sum(h~_ref)` over layers in proportion to
`w_k h~_ref,k` (`VertCoordMovementWeights` is a length-`N` vector).
"""
function compute_target_thickness!(Target, PressureInterface, RefPseudoThickness,
                                   MovementWeights, minLayerCell, maxLayerCell;
                                   nthreads=NTHREADS)
    backend = KA.get_backend(Target)
    N, nCells = size(Target)
    target_thickness_kernel!(backend, nthreads)(Target, PressureInterface, RefPseudoThickness,
                                                MovementWeights, minLayerCell, maxLayerCell,
                                                Val(N); ndrange=nCells)
    return Target
end

"""
    edge_layer_ranges(cellsOnEdge, minLayerCell, maxLayerCell, N)
        -> (minLayerEdgeTop, minLayerEdgeBot, maxLayerEdgeTop, maxLayerEdgeBot)

Host version of VertCoord::minMaxLayerEdge, 1-based. For an edge with a missing
neighbour (`cellsOnEdge == 0`, Omega's invalid cell with `MaxLayerCell = -1`)
the "both sides" range `[minLayerEdgeBot, maxLayerEdgeTop]` is empty
(`N+1`, `0`). Pressure gradient and velocity mixing loop over
`minLayerEdgeBot:maxLayerEdgeTop` (Omega's `EdgeMask`).
"""
function edge_layer_ranges(cellsOnEdge, minLayerCell, maxLayerCell, N)
    coe = Array(cellsOnEdge); mnc = Array(minLayerCell); mxc = Array(maxLayerCell)
    nE = size(coe, 2)
    minTop = zeros(Int32, nE); minBot = zeros(Int32, nE)
    maxTop = zeros(Int32, nE); maxBot = zeros(Int32, nE)
    for e in 1:nE
        c1, c2 = coe[1, e], coe[2, e]
        mx1 = c1 == 0 ? 0 : mxc[c1]; mx2 = c2 == 0 ? 0 : mxc[c2]
        mn1t = mx1 == 0 ? N + 1 : mnc[c1]; mn2t = mx2 == 0 ? N + 1 : mnc[c2]
        mn1b = mx1 == 0 ? 0 : mnc[c1];     mn2b = mx2 == 0 ? 0 : mnc[c2]
        minTop[e] = min(mn1t, mn2t)
        minBot[e] = max(mn1b, mn2b)
        maxTop[e] = min(mx1, mx2)
        maxBot[e] = max(mx1, mx2)
        if c1 == 0 || c2 == 0
            minBot[e] = N + 1
            maxTop[e] = 0
        end
    end
    return minTop, minBot, maxTop, maxBot
end


@inline function total_thickness_term(k, s, iCell, kmin, kmax, PseudoThickness)
    @inbounds if k >= kmin && k <= kmax
        s += PseudoThickness[k, iCell]
    end
    return s
end

@inline function target_sums_term(k, acc, iCell, kmin, kmax, RefPseudoThickness, MovementWeights)
    sumWh, sumRefH = acc
    @inbounds begin            # select form (no branch-merged chain for Enzyme)
        on = k >= kmin && k <= kmax
        r = RefPseudoThickness[k, iCell]
        sumWh1 = sumWh + MovementWeights[k] * r
        sumRefH1 = sumRefH + r
    end
    return (ifelse(on, sumWh1, sumWh), ifelse(on, sumRefH1, sumRefH))
end

@inline function target_apply!(k, iCell, kmin, kmax, coeff, sumWh, Target, RefPseudoThickness,
                               MovementWeights)
    @inbounds if k >= kmin && k <= kmax
        Target[k, iCell] = RefPseudoThickness[k, iCell] *
                           (1.0 + coeff * MovementWeights[k] / sumWh)
    end
    return nothing
end

end # module OmegaVertCoord
