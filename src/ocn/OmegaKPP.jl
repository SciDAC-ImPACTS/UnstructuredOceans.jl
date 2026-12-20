"""
    OmegaKPP

K-Profile Parameterization of the ocean surface boundary layer (OSBL), ported
from Omega e17561c `components/omega/src/ocn/{KPPMix.h, KPPMix.cpp,
KPPConstants.h}` and the KPP parts of `VertMix::computeVertMix` and
`Tendencies::computeTracerTendenciesOnly`.

Per time step (Omega `TimeStepper::updateKPPFields`, at the end of
`prepareNextStep`), [`kpp_update!`](@ref) computes

1. the potential density (`1/SpecVol` at the surface pressure),
2. the surface friction velocity `u*` and buoyancy flux `B0`
   (`KPPSurfaceForcingOnCell`), and the Langmuir factor,
3. the OSBL depth from the bulk Richardson number search
   (`KPPOSBLDepthSearch`, quadratic interpolation of the crossing), clamped,
   then area-weighted smoothing with the neighbours and re-clamped
   (`KPPOSBLSmooth`, `KPPOSBLCommit`),
4. the KPP diffusivity, viscosity and non-local flux profiles
   (`KPPCoeffsInit`, `KPPMixingCoeffs`, SimpleShapes or MatchBoth, with the
   enhanced diffusion at the OSBL base).

[`compute_vert_mix_kpp!`](@ref) is `VertMix::computeVertMix` with the KPP merge
(added to, or for MatchBoth replacing, the background + shear coefficients down
to the interface below the OSBL layer, convection only below it), and
[`kpp_nonlocal_tendency!`](@ref) the `KPPNonLocalTracerFluxOnCell` term.

Index convention: Julia indices are Omega's plus one for both layers and
interfaces (interface `k` is the top of layer `k`), so `OSBLDepthIndex` here
is Omega's plus one.

Arithmetic follows the C++ operation by operation. The per-edge running sums
of the Richardson search are carried in tuples (`ME` = max edges per cell, a
`Val`), so the kernels need no scratch memory.

AD: KPP is differentiated piecewise. The crossing layer, the OSBL index, the
regime branches of the Monin-Obukhov functions, the `ZDepth <= H` test, the
surface-layer averaging windows and all `min`/`max` clamps are treated as
locally constant (their derivatives are those of the active branch); the
derivative of the OSBL depth with respect to the state comes from the
interpolation of the bulk Richardson number between the two layers that
bracket the crossing. The derivative is therefore discontinuous where the
crossing moves to another layer.
"""
module OmegaKPP

using KernelAbstractions
const KA = KernelAbstractions
using ..OmegaConstants
import ..static_reduce, ..static_foreach, ..maybe_static_reduce, ..column_wg, ..unroll_on
using ..OmegaVertMix: shear_coeff, compute_grad_richardson!, smooth_121!
# Kokkos::pow is the C library pow in Omega's CPU build (CUDA's on GPUs)
using ..CLibm: libm_pow
import ..MeshArrays
using ..OmegaEos: eos_alpha, eos_beta, eos_code, eos_coeffs, compute_specvol!
using ..OmegaSfcForcing: sfc_heat_flux_without_mass_enthalpy,
                         sfc_shortwave_transmission_below_depth

export kpp_params, kpp_update!, compute_vert_mix_kpp!, kpp_nonlocal_tendency!

const NTHREADS = 64

# KPPConstants.h
const ZetaM = -0.2
const ZetaS = -1.0
const AMoM = 1.2573615702
const CMoM = 8.3824104679
const AMoS = -28.8617393793
const CMoS = 98.9545350148
const MinUStar = 1.0e-4
const NumericalTolerance = 1.0e-12
const Tiny = 1.0e-20
const MinUnresolvedShearSq = 1.0e-10
const MinStokesDrift = 1.0e-8
const VonKar = 0.4                       # GlobalConstants.h

"""
    kpp_params(; CriticalRi=0.25, SurfaceLayerExtent=0.1,
               IceFracThreshLangmuir=0.05, IceFracThreshMinOSBL=0.15,
               MinOSBLUnderSeaIce=5.0)

KPP parameters as a host vector (adapt to the device): `CriticalRi` is
clamped to `>= 1e-12` and `SurfaceLayerExtent` to `[0, 1]`, as `KPPMix::init`.
"""
kpp_params(; CriticalRi=0.25, SurfaceLayerExtent=0.1, IceFracThreshLangmuir=0.05,
           IceFracThreshMinOSBL=0.15, MinOSBLUnderSeaIce=5.0) =
    [max(NumericalTolerance, CriticalRi), max(0.0, min(1.0, SurfaceLayerExtent)),
     IceFracThreshLangmuir, IceFracThreshMinOSBL, MinOSBLUnderSeaIce]

# ---------------------------------------------------------------------------
# KPPConstants.h functions
# ---------------------------------------------------------------------------
@inline _fmax(a, b) = max(a, b)
@inline _fmin(a, b) = min(a, b)
# Kokkos::max(a, b) = (a < b) ? b : a
@inline _kmax(a, b) = a < b ? b : a

@inline function phi_inv_momentum(Zeta)
    if Zeta >= 0.0
        return 1.0 / (1.0 + 5.0 * Zeta)
    elseif Zeta >= ZetaM
        return libm_pow(1.0 - 16.0 * Zeta, 0.25)
    else
        return libm_pow(AMoM - CMoM * Zeta, 1.0 / 3.0)
    end
end

@inline function phi_inv_scalar(Zeta)
    if Zeta >= 0.0
        return 1.0 / (1.0 + 5.0 * Zeta)
    elseif Zeta >= ZetaS
        return sqrt(1.0 - 16.0 * Zeta)
    else
        return libm_pow(AMoS - CMoS * Zeta, 1.0 / 3.0)
    end
end

@inline function shape_simple(Sigma)
    Sigma = _fmax(-1.0, _fmin(0.0, Sigma))
    SigmaMu = -Sigma
    # Omega develop keeps this grouping in kppShapeMomentum/kppShapeScalar
    # (only kppShapeMatched's Simple term uses Math::pow<2>, #598)
    return SigmaMu * (1.0 - SigmaMu) * (1.0 - SigmaMu)
end

@inline function shape_matched(Sigma, ShapeAtBase)
    Sigma = _fmax(-1.0, _fmin(0.0, Sigma))
    SigmaMu = -Sigma
    Simple = SigmaMu * ((1.0 - SigmaMu) * (1.0 - SigmaMu))   # Math::pow<2> (#598)
    Smooth = SigmaMu * SigmaMu * (3.0 - 2.0 * SigmaMu)
    return Simple + ShapeAtBase * Smooth
end

@inline match_shape(InteriorCoeff, HOBL, W) =
    (HOBL <= 0.0 || W <= 0.0) ? 0.0 : InteriorCoeff / (HOBL * W)

"kppTurbScales -> (w_m, w_s)"
@inline function turb_scales(UStar, BuoyFlux, HOBL, SigmaLoc)
    WMTurb = 0.0
    WSTurb = 0.0
    if UStar > 0.0
        U3 = UStar * UStar * UStar
        Zeta = SigmaLoc * HOBL * BuoyFlux * VonKar / _kmax(U3, Tiny)
        WMTurb = VonKar * UStar * phi_inv_momentum(Zeta)
        WSTurb = VonKar * UStar * phi_inv_scalar(Zeta)
    elseif BuoyFlux < 0.0
        WM3 = -CMoM * SigmaLoc * HOBL * VonKar * BuoyFlux
        WS3 = -CMoS * SigmaLoc * HOBL * VonKar * BuoyFlux
        WMTurb = VonKar * libm_pow(_kmax(0.0, WM3), 1.0 / 3.0)
        WSTurb = VonKar * libm_pow(_kmax(0.0, WS3), 1.0 / 3.0)
    end
    return WMTurb, WSTurb
end

@inline nonlocal_cs(SLE) = 10.0 * VonKar * libm_pow(CMoS * VonKar * SLE, 1.0 / 3.0)

@inline function clamp_osbl(d, dmin, dmax, ice, dice)
    d = _fmax(d, dmin)
    if ice
        d = _fmax(d, dice)
    end
    return _fmin(d, dmax)
end

"""
    osbl_index(zInt, c, kmin, kmax, Ssh, d, Val(N)[, Val(Tol)])

kppOSBLIndex: the layer whose interfaces bracket the OSBL depth (else KMax).
With `Tol > 0` (option `VertMix.KPP.OSBLIndexTieTolerance`, Omega issue draft 01,
off by default) a depth within `Tol` (m) of an interface is assigned to the layer
above it: `d >= za - Tol && d <= zb + Tol`, the first (shallowest) such layer, as
the tested Omega patch `kppOSBLIndexTol`. `Tol` is a compile-time constant; with
`Tol == 0` the test is Omega e17561c's.
"""
@inline function osbl_index(zInt, c, kmin, kmax, Ssh, d, ::Val{N}, ::Val{Tol}=Val(0.0)) where {N, Tol}
    # (level loop unrolled at compile time: no loop in reverse mode)
    res, _ = maybe_static_reduce(osbl_index_term, (kmax, false), Val(N), unroll_on(zInt), zInt, c,
                                 kmin, kmax, Ssh, d, Val(Tol))
    return res
end

@inline function osbl_index_term(k, acc, zInt, c, kmin, kmax, Ssh, d, ::Val{Tol}) where {Tol}
    res, found = acc
    @inbounds if k >= kmin && k < kmax && !found
        za = Ssh - zInt[k, c]
        zb = Ssh - zInt[k+1, c]
        hit = Tol > 0.0 ? (d >= za - Tol && d <= zb + Tol) : (d >= za && d <= zb)
        if hit
            res = k
            found = true
        end
    end
    return (res, found)
end

@inline function langmuir_enhancement(Wind10m, UStar, HBL)
    UStar = _fmax(MinUStar, UStar)
    Wind10m = _fmax(0.0, Wind10m)
    HBL = _fmax(1.0, HBL)
    UStokes = _fmax(0.0, 0.016 * _fmax(0.0, Wind10m))
    La = sqrt(_fmax(MinUStar, UStar) / _fmax(MinStokesDrift, UStokes))
    LaInv = 1.0 / _fmax(0.5, La)
    RL = sqrt(1.0 + 0.5 * (LaInv * LaInv))                  # Math::pow<2> (#598)
    return _fmin(2.0, _fmax(1.0, RL))
end

# ---------------------------------------------------------------------------
# Potential density, surface forcing, Langmuir factor
# ---------------------------------------------------------------------------
@kernel function pot_density_kernel!(rho, svDisp, minLC, maxLC,
                                     ::Val{N}) where {N}
    k, c = @index(Global, NTuple)
    @inbounds if k >= minLC[c] && k <= maxLC[c]
        rho[k, c] = 1.0 / _kmax(1.0e-12, svDisp[k, c])
    end
end

@kernel function ref_pressure_kernel!(refP, sfcP, ::Val{N}) where {N}
    k, c = @index(Global, NTuple)
    @inbounds refP[k, c] = sfcP[c]
end

@kernel function kpp_sfc_forcing_kernel!(uStar, b0, stressZ, stressM, F,
                                         Ct, Sa, pMid, sv,
                                         eosCoeffs, minLC, code,
                                         ::Val{N}, ::Val{UseTr}, zInt, maxLC, kRed,
                                         kBlue, swP, ::Val{PenSW}) where {N, UseTr, PenSW}
    c = @index(Global, Linear)
    @inbounds begin
        kt = minLC[c]
        if kt >= 1 && kt <= N
            TauMag = sqrt(stressZ[c] * stressZ[c] + stressM[c] * stressM[c])
            uStar[c] = sqrt(_kmax(0.0, TauMag / RhoSw))
            b0[c] = 0.0
            if UseTr
                SaTop = Sa[kt, c]
                CtTop = Ct[kt, c]
                PTopDb = pMid[kt, c] * Pa2Db
                HeatFlux = sfc_heat_flux_without_mass_enthalpy(F, c, SaTop, PTopDb, code)
                if PenSW
                    # Omega develop (#747): only the shortwave absorbed above
                    # SurfaceBuoyancyDepth (swP[5]) enters B0
                    kb = maxLC[c]
                    ColumnDepth = abs(zInt[kb+1, c] - zInt[kt, c])
                    HeatFlux -= F[12, c] *
                                sfc_shortwave_transmission_below_depth(swP[5], ColumnDepth, swP[1],
                                                                       swP[2], swP[3], kRed[c],
                                                                       swP[4], kBlue[c])
                end
                FreshWaterFlux = F[1, c] + F[2, c] + F[3, c] + F[4, c] + F[5, c] + F[6, c]
                TempFlux = HeatFlux * (1.0 / (RhoSw * Cp0Sw))
                SaltFlux = F[13, c] * (1.e3 / RhoSw) - FreshWaterFlux * SaTop / RhoSw
                SpVol = _kmax(1.0e-12, sv[kt, c])
                Alpha = eos_alpha(code, SaTop, CtTop, PTopDb, SpVol, eosCoeffs)
                Beta = eos_beta(code, SaTop, CtTop, PTopDb, SpVol, eosCoeffs)
                b0[c] = Gravity * (Alpha * TempFlux - Beta * SaltFlux)
            end
        end
    end
end

@kernel function langmuir_kernel!(lfac, iceFrac, uStar, wind,
                                  P, ::Val{Use}) where {Use}
    c = @index(Global, Linear)
    @inbounds if Use && iceFrac[c] < P[3]
        lfac[c] = langmuir_enhancement(wind[c], uStar[c], 50.0)
    else
        lfac[c] = 1.0
    end
end

# ---------------------------------------------------------------------------
# Stage 1: OSBL depth
# ---------------------------------------------------------------------------
@kernel function osbl_diag_init_kernel!(riBulk, riShear, vt2, bJump, minLC, maxLC,
                                        ::Val{N}) where {N}
    k, c = @index(Global, NTuple)
    @inbounds if k >= minLC[c] && k <= maxLC[c] + 1
        riBulk[k, c] = 0.0
        riShear[k, c] = 0.0
        vt2[k, c] = 0.0
        bJump[k, c] = 0.0
    end
end

# The six mesh arrays come in one tuple `meshc = (nEdgesOnCell, edgesOnCell,
# cellsOnCell, areaCell, dcEdge, dvEdge)`: with them as separate arguments the
# kernel had 31, and the reverse-mode GPU kernel (KernelAbstractions' `gpu_rev`
# calling Enzyme's adjoint thunk with the context and the tape as well) splats
# 33 values, above Julia's `max_tuple_splat = 32`; the splat is then not inferred
# and the CUDA compile fails (InvalidIRError: jl_f__apply_iterate). Keep kernels
# well below 30 arguments.
# OSBL search in two kernels (no data-dependent loop left for Enzyme's reverse
# kernels): (1) one thread per (layer K, cell) computes the bulk-Richardson
# diagnostics of layer K, recomputing the surface-layer averages from the top
# (2) one thread per cell finds the first critical crossing, clears the
# diagnostics below it (the former kernel stopped there unless Full) and
# interpolates the OSBL depth.
#
# The surface-layer averages: the former kernel advanced them incrementally
# from layer to layer (while depth(next interface) < SurfLayerDepth(K)).
# SurfLayerDepth = SLE * (Ssh - zInt[K+1]) does not decrease with K, so every
# step taken for an earlier layer is also taken for K: starting from the top
# for each K takes the same steps in the same order and gives the same sums
# bit for bit. The steps are unrolled over N with a `going` flag.
@kernel function osbl_profile_kernel!(riBulk, riShear, vt2, bJump,
                                      rho, u, vt, uStar, b0,
                                      bvf, lfac, zInt, zMid, ssh, meshc, minLC, maxLC,
                                      minLEB, maxLET, P, es,
                                      ::Val{N}, ::Val{ME}, ::Val{U},
                                      ::Val{TopFix}=Val(0)) where {N, ME, U, TopFix}
    K, c = @index(Global, NTuple)
    nEdgesOnCell, edgesOnCell, cellsOnCell, areaCell, dcEdge, dvEdge = meshc
    @inbounds begin
        KMin = Int(minLC[c])
        KMax = Int(maxLC[c])
        Ssh = ssh[c]
        KInt = K + 1
        ZDepth = Ssh - zInt[min(KInt, N + 1), c]
        if !(KMin < 1 || KMin > N || KMax < KMin) && K >= KMin && K <= KMax &&
           !(ZDepth < NumericalTolerance)
            UStar = uStar[c]
            BuoyFlux = b0[c]
            ZCenter = Ssh - zMid[K, c]
            RiCritical = P[1]
            SLE = P[2]
            RiScaling = 1.0 - 0.5 * SLE
            BuoyFluxEff = BuoyFlux * lfac[c]
            CSUnres = 24.0 * sqrt(17.0)
            VtCoef = sqrt(0.2 / _fmax(NumericalTolerance, CSUnres * SLE)) / (VonKar * VonKar)
            NEdges = nEdgesOnCell[c]
            InvAreaCell = 1.0 / areaCell[c]
            SurfLayerDepth = SLE * ZDepth

            # cell surface-layer density average
            ThickTop = abs(zInt[KMin+1, c] - zInt[KMin, c])
            RhoTop = rho[KMin, c]
            if TopFix == 2
                # Omega issue draft 03, anomaly form: the surface-layer density is
                # accumulated as an anomaly from the top value as well (SumDRho)
                _, SumThickness, SumRho, SumDRho, _ =
                    maybe_static_reduce(osbl_cell_step_anom,
                                        (KMin, ThickTop, rho[KMin, c] * ThickTop, 0.0, true),
                                        Val(N), Val(U), K, c, Ssh, SurfLayerDepth, zInt, rho,
                                        RhoTop, Val(N))
            else
                _, SumThickness, SumRho, _ = maybe_static_reduce(osbl_cell_step,
                                                                 (KMin, ThickTop,
                                                                  rho[KMin, c] * ThickTop, true),
                                                                 Val(N), Val(U), K, c, Ssh,
                                                                 SurfLayerDepth, zInt, rho, Val(N))
                SumDRho = 0.0
            end
            InvSumThickness = 1.0 / SumThickness
            RhoAvgSurf = SumRho * InvSumThickness
            RhoK = rho[K, c]
            DeltaRho = RhoK - RhoAvgSurf
            if TopFix == 1 && K == KMin
                DeltaRho = 0.0                 # issue draft 03, form 1
            elseif TopFix == 2
                DeltaRho = (RhoK - RhoTop) - SumDRho * InvSumThickness
            end
            DeltaB = Gravity * DeltaRho / RhoSw
            bJump[KInt, c] = DeltaB

            # per-edge surface-layer velocity averages and the shear
            if es === nothing
                DeltaVSq, EdgeWeightSum = maybe_static_reduce(osbl_edge_shear, (0.0, 0.0), Val(ME),
                                                              Val(U), K, c, NEdges, InvAreaCell,
                                                              SurfLayerDepth, edgesOnCell,
                                                              cellsOnCell, dcEdge, dvEdge, minLEB,
                                                              maxLET, zInt, ssh, u, vt, Val(N),
                                                              Val(U))
            else
                # the same sum over the precomputed per-edge terms (osbl_edge_term_kernel!)
                DeltaVSq, EdgeWeightSum = maybe_static_reduce(osbl_edge_sum, (0.0, 0.0), Val(ME),
                                                              Val(U), K, c, es)
            end
            if EdgeWeightSum > 0.0
                DeltaVSq /= EdgeWeightSum
            end
            riShear[KInt, c] = DeltaVSq

            WTurb = 0.0
            if UStar > NumericalTolerance
                U3 = UStar * UStar * UStar
                Zeta = SLE * ZDepth * VonKar * BuoyFluxEff / _fmax(U3, Tiny)
                WTurb = VonKar * UStar * phi_inv_scalar(Zeta)
            elseif BuoyFluxEff < 0.0
                WS3 = -CMoS * SLE * ZDepth * VonKar * BuoyFluxEff
                WTurb = VonKar * libm_pow(_kmax(WS3, 0.0), 1.0 / 3.0)
            end

            NInt = sqrt(_kmax(0.0, bvf[KInt, c]))
            Cv = NInt < 0.002 ? (2.1 - 200.0 * NInt) : 1.7
            Vt2 = _fmax(MinUnresolvedShearSq,
                        Cv * VtCoef * ZCenter * NInt * WTurb / RiCritical)
            vt2[KInt, c] = Vt2
            VelScaleSq = DeltaVSq + Vt2
            RiBulk = RiScaling * DeltaB * ZCenter / VelScaleSq
            riBulk[KInt, c] = RiBulk
        end
    end
end

# one step of the cell surface-layer advance (the former `while` loop body)
@inline function osbl_cell_step(j, acc, K, c, Ssh, SurfLayerDepth, zInt, rho, ::Val{N}) where {N}
    # (branch-free select form, same values: a data-dependent branch here, unrolled
    # N times, blows up Enzyme's GPU compile; loads are clamped in bounds and only
    # used when the step is taken, where the clamp does not change them)
    ks, st, sr, going = acc
    @inbounds begin
        take = going && ks < K && (Ssh - zInt[ks+1, c]) < SurfLayerDepth
        k1 = min(ks + 1, N)
        DZ = abs(zInt[k1+1, c] - zInt[k1, c])
        st1 = st + DZ
        sr1 = sr + rho[k1, c] * DZ
    end
    return (ifelse(take, ks + 1, ks), ifelse(take, st1, st), ifelse(take, sr1, sr), take)
end

# `osbl_cell_step` plus the anomaly sum sum((rho_k - RhoTop) h_k) (TopFix == 2)
@inline function osbl_cell_step_anom(j, acc, K, c, Ssh, SurfLayerDepth, zInt, rho, RhoTop,
                                     ::Val{N}) where {N}
    ks, st, sr, sd, going = acc
    @inbounds begin
        take = going && ks < K && (Ssh - zInt[ks+1, c]) < SurfLayerDepth
        k1 = min(ks + 1, N)
        DZ = abs(zInt[k1+1, c] - zInt[k1, c])
        st1 = st + DZ
        sr1 = sr + rho[k1, c] * DZ
        sd1 = sd + (rho[k1, c] - RhoTop) * DZ
    end
    return (ifelse(take, ks + 1, ks), ifelse(take, st1, st), ifelse(take, sr1, sr),
            ifelse(take, sd1, sd), take)
end

# one edge of the cell: its surface-layer averages (initial layer, then the
# unrolled advance) and its weighted shear contribution
@inline function osbl_edge_shear(J, acc, K, c, NEdges, InvAreaCell, SurfLayerDepth, edgesOnCell,
                                 cellsOnCell, dcEdge, dvEdge, minLEB, maxLET, zInt, ssh, u, vt,
                                 ::Val{N}, ::Val{U}) where {N, U}
    DeltaVSq, EdgeWeightSum = acc
    EdgeShear, wt, ok = osbl_edge_term(J, K, c, NEdges, InvAreaCell, SurfLayerDepth, edgesOnCell,
                                       cellsOnCell, dcEdge, dvEdge, minLEB, maxLET, zInt, ssh, u,
                                       vt, Val(N), Val(U))
    if ok
        DeltaVSq += wt * EdgeShear
        EdgeWeightSum += wt
    end
    return (DeltaVSq, EdgeWeightSum)
end

# the shear term of edge slot J of cell c for layer K and its weight; ok = false when
# the slot has no edge or the edge has no layer
@inline function osbl_edge_term(J, K, c, NEdges, InvAreaCell, SurfLayerDepth, edgesOnCell,
                                cellsOnCell, dcEdge, dvEdge, minLEB, maxLET, zInt, ssh, u, vt,
                                ::Val{N}, ::Val{U}) where {N, U}
    EdgeShear = 0.0; wt = 0.0; ok = false
    @inbounds if J <= NEdges
        e = edgesOnCell[J, c]
        kemin = minLEB[e]; kemax = maxLET[e]
        if kemax >= kemin && kemin >= 1 && kemin <= N
            wt = 0.25 * dcEdge[e] * dvEdge[e] * InvAreaCell
            jc = cellsOnCell[J, c]
            KEMin = Int(minLEB[e])
            KEMax = Int(maxLET[e])
            KIntE0 = min(KEMin + 1, N + 1)
            ZEdgeTop = 0.5 * (zInt[KEMin, c] + zInt[KEMin, jc])
            ZEdgeBot = 0.5 * (zInt[KIntE0, c] + zInt[KIntE0, jc])
            Thick0 = abs(ZEdgeBot - ZEdgeTop)
            KE0 = min(KEMin, N)
            SshEdge = 0.5 * (ssh[c] + ssh[jc])
            _, st, su, sv, _ = maybe_static_reduce(osbl_edge_step,
                                                   (KEMin, Thick0, u[KE0, e] * Thick0,
                                                    vt[KE0, e] * Thick0, true),
                                                   Val(N), Val(U), K, c, jc, e, KEMin, KEMax,
                                                   SshEdge, SurfLayerDepth, zInt, u, vt)
            KE = min(max(K, KEMin), KEMax)
            InvThickE = 1.0 / st
            UnAvg = su * InvThickE
            VtAvg = sv * InvThickE
            DUn = u[KE, e] - UnAvg
            DVt = vt[KE, e] - VtAvg
            EdgeShear = DUn * DUn + DVt * DVt
            ok = true
        end
    end
    return (EdgeShear, wt, ok)
end

# Compile time (GPU adjoint): the edge terms of osbl_profile_kernel! unrolled over all edge
# slots (ME) and, inside, over the levels (N) made it by far the largest kernel of the
# KPP configurations (qu240: Enzyme's augmented forward alone compiled for ~1300 s). They are
# computed here instead, one thread per (layer K, edge slot J, cell c), into
# es[2J-1, K, c] (shear) and es[2J, K, c] (weight; -1 when the slot does not count), and
# osbl_profile_kernel! sums them in the same order: same operations, same values.
@kernel function osbl_edge_term_kernel!(es, u, vt, zInt, ssh, meshc, minLC, maxLC, minLEB,
                                        maxLET, P, ::Val{N}, ::Val{ME},
                                        ::Val{U}) where {N, ME, U}
    K, jcell = @index(Global, NTuple)
    J = (jcell - 1) % ME + 1
    c = (jcell - 1) ÷ ME + 1
    nEdgesOnCell, edgesOnCell, cellsOnCell, areaCell, dcEdge, dvEdge = meshc
    @inbounds begin
        KMin = Int(minLC[c])
        KMax = Int(maxLC[c])
        Ssh = ssh[c]
        KInt = K + 1
        ZDepth = Ssh - zInt[min(KInt, N + 1), c]
        EdgeShear = 0.0; wt = -1.0
        if !(KMin < 1 || KMin > N || KMax < KMin) && K >= KMin && K <= KMax &&
           !(ZDepth < NumericalTolerance)
            SLE = P[2]
            NEdges = nEdgesOnCell[c]
            InvAreaCell = 1.0 / areaCell[c]
            SurfLayerDepth = SLE * ZDepth
            s, w, ok = osbl_edge_term(J, K, c, NEdges, InvAreaCell, SurfLayerDepth, edgesOnCell,
                                      cellsOnCell, dcEdge, dvEdge, minLEB, maxLET, zInt, ssh, u,
                                      vt, Val(N), Val(U))
            if ok
                EdgeShear = s; wt = w
            end
        end
        es[2J-1, K, c] = EdgeShear
        es[2J, K, c] = wt
    end
end

# K.edgeTerms if K has it, else nothing (decided from the type: no run-time branch)
@generated _edge_terms(K::NamedTuple{names}) where {names} =
    (:edgeTerms in names) ? :(getfield(K, :edgeTerms)) : :(nothing)
_edge_terms(K) = nothing

@inline function osbl_edge_sum(J, acc, K, c, es)
    DeltaVSq, EdgeWeightSum = acc
    @inbounds begin
        wt = es[2J, K, c]
        if wt >= 0.0
            DeltaVSq += wt * es[2J-1, K, c]
            EdgeWeightSum += wt
        end
    end
    return (DeltaVSq, EdgeWeightSum)
end

@inline function osbl_edge_step(j, acc, K, c, jc, e, KEMin, KEMax, SshEdge, SurfLayerDepth,
                                zInt, u, vt)
    # (select form as in `osbl_cell_step`)
    ks, st, su, sv, going = acc
    # Omega PR #705 (b1cdb58924): the edge surface-layer average stops at the edge
    # bottom (KEdgeMax = min(K, KEMax)), so it never reads ZInterface below the
    # shallower cell's floor
    KEdgeMax = min(K, KEMax)
    @inbounds begin
        take = going && ks < KEdgeMax &&
               (SshEdge - 0.5 * (zInt[ks+1, c] + zInt[ks+1, jc])) < SurfLayerDepth
        k1 = min(ks + 1, K)
        KE = min(max(k1, KEMin), KEMax)
        ZEdgeTop = 0.5 * (zInt[k1, c] + zInt[k1, jc])
        ZEdgeBot = 0.5 * (zInt[k1+1, c] + zInt[k1+1, jc])
        DZ = abs(ZEdgeBot - ZEdgeTop)
        st1 = st + DZ
        su1 = su + u[KE, e] * DZ
        sv1 = sv + vt[KE, e] * DZ
    end
    return (ifelse(take, ks + 1, ks), ifelse(take, st1, st), ifelse(take, su1, su),
            ifelse(take, sv1, sv), take)
end

# first layer whose bulk Richardson number exceeds the critical value (0: none)
@inline function osbl_cross_term(K, KCross, c, KMin, KMax, Ssh, RiCritical, zInt, riBulk)
    @inbounds if KCross == 0 && K >= KMin && K <= KMax &&
                 !((Ssh - zInt[K+1, c]) < NumericalTolerance) && riBulk[K+1, c] > RiCritical
        KCross = K
    end
    return KCross
end

# below the crossing the former kernel had stopped: its diagnostics keep the
# initial zeros
@inline function osbl_clear_below!(K, _, c, KCross, KMax, riBulk, riShear, vt2, bJump)
    @inbounds if K > KCross && K <= KMax
        riBulk[K+1, c] = 0.0
        riShear[K+1, c] = 0.0
        vt2[K+1, c] = 0.0
        bJump[K+1, c] = 0.0
    end
    return nothing
end

@kernel function osbl_search_kernel!(osbl, osblIdx, riBulk, riShear, vt2, bJump,
                                     iceFrac, zInt, zMid, ssh, minLC, maxLC, P,
                                     ::Val{N}, ::Val{Full}, ::Val{U},
                                     ::Val{Tol}=Val(0.0)) where {N, Full, U, Tol}
    c = @index(Global, Linear)
    @inbounds begin
        KMin = Int(minLC[c])
        KMax = Int(maxLC[c])
        if !(KMin < 1 || KMin > N || KMax < KMin)
            KIntTop = KMin + 1
            KIntDeep = KMax + 1
            IceFrac = iceFrac[c]
            Ssh = ssh[c]
            OBLDepth = Ssh - zInt[KIntDeep, c]
            RiCritical = P[1]
            KCross = maybe_static_reduce(osbl_cross_term, 0, Val(N), Val(U), c, KMin, KMax, Ssh,
                                         RiCritical, zInt, riBulk)
            if !Full && KCross > 0
                maybe_static_reduce(osbl_clear_below!, nothing, Val(N), Val(U), c, KCross, KMax,
                                    riBulk, riShear, vt2, bJump)
            end
            if KCross >= KMin
                if KCross > KMin
                    KAbove = KCross - 1
                    KBelow = KCross
                    ZAbove = Ssh - zMid[KAbove, c]
                    ZBelow = Ssh - zMid[KBelow, c]
                    RiAbove = riBulk[KAbove+1, c]
                    RiBelow = riBulk[KBelow+1, c]
                    H = ZBelow - ZAbove
                    if H > NumericalTolerance
                        SlopeAbove = 0.0
                        if KCross > KMin + 1
                            KPrev = KAbove - 1
                            ZPrev = Ssh - zMid[KPrev, c]
                            RiPrev = riBulk[KPrev+1, c]
                            DZPrev = ZAbove - ZPrev
                            if abs(DZPrev) > NumericalTolerance
                                SlopeAbove = (RiAbove - RiPrev) / DZPrev
                            end
                        end
                        QuadA = (RiBelow - RiAbove - SlopeAbove * H) / (H * H)
                        QuadC = RiAbove - RiCritical
                        TCross = H
                        if abs(QuadA) < 1.0e-14
                            DRi = RiBelow - RiAbove
                            if abs(DRi) > NumericalTolerance
                                Frac = _fmax(0.0, _fmin(1.0, (RiCritical - RiAbove) / DRi))
                                TCross = Frac * H
                            end
                        else
                            Disc = SlopeAbove * SlopeAbove - 4.0 * QuadA * QuadC
                            if Disc >= 0.0
                                SqrtDisc = sqrt(Disc)
                                T1 = (-SlopeAbove + SqrtDisc) / (2.0 * QuadA)
                                T2 = (-SlopeAbove - SqrtDisc) / (2.0 * QuadA)
                                T1Ok = T1 >= 0.0 && T1 <= H
                                T2Ok = T2 >= 0.0 && T2 <= H
                                if T1Ok && T2Ok
                                    Mid = 0.5 * H
                                    TCross = abs(T1 - Mid) <= abs(T2 - Mid) ? T1 : T2
                                elseif T1Ok
                                    TCross = T1
                                elseif T2Ok
                                    TCross = T2
                                else
                                    TCross = H
                                end
                            end
                        end
                        TCross = _fmax(0.0, _fmin(H, TCross))
                        OBLDepth = ZAbove + TCross
                    else
                        OBLDepth = ZBelow
                    end
                else
                    OBLDepth = Ssh - zMid[KMin, c]
                end
            else
                OBLDepth = Ssh - zInt[KIntDeep, c]
            end

            TopLayerThickness = abs(zInt[KIntTop, c] - zInt[KMin, c])
            MaxOBLDepth = Ssh - zMid[KMax, c]
            OBLDepth = clamp_osbl(OBLDepth, TopLayerThickness, MaxOBLDepth, IceFrac > P[4], P[5])
            osbl[c] = OBLDepth
            osblIdx[c] = osbl_index(zInt, c, KMin, KMax, Ssh, OBLDepth, Val(N), Val(Tol))
        end
    end
end

@kernel function osbl_smooth_kernel!(smooth, osbl, nEdgesOnCell, cellsOnCell,
                                     areaCell, ::Val{ME}) where {ME}
    c = @index(Global, Linear)
    @inbounds begin
        nC = length(osbl)
        AreaSum, BLDSum, EdgeCount = static_reduce(osbl_smooth_term, (0.0, 0.0, 0), Val(ME), c,
                                                   nC, nEdgesOnCell[c], cellsOnCell, areaCell,
                                                   osbl)
        if EdgeCount > 0
            SelfArea = areaCell[c]
            BLDSum += osbl[c] * Float64(EdgeCount) * SelfArea
            AreaSum += Float64(EdgeCount) * SelfArea
        end
        smooth[c] = AreaSum > 0.0 ? BLDSum / AreaSum : osbl[c]
    end
end

@inline function osbl_smooth_term(J, acc, c, nC, nE, cellsOnCell, areaCell, osbl)
    AreaSum, BLDSum, EdgeCount = acc
    @inbounds if J <= nE
        nb = cellsOnCell[J, c]
        if nb >= 1 && nb <= nC
            NbrArea = areaCell[nb]
            BLDSum += 2.0 * NbrArea * osbl[nb]
            AreaSum += 2.0 * NbrArea
            EdgeCount += 1
        end
    end
    return (AreaSum, BLDSum, EdgeCount)
end

@kernel function osbl_commit_kernel!(osbl, osblIdx, smooth, zInt, zMid,
                                     ssh, minLC, maxLC, ::Val{N},
                                     ::Val{Tol}=Val(0.0)) where {N, Tol}
    c = @index(Global, Linear)
    @inbounds begin
        KMin = Int(minLC[c]); KMax = Int(maxLC[c])
        if KMin >= 1 && KMin <= N && KMax >= KMin
            Ssh = ssh[c]
            TopLayerThickness = abs(zInt[KMin+1, c] - zInt[KMin, c])
            MaxOBLDepth = Ssh - zMid[KMax, c]
            v = clamp_osbl(smooth[c], TopLayerThickness, MaxOBLDepth, false, 0.0)
            osbl[c] = v
            osblIdx[c] = osbl_index(zInt, c, KMin, KMax, Ssh, v, Val(N), Val(Tol))
        end
    end
end

# ---------------------------------------------------------------------------
# Stage 2: mixing coefficients
# ---------------------------------------------------------------------------
# KPPCoeffsInit + KPPMixingCoeffs, one thread per (interface, cell): every
# interface of the column is written by the profile (KPPCoeffsInit's values
# are all overwritten); then the enhanced diffusion at the OSBL base, one
# thread per cell (coeffs_enhance_kernel!)
@kernel function coeffs_kernel!(diff, visc, nonLocal, wTurb, osbl, osblIdx,
                                uStar, b0, lfac, intDiff,
                                intVisc, zInt, zMid, ssh,
                                minLC, maxLC, P, ::Val{N},
                                ::Val{UseInt}, ::Val{Match}, ::Val{Enh}) where {N, UseInt, Match, Enh}
    K, c = @index(Global, NTuple)
    @inbounds begin
        KMin = Int(minLC[c]); KMax = Int(maxLC[c])
        if KMin >= 1 && KMin <= N && KMax >= KMin
            # KPPMixingCoeffs
            SLE = P[2]
            NonLocalCs = nonlocal_cs(SLE)
            H = osbl[c]
            KMatch = min(KMax + 1, Int(osblIdx[c]) + 1)
            Ssh = ssh[c]
            UStar = uStar[c]
            BuoyFlux = b0[c]
            BuoyFluxEff = BuoyFlux * lfac[c]
            if K >= KMin && K <= KMax + 1
                ZDepth = Ssh - zInt[K, c]
                if ZDepth <= H && H > 0.0
                    Sigma = -ZDepth / H
                    Sigma = _fmax(-1.0, _fmin(0.0, Sigma))
                    SigmaCoord = -Sigma
                    SigmaLoc = _fmin(SLE, _fmax(0.0, SigmaCoord))
                    WMTurb, WSTurb = turb_scales(UStar, BuoyFluxEff, H, SigmaLoc)
                    MatchViscShape = Match ? match_shape(intVisc[KMatch, c], H, WMTurb) : 0.0
                    MatchDiffShape = Match ? match_shape(intDiff[KMatch, c], H, WSTurb) : 0.0
                    ShapeM = Match ? shape_matched(Sigma, MatchViscShape) : shape_simple(Sigma)
                    visc[K, c] = H * WMTurb * ShapeM
                    ShapeS = Match ? shape_matched(Sigma, MatchDiffShape) : shape_simple(Sigma)
                    diff[K, c] = H * WSTurb * ShapeS
                    wTurb[K, c] = WSTurb
                    NonLocalShape = shape_simple(Sigma)
                    nonLocal[K, c] = BuoyFlux <= 0.0 ? NonLocalCs * NonLocalShape : 0.0
                else
                    diff[K, c] = UseInt ? intDiff[K, c] : 0.0
                    visc[K, c] = UseInt ? intVisc[K, c] : 0.0
                    nonLocal[K, c] = 0.0
                    wTurb[K, c] = 0.0
                end
            end
        end
    end
end

@kernel function coeffs_enhance_kernel!(diff, visc, nonLocal, osbl, osblIdx,
                                        uStar, b0, lfac, intDiff,
                                        intVisc, zInt, zMid, ssh,
                                        minLC, maxLC, P, ::Val{N},
                                        ::Val{UseInt}, ::Val{Match}) where {N, UseInt, Match}
    c = @index(Global, Linear)
    @inbounds begin
        KMin = Int(minLC[c]); KMax = Int(maxLC[c])
        if KMin >= 1 && KMin <= N && KMax >= KMin
            SLE = P[2]
            H = osbl[c]
            KMatch = min(KMax + 1, Int(osblIdx[c]) + 1)
            Ssh = ssh[c]
            UStar = uStar[c]
            BuoyFlux = b0[c]
            BuoyFluxEff = BuoyFlux * lfac[c]
            # enhanced diffusion at the OSBL base (Large et al. 1994, App. D)
            if H > 0.0
                KOBL = max(KMin, min(Int(osblIdx[c]), KMax))
                ZMidOBL = Ssh - zMid[KOBL, c]
                TargetOutsideOSBL = H >= ZMidOBL
                KKtup = TargetOutsideOSBL ? KOBL : max(KMin, KOBL - 1)
                KTarget = TargetOutsideOSBL ? min(KOBL + 1, KMax + 1) : max(KMin + 1, KOBL)
                ZKtup = Ssh - zMid[KKtup, c]
                ZNext = KKtup < KMax ? (Ssh - zMid[KKtup+1, c]) : (Ssh - zInt[KKtup+1, c])
                Delta = _fmax(0.0, _fmin(1.0, (H - ZKtup) / (ZNext - ZKtup)))
                OneMinusDelta = 1.0 - Delta
                SigmaKtup = -ZKtup / H
                SigmaKtup = _fmax(-1.0, _fmin(0.0, SigmaKtup))
                SigmaCoord = -SigmaKtup
                SigmaLoc = _fmin(SLE, _fmax(0.0, SigmaCoord))
                WMKtup, WSKtup = turb_scales(UStar, BuoyFluxEff, H, SigmaLoc)
                MatchViscShape = Match ? match_shape(intVisc[KMatch, c], H, WMKtup) : 0.0
                MatchDiffShape = Match ? match_shape(intDiff[KMatch, c], H, WSKtup) : 0.0
                ViscKtup = H * WMKtup * (Match ? shape_matched(SigmaKtup, MatchViscShape) :
                                                 shape_simple(SigmaKtup))
                DiffKtup = H * WSKtup * (Match ? shape_matched(SigmaKtup, MatchDiffShape) :
                                                 shape_simple(SigmaKtup))
                ViscProfile = visc[KTarget, c]
                DiffProfile = diff[KTarget, c]
                EnhVisc = OneMinusDelta * OneMinusDelta * ViscKtup + Delta * Delta * ViscProfile
                EnhDiff = OneMinusDelta * OneMinusDelta * DiffKtup + Delta * Delta * DiffProfile
                OldVisc = UseInt ? intVisc[KTarget, c] : 0.0
                OldDiff = UseInt ? intDiff[KTarget, c] : 0.0
                NewVisc = OneMinusDelta * OldVisc + Delta * EnhVisc
                NewDiff = OneMinusDelta * OldDiff + Delta * EnhDiff
                visc[KTarget, c] = NewVisc
                diff[KTarget, c] = NewDiff
                if !TargetOutsideOSBL && DiffProfile != 0.0
                    nonLocal[KTarget, c] = nonLocal[KTarget, c] * NewDiff / DiffProfile
                elseif !TargetOutsideOSBL
                    nonLocal[KTarget, c] = 0.0
                end
            end
        end
    end
end

# ---------------------------------------------------------------------------
# Host driver
# ---------------------------------------------------------------------------
"""
    kpp_update!(K, eos, Ct, Sa, u, vt, F, stressZ, stressM, pMid, sfcP, sv, bvf, zInt,
                zMid, ssh, mesh, minLC, maxLC, minLEB, maxLET, P, intDiff, intVisc;
                use_tracer_forcing, langmuir, smoothing, enhanced, match_both,
                full_ri_profile, tie_tol=0.0, top_fix=0)

KPPMix::update for every cell. `K` is the named tuple of KPP arrays (see
`kpp_arrays`): `osbl, osblIdx, diff, visc, nonLocal, riBulk, riShear, vt2,
bJump, wTurb, rho, uStar, b0, refP, svDisp, lfac, smooth, iceFrac, wind`.
`eos` is an `OmegaEos` equation of state, `F` the surface flux matrix of
`OmegaSfcForcing` (ignored unless `use_tracer_forcing`), `vt` the tangential
velocity, `P` the device parameters of [`kpp_params`](@ref), and
`mesh = (nEdgesOnCell, edgesOnCell, cellsOnCell, areaCell, dcEdge, dvEdge)`.

Two options that are not in Omega e17561c (both off by default, then the result is
Omega e17561c's bit for bit; both compile-time constants, so no run-time branch):
- `tie_tol` (m, yaml `VertMix.KPP.OSBLIndexTieTolerance`): tolerance of the OSBL
  index test in the search and the commit (Omega issue draft 01); see [`osbl_index`](@ref).
- `top_fix` (yaml `VertMix.KPP.TopBuoyancyJumpFix`): buoyancy jump at the top level
  exactly 0 (Omega issue draft 03). 1: `DeltaRho = 0` at `K == KMin`; 2: surface-layer
  density average accumulated as an anomaly from the top density,
  `DeltaRho = (RhoK - RhoTop) - sum((rho_k - RhoTop) h_k) / sum(h_k)` (the form used
  for the issue's tested numbers).
"""
function kpp_update!(K, eos, Ct, Sa, u, vt, F, stressZ, stressM, pMid, sfcP, sv, bvf, zInt,
                     zMid, ssh, mesh, minLC, maxLC, minLEB, maxLET, P, intDiff, intVisc;
                     use_tracer_forcing::Bool, langmuir::Bool, smoothing::Bool,
                     enhanced::Bool, match_both::Bool, full_ri_profile::Bool=false,
                     tie_tol::Float64=0.0, top_fix::Int=0,
                     pen_sw::Bool=false, kRed=nothing, kBlue=nothing, swP=nothing,
                     nthreads=NTHREADS)
    backend = KA.get_backend(K.diff)
    VU = Val(KA.isgpu(backend))   # unroll the OSBL loops on GPUs only (CPU adjoint compile time)
    N, nC = size(K.rho)
    mesh = MeshArrays(mesh)
    nEdgesOnCell, edgesOnCell, cellsOnCell, areaCell, dcEdge, dvEdge = mesh
    VN = Val(N); VME = Val(size(edgesOnCell, 1))
    # potential density: specific volume displaced to the surface pressure
    ref_pressure_kernel!(backend, column_wg(N))(K.refP, sfcP, VN, ndrange=(N, nC))
    compute_specvol!(K.svDisp, eos, Ct, Sa, K.refP, minLC, maxLC; nthreads)
    pot_density_kernel!(backend, column_wg(N))(K.rho, K.svDisp, minLC, maxLC, VN,
                                               ndrange=(N, nC))
    # surface forcing
    kpp_sfc_forcing_kernel!(backend, nthreads)(K.uStar, K.b0, stressZ, stressM, F, Ct, Sa,
                                               pMid, sv, eos_coeffs(eos, sv), minLC,
                                               eos_code(eos), VN, Val(use_tracer_forcing),
                                               zInt, maxLC, kRed, kBlue, swP, Val(pen_sw),
                                               ndrange=nC)
    # stage 1
    langmuir_kernel!(backend, nthreads)(K.lfac, K.iceFrac, K.uStar, K.wind, P, Val(langmuir),
                                        ndrange=nC)
    osbl_diag_init_kernel!(backend, column_wg(N + 1))(K.riBulk, K.riShear, K.vt2, K.bJump, minLC,
                                                      maxLC, VN, ndrange=(N + 1, nC))
    # per-edge shear terms in their own kernel when K has the buffer (kpp_arrays on GPUs)
    es = _edge_terms(K)
    if es !== nothing
        osbl_edge_term_kernel!(backend, column_wg(N))(es, u, vt, zInt, ssh, mesh, minLC, maxLC,
                                                      minLEB, maxLET, P, VN, VME, VU,
                                                      ndrange=(N, size(edgesOnCell, 1) * nC))
    end
    osbl_profile_kernel!(backend, column_wg(N))(K.riBulk, K.riShear, K.vt2, K.bJump, K.rho, u, vt,
                                                K.uStar, K.b0, bvf, K.lfac, zInt, zMid, ssh, mesh,
                                                minLC, maxLC, minLEB, maxLET, P, es, VN, VME, VU,
                                                Val(top_fix), ndrange=(N, nC))
    osbl_search_kernel!(backend, nthreads)(K.osbl, K.osblIdx, K.riBulk, K.riShear, K.vt2, K.bJump,
                                           K.iceFrac, zInt, zMid, ssh, minLC, maxLC, P, VN,
                                           Val(full_ri_profile), VU, Val(tie_tol), ndrange=nC)
    if smoothing
        osbl_smooth_kernel!(backend, nthreads)(K.smooth, K.osbl, nEdgesOnCell, cellsOnCell,
                                               areaCell, VME, ndrange=nC)
        osbl_commit_kernel!(backend, nthreads)(K.osbl, K.osblIdx, K.smooth, zInt, zMid, ssh,
                                               minLC, maxLC, VN, Val(tie_tol), ndrange=nC)
    end
    # stage 2 (interior coefficients are used only by MatchBoth, as Omega)
    coeffs_kernel!(backend, column_wg(N + 1))(K.diff, K.visc, K.nonLocal, K.wTurb, K.osbl,
                                              K.osblIdx, K.uStar, K.b0, K.lfac, intDiff, intVisc,
                                              zInt, zMid, ssh, minLC, maxLC, P, VN,
                                              Val(match_both), Val(match_both), Val(enhanced),
                                              ndrange=(N + 1, nC))
    enhanced &&
        coeffs_enhance_kernel!(backend, nthreads)(K.diff, K.visc, K.nonLocal, K.osbl, K.osblIdx,
                                                  K.uStar, K.b0, K.lfac, intDiff, intVisc, zInt,
                                                  zMid, ssh, minLC, maxLC, P, VN,
                                                  Val(match_both), Val(match_both), ndrange=nC)
    return nothing
end

# ---------------------------------------------------------------------------
# VertMix::computeVertMix with KPP
# ---------------------------------------------------------------------------
@kernel function vert_mix_coeff_kpp_kernel!(VertDiff, VertVisc, intDiff, intVisc,
                                            RiSmoothed, BVF, kppDiff,
                                            kppVisc, osblIdx, minLC,
                                            maxLC, params, ::Val{N},
                                            ::Val{Shear}, ::Val{Conv},
                                            ::Val{Match}) where {N, Shear, Conv, Match}
    k, c = @index(Global, NTuple)
    @inbounds begin
        kmin = minLC[c]; kmax = maxLC[c]
        kbl = Int(osblIdx[c]) + 1
        backDiff = params[1]; backVisc = params[2]
        convDiff = params[3]; trigger = params[4]
        base = params[5]; ricrit = params[6]; ex = params[7]
        begin
            if k >= kmin && k <= kmax + 1
                d = backDiff
                v = backVisc
                interior = k >= kmin + 1 && k <= kmax
                if Shear && interior
                    s = shear_coeff(RiSmoothed[k, c], base, ricrit, ex)
                    d += s
                    v += s
                end
                if Match                          # MatchBoth interior snapshot
                    intDiff[k, c] = d
                    intVisc[k, c] = v
                end
                if k <= kbl
                    if Match
                        d = kppDiff[k, c]
                        v = kppVisc[k, c]
                    else
                        d += kppDiff[k, c]
                        v += kppVisc[k, c]
                    end
                end
                if Conv && interior && k > kbl && BVF[k, c] < trigger
                    d += convDiff
                    v += convDiff
                end
                if k == kmin || k == kmax + 1
                    d = zero(d)
                    v = zero(v)
                end
                VertDiff[k, c] = d
                VertVisc[k, c] = v
            end
        end
    end
end

"""
    compute_vert_mix_kpp!(VertDiff, VertVisc, Ri, RiSmoothed, work, U, Vt, BVF, GeomZMid,
                          mesh_arrays, minLayerCell, maxLayerCell, maxLayerEdgeTop, params,
                          kppDiff, kppVisc, osblIdx, intDiff, intVisc; shear, convective,
                          ri_smooth_loops, match_both)

`OmegaVertMix.compute_vert_mix!` with Omega's KPP steps: the background + shear
coefficients (snapshot into `intDiff`/`intVisc` for MatchBoth), then the KPP
coefficients on the interfaces down to `osblIdx + 1` (added, or for MatchBoth
replacing), then convection only below that interface, then zero at the top
and bottom interfaces.
"""
function compute_vert_mix_kpp!(VertDiff, VertVisc, Ri, RiSmoothed, work, U, Vt, BVF, GeomZMid,
                               mesh_arrays, minLayerCell, maxLayerCell, maxLayerEdgeTop, params,
                               kppDiff, kppVisc, osblIdx, intDiff, intVisc;
                               shear::Bool=true, convective::Bool=true, ri_smooth_loops::Int=2,
                               match_both::Bool=false, nthreads=NTHREADS)
    backend = KA.get_backend(VertDiff)
    N, nCells = size(GeomZMid)
    nEdgesOnCell, edgesOnCell, cellsOnCell, dcEdge, dvEdge = MeshArrays(mesh_arrays)
    if shear
        compute_grad_richardson!(Ri, U, Vt, BVF, GeomZMid, nEdgesOnCell, edgesOnCell,
                                 cellsOnCell, dcEdge, dvEdge, maxLayerEdgeTop, minLayerCell,
                                 maxLayerCell, params; nthreads)
        smooth_121!(RiSmoothed, Ri, work, minLayerCell, maxLayerCell, ri_smooth_loops; nthreads)
    end
    vert_mix_coeff_kpp_kernel!(backend, column_wg(N + 1))(VertDiff, VertVisc, intDiff, intVisc,
                                                          RiSmoothed, BVF, kppDiff, kppVisc,
                                                          osblIdx, minLayerCell, maxLayerCell,
                                                          params, Val(N), Val(shear),
                                                          Val(convective), Val(match_both);
                                                          ndrange=(N + 1, nCells))
    return nothing
end

# ---------------------------------------------------------------------------
# KPPNonLocalTracerFluxOnCell
# ---------------------------------------------------------------------------
@kernel function nonlocal_kernel!(tend, sfcTrFlux, nonLocal, minLC,
                                  maxLC, ::Val{NT}, ::Val{N}) where {NT, N}
    k, c = @index(Global, NTuple)
    @inbounds if k >= minLC[c] && k <= maxLC[c]
        static_foreach(nonlocal_tracer!, Val(NT), k, c, tend, sfcTrFlux, nonLocal)
    end
end

@inline function nonlocal_tracer!(l, k, c, tend, sfcTrFlux, nonLocal)
    @inbounds tend[l, k, c] += sfcTrFlux[l, c] * (nonLocal[k, c] - nonLocal[k+1, c])
    return nothing
end

"`tend[l,k,c] += SurfaceTracerFlux[l,c] * (G[k] - G[k+1])` (KPP non-local tracer flux)."
function kpp_nonlocal_tendency!(tend, sfcTrFlux, nonLocal, minLC, maxLC; nthreads=NTHREADS)
    NT, N, nC = size(tend)
    nonlocal_kernel!(KA.get_backend(tend), column_wg(N))(tend, sfcTrFlux, nonLocal, minLC, maxLC,
                                                         Val(NT), Val(N), ndrange=(N, nC))
    return tend
end

end # module OmegaKPP
