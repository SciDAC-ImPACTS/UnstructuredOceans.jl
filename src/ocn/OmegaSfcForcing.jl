"""
    OmegaSfcForcing

Surface forcing of the thickness and tracer equations, ported from Omega
e17561c (`components/omega/src/ocn`):

- `SfcThicknessForcingOnCell` (TendencyTerms.h): the net freshwater mass flux
  plus the sea-ice salt flux, divided by `RhoSw`, added to the top layer.
- `SfcTracerForcingOnCell` (TendencyTerms.h): direct heat fluxes and the
  potential-enthalpy fluxes of the mass fluxes into conservative temperature,
  the sea-ice salt flux into salinity, both on the top layer; it also fills
  `SurfaceTracerFlux` (used by the KPP non-local flux).
- `PenetratingShortwaveOnCell` (TendencyTerms.h): three-band (near infrared,
  red, blue) exponential absorption of the shortwave flux.
- `sfcFreshWaterFlux`, `sfcHeatFluxWithoutMassEnthalpy` (SurfaceFlux.h) and
  `Eos::calcCtFreezing` (Eos.h), used by these terms and by KPP.

The thirteen `TracerForcingVars` cell fields are carried in one device matrix
`flux (NSFLUX, nCells)` with the row order below, so that they can be
Enzyme-active (gradients with respect to the forcing). Arithmetic follows the
C++ (same operations, same left-to-right summation order).

All terms are linear in the fluxes; the only non-smooth operation is
`max(CtLim, CtTop)` in the enthalpy of incoming freshwater (piecewise).
"""
module OmegaSfcForcing

using KernelAbstractions
const KA = KernelAbstractions
using ..OmegaConstants
import ..column_wg

export NSFLUX, SFLUX_NAMES, sfc_thickness_forcing!, sfc_tracer_forcing!,
       penetrating_shortwave!, ct_freezing, sfc_shortwave_transmission,
       sfc_shortwave_transmission_below_depth

const NTHREADS = 64

# GlobalConstants.h / pcd_const.h
const LatIce   = 333700.0                 # pcd::latent_heat_of_fusion_reference [J kg-1]
const Ct0Fw    = 0.0153                   # CT of freshwater at 0 C [degC]
const HFluxFac = 1.0 / (RhoSw * Cp0Sw)    # W m-2 -> degC m s-1
const SFluxFac = 1.e3 / RhoSw             # kg m-2 s-1 -> (g/kg) m s-1
const Salt2PPt = 1000.0

# rows of the flux matrix (Omega TracerForcingVars field names)
const IFX_SNOW = 1; const IFX_RAIN = 2; const IFX_EVAP = 3; const IFX_SIFW = 4
const IFX_ICERUNOFF = 5; const IFX_RIVER = 6; const IFX_LATENT = 7; const IFX_SENSIBLE = 8
const IFX_LWUP = 9; const IFX_LWDOWN = 10; const IFX_SIHEAT = 11; const IFX_SW = 12
const IFX_SISALT = 13
const NSFLUX = 13
const SFLUX_NAMES = ("SnowFlux", "RainFlux", "EvaporationFlux", "SeaIceFreshWaterFlux",
                     "IceRunoffFlux", "RiverRunoffFlux", "LatentHeatFluxEvap",
                     "SensibleHeatFlux", "LongWaveHeatFluxUp", "LongWaveHeatFluxDown",
                     "SeaIceHeatFlux", "ShortWaveHeatFlux", "SeaIceSaltFlux")

"SurfaceFlux.h `sfcFreshWaterFlux` (kg m-2 s-1)."
@inline sfc_fresh_water_flux(F, c) =
    F[IFX_SNOW, c] + F[IFX_RAIN, c] + F[IFX_EVAP, c] + F[IFX_SIFW, c] +
    F[IFX_ICERUNOFF, c] + F[IFX_RIVER, c]

"""
    ct_freezing(code, Sa, PDb, SaturationFract)

Eos::calcCtFreezing: TEOS-10 `gsw_ct_freezing_poly` (`code = Val(2)`), the
linear `-0.054 Sa/Psu2Gpkg` (`Val(1)`) or `-1.9` (constant, `Val(3)`). `PDb` in
dbar.
"""
@inline function ct_freezing(::Val{2}, Sa, PDb, SaturationFract)
    Sso = 35.16504
    C0  = 0.017947064327968736; C1 = -6.076099099929818; C2 = 4.883198653547851
    C3  = -11.88081601230542;   C4 = 13.34658511480257;  C5 = -8.722761043208607
    C6  = 2.082038908808201;    C7 = -7.389420998107497; C8 = -2.110913185058476
    C9  = 0.2295491578006229;   C10 = -0.9891538123307282; C11 = -0.08987150128406496
    C12 = 0.3831132432071728;   C13 = 1.054318231187074; C14 = 1.065556599652796
    C15 = -0.7997496801694032;  C16 = 0.3850133554097069; C17 = -2.078616693017569
    C18 = 0.8756340772729538;   C19 = -2.079022768390933; C20 = 1.596435439942262
    C21 = 0.1338002171109174;   C22 = 1.242891021876471
    A = 0.014289763856964; B = 0.057000649899720
    SaPos = Sa < 0.0 ? 0.0 : Sa                    # Kokkos::max(Sa, 0)
    Sar = SaPos * 1.0e-2
    X   = sqrt(Sar)
    Pr  = PDb * 1.0e-4
    CtFreez = C0 + Sar * (C1 + X * (C2 + X * (C3 + X * (C4 + X * (C5 + C6 * X))))) +
              Pr * (C7 + Pr * (C8 + C9 * Pr)) +
              Sar * Pr * (C10 + Pr * (C12 + Pr * (C15 + C21 * Sar)) +
                          Sar * (C13 + C17 * Pr + C19 * Sar) +
                          X * (C11 + Pr * (C14 + C18 * Pr) + Sar * (C16 + C20 * Pr + C22 * Sar)))
    CtFreez = CtFreez - SaturationFract * (1e-3) * (2.4 - A * SaPos) * (1.0 + B * (1.0 - SaPos / Sso))
    return CtFreez
end
@inline function ct_freezing(::Val{1}, Sa, PDb, SaturationFract)
    SaPos = Sa < 0.0 ? 0.0 : Sa
    return -0.054 * SaPos / Psu2Gpkg
end
@inline ct_freezing(::Val{3}, Sa, PDb, SaturationFract) = -1.9

@noinline _ice_divisor(useIce, sifw) = ifelse(useIce, sifw, 1.0)

"""
SurfaceFlux.h `sfcSeaIceLiqEnthalpy` (W m-2, Omega develop): enthalpy of the
sea-ice meltwater at its freezing CT; the meltwater salinity is
`SeaIceSaltFlux/SeaIceFreshWaterFlux` when both are positive and it is below
`SaTop` (Omega PR #773 guard), else `SaTop`. `PTopDb` is the top-layer pressure
in dbar (`P*Pa2Db`; Omega's `calcCtFreezing(P [Pa])` forms the same
`P*Pa2Db*1e-4`).
"""
@inline function sfc_sea_ice_liq_enthalpy(F, c, SaTop, PTopDb, code)
    sifw = F[IFX_SIFW, c]
    sisalt = F[IFX_SISALT, c]
    # The quotient is formed with a guarded divisor, computed in a separate
    # (non-inlined) function so that the compiler cannot specialize it inside
    # the branch: otherwise the 0/0 of the unused branch is evaluated
    # speculatively and its reverse-mode adjoint is NaN. Values are unchanged.
    useIce = sifw > 0.0 && sisalt > 0.0 && sisalt * Salt2PPt < SaTop * sifw
    q = sisalt / _ice_divisor(useIce, sifw)
    SaSeaIce = ifelse(useIce, q * Salt2PPt, SaTop)
    return sifw * Cp0Sw * ct_freezing(code, SaSeaIce, PTopDb, 0.0)
end

"""
SurfaceFlux.h `sfcHeatFluxWithoutMassEnthalpy` (W m-2): the surface heat flux
that drives the KPP buoyancy forcing.
"""
@inline function sfc_heat_flux_without_mass_enthalpy(F, c, SaTop, PTopDb, code)
    liq = sfc_sea_ice_liq_enthalpy(F, c, SaTop, PTopDb, code)
    return F[IFX_LWUP, c] + F[IFX_LWDOWN, c] + F[IFX_SW, c] + F[IFX_SENSIBLE, c] +
           F[IFX_SIHEAT, c] - liq + F[IFX_LATENT, c] +
           (F[IFX_SNOW, c] + F[IFX_ICERUNOFF, c]) * -LatIce
end

"""
SurfaceFlux.h `sfcShortWaveTransmission` (Omega develop): fraction of the
surface shortwave flux below `Depth` (three-band exponential profile).
"""
@inline sfc_shortwave_transmission(Depth, NearIrFraction, NearIrCoeff, RedFraction, Kr,
                                   BlueFraction, Kb) =
    NearIrFraction * exp(-NearIrCoeff * Depth) + RedFraction * exp(-Kr * Depth) +
    BlueFraction * exp(-Kb * Depth)

"""
SurfaceFlux.h `sfcShortWaveTransmissionBelowDepth` (Omega develop, PR #747):
the transmission below `SurfaceBuoyancyDepth`, 0 in columns not deeper than it.
"""
@inline sfc_shortwave_transmission_below_depth(SBD, ColumnDepth, NearIrFraction, NearIrCoeff,
                                               RedFraction, Kr, BlueFraction, Kb) =
    ColumnDepth <= SBD ? 0.0 :
    sfc_shortwave_transmission(SBD, NearIrFraction, NearIrCoeff, RedFraction, Kr,
                               BlueFraction, Kb)

# ---------------------------------------------------------------------------
# SfcThicknessForcingOnCell
# ---------------------------------------------------------------------------
@kernel function sfc_thickness_kernel!(tend, F, minLC, maxLC)
    c = @index(Global, Linear)
    @inbounds begin
        kt = minLC[c]
        if kt <= maxLC[c]
            fw = sfc_fresh_water_flux(F, c)
            tend[kt, c] += (fw + F[IFX_SISALT, c]) / RhoSw
        end
    end
end

"`tend[ktop, c] += (FreshWaterFlux + SeaIceSaltFlux) / RhoSw` (pseudo-thickness tendency)."
function sfc_thickness_forcing!(tend, F, minLC, maxLC; nthreads=NTHREADS)
    sfc_thickness_kernel!(KA.get_backend(tend), nthreads)(tend, F, minLC, maxLC,
                                                         ndrange=size(tend, 2))
    return tend
end

# ---------------------------------------------------------------------------
# SfcTracerForcingOnCell
# ---------------------------------------------------------------------------
@kernel function sfc_tracer_kernel!(tend, sfcTrFlux, tr, F, minLC,
                                    maxLC, pMid, ::Val{IT}, ::Val{IS}, ::Val{Teos},
                                    ::Val{SW}, code) where {IT, IS, Teos, SW}
    c = @index(Global, Linear)
    @inbounds begin
        kt = minLC[c]
        if kt <= maxLC[c]
            if IT > 0
                CtTop = tr[IT, kt, c]
                PotEnthalpyIce = -LatIce
                CtLim = Teos ? Ct0Fw : 0.0
                # Kokkos::max(CtLim, CtTop) = CtLim < CtTop ? CtTop : CtLim
                PotEnthalpyFwIn  = Cp0Sw * (CtLim < CtTop ? CtTop : CtLim)
                PotEnthalpyFwOut = Cp0Sw * CtTop
                swf = SW ? F[IFX_SW, c] : 0.0
                HeatFlux = F[IFX_LWUP, c] + F[IFX_LWDOWN, c] + swf + F[IFX_SENSIBLE, c] +
                           F[IFX_SIHEAT, c] +
                           (F[IFX_RAIN, c] + F[IFX_RIVER, c]) * PotEnthalpyFwIn +
                           F[IFX_LATENT, c] + F[IFX_EVAP, c] * PotEnthalpyFwOut +
                           (F[IFX_SNOW, c] + F[IFX_ICERUNOFF, c]) * PotEnthalpyIce
                TempFlux = HeatFlux * HFluxFac
                tend[IT, kt, c] += TempFlux
                # Omega develop (#704, #734): SurfaceTracerFlux (the KPP non-local
                # flux) is the direct heat flux without the CT-neutral mass-flux
                # enthalpy (ExtraEnergy) and without the sea-ice meltwater enthalpy.
                # River runoff is not spread (RiverRunoffFrac = 1), so the spread
                # enthalpy is River * 0 * PotEnthalpyFwIn, kept for Omega's sum order.
                ExtraEnergy = (F[IFX_RAIN, c] + F[IFX_RIVER, c]) * PotEnthalpyFwIn +
                              F[IFX_EVAP, c] * PotEnthalpyFwOut +
                              (F[IFX_SNOW, c] + F[IFX_ICERUNOFF, c]) * (PotEnthalpyIce + LatIce)
                SaTopForIce = IS > 0 ? tr[IS, kt, c] : 0.0
                SeaIceLiq = sfc_sea_ice_liq_enthalpy(F, c, SaTopForIce, pMid[kt, c] * Pa2Db, code)
                SpreadRunoff = F[IFX_RIVER, c] * (1.0 - 1.0) * PotEnthalpyFwIn
                sfcTrFlux[IT, c] = (HeatFlux + SpreadRunoff - ExtraEnergy - SeaIceLiq) * HFluxFac
            end
            if IS > 0
                SaltFlux = F[IFX_SISALT, c] * SFluxFac
                tend[IS, kt, c] += SaltFlux
                # Omega develop (#704): the fresh-water dilution of the top salinity
                FreshWaterFlux = sfc_fresh_water_flux(F, c)
                SaTop = tr[IS, kt, c]
                sfcTrFlux[IS, c] = SaltFlux - FreshWaterFlux * SaTop / RhoSw
            end
        end
    end
end

"""
    sfc_tracer_forcing!(tend, sfcTrFlux, tracers, F, minLC, maxLC; iTemp, iSalt,
                        teos10, include_shortwave)

SfcTracerForcingOnCell on the top layer of every cell; also sets
`sfcTrFlux[iTemp|iSalt, c]` (Omega `SurfaceTracerFluxCell`). `include_shortwave`
is false when the penetrating-shortwave term distributes the shortwave flux.
"""
function sfc_tracer_forcing!(tend, sfcTrFlux, tr, F, minLC, maxLC; iTemp::Int, iSalt::Int,
                             teos10::Bool, include_shortwave::Bool, pMid=nothing,
                             code=Val(teos10 ? 2 : 1), nthreads=NTHREADS)
    # pMid (top-layer pressure, Pa) enters only the sea-ice meltwater enthalpy of
    # SurfaceTracerFlux; without it (unit tests) the pressure is taken as 0
    pm = pMid === nothing ? KA.zeros(KA.get_backend(tend), Float64, size(tend, 2), size(tend, 3)) :
         pMid
    sfc_tracer_kernel!(KA.get_backend(tend), nthreads)(tend, sfcTrFlux, tr, F, minLC, maxLC, pm,
                                                       Val(iTemp), Val(iSalt), Val(teos10),
                                                       Val(include_shortwave), code,
                                                       ndrange=size(tend, 3))
    return tend
end

# ---------------------------------------------------------------------------
# PenetratingShortwaveOnCell
# ---------------------------------------------------------------------------
@inline function sw_flux_at(F, c, zInt, k, Zs, kr, kb, P)
    Depth = abs(zInt[k, c] - Zs)
    return F[IFX_SW, c] * (P[1] * exp(-P[2] * Depth) + P[3] * exp(-kr * Depth) +
                           P[4] * exp(-kb * Depth))
end

# one thread per (layer, cell): the flux at the layer top is recomputed (same
# expression as the bottom flux of the layer above, so the same bits)
@kernel function penetrating_sw_kernel!(tend, zInt, F, kRed,
                                        kBlue, P, minLC, maxLC, sfcTrFlux,
                                        ::Val{IT}, ::Val{N}, ::Val{KF}) where {IT, N, KF}
    k, c = @index(Global, NTuple)
    @inbounds begin
        kt = minLC[c]; kb = maxLC[c]
        if kt <= kb && k >= kt && k <= kb
            Kr = kRed[c]; Kb = kBlue[c]
            Zs = zInt[kt, c]
            # FluxAtInterface(KTop) = SurfaceFlux
            ftop = k == kt ? F[IFX_SW, c] : sw_flux_at(F, c, zInt, k, Zs, Kr, Kb, P)
            # FluxAtInterface(KBot + 1) = 0
            fbot = k == kb ? 0.0 : sw_flux_at(F, c, zInt, k + 1, Zs, Kr, Kb, P)
            tend[IT, k, c] += (ftop - fbot) * HFluxFac
            if KF && k == kt
                # Omega develop (#704, #747): the shortwave absorbed above
                # SurfaceBuoyancyDepth (P[5]) joins the KPP non-local temperature flux
                # (one thread per cell: the top layer's)
                ColumnDepth = abs(zInt[kb+1, c] - Zs)
                Transmission = sfc_shortwave_transmission_below_depth(P[5], ColumnDepth, P[1], P[2],
                                                                      P[3], Kr, P[4], Kb)
                sfcTrFlux[IT, c] += F[IFX_SW, c] * (1.0 - Transmission) * HFluxFac
            end
        end
    end
end

"""
    penetrating_shortwave!(tend, zInt, F, kRed, kBlue, params, minLC, maxLC; iTemp)

PenetratingShortwaveOnCell: the shortwave flux crossing interface `k` is
`SW * (NearIrFraction e^{-NearIrCoeff d} + RedFraction e^{-Kr d} + BlueFraction e^{-Kb d})`
with `d = |z_k - z_top|` (full flux at the surface, none below the bottom);
its divergence heats each layer. `params = [NearIrFraction, NearIrCoeff,
RedFraction, BlueFraction]` (device vector); `kRed`, `kBlue` are the per-cell
extinction coefficients (`ExtinctionCoeffRedCell`, `ExtinctionCoeffBlueCell`).
"""
function penetrating_shortwave!(tend, zInt, F, kRed, kBlue, P, minLC, maxLC; iTemp::Int,
                                sfcTrFlux=nothing, nthreads=NTHREADS)
    N = size(tend, 2)
    penetrating_sw_kernel!(KA.get_backend(tend), column_wg(N))(tend, zInt, F, kRed, kBlue, P,
                                                               minLC, maxLC, sfcTrFlux, Val(iTemp),
                                                               Val(N), Val(sfcTrFlux !== nothing),
                                                               ndrange=(N, size(tend, 3)))
    return tend
end

end # module OmegaSfcForcing
