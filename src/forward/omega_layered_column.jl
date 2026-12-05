# ---------------------------------------------------------------------------
# Omega multilayer dynamics, Milestone 4 column physics: surface thickness and
# tracer forcing, penetrating shortwave radiation and KPP, hooked into the
# split-explicit stepper of forward/omega_layered.jl.
# ---------------------------------------------------------------------------
#
# Ported from Omega e17561c (components/omega/src):
#   ocn/Forcing.cpp, forcingVars/{TracerForcingVars,ShortwavePenForcingVars}.cpp
#                                    forcing fields, read once at startup
#   ocn/Tendencies.cpp               where each term enters the tendencies
#   timeStepping/TimeStepper.cpp     updateKPPFields (end of prepareNextStep)
#   ocn/VertMix.cpp                  KPP merge in computeVertMix
# The kernels are in ocn/OmegaSfcForcing.jl and ocn/OmegaKPP.jl.
#
# Order of the tracer tendency terms (Tendencies::computeTracerTendenciesOnly):
# horizontal advection, vertical advection, surface restoring, surface tracer
# forcing (fills SurfaceTracerFlux), KPP non-local flux, penetrating shortwave.
# The thickness tendency adds the surface freshwater flux after the vertical
# advection.

const OSF = OmegaSfcForcing

# ---------------------------------------------------------------------------
# Options
# ---------------------------------------------------------------------------
"""
    layered_column_physics(O, T, names, nT, vmix, unsupported) -> (opts, params)

Omega switches of the column forcing and KPP (`O` the Omega config, `T` its
`Tendencies` group, `vmix = (vel, tracer)` vertical-mixing switches). Options
that are not ported are pushed onto `unsupported`. `opts` (compile-time) is
merged into the [`OmegaLayered`](@ref) options, `params` (numbers that become
device arrays) is passed to its constructor.
"""
function layered_column_physics(O, T, names, nT, vmix, unsupported)
    on(key, d=T; default=false) = Bool(get(d, key, default))
    check(cond, what) = cond && push!(unsupported, what)
    velVMix, trVMix = vmix
    sfcThick = on("SfcThicknessForcingTendencyEnable")
    sfcTracer = on("SfcTracerForcingTendencyEnable")
    PS = get(T, "PenetratingShortwaveTendency", Dict())
    penSW = on("Enable", PS)
    sw = (NearIrFraction=_cfg_float(get(PS, "NearIrFraction", 0.58)),
          NearIrCoeff=_cfg_float(get(PS, "NearIrCoeff", 2.86)),
          RedFraction=_cfg_float(get(PS, "RedFraction", 0.21)),
          BlueFraction=_cfg_float(get(PS, "BlueFraction", 0.21)))
    check(abs(sw.NearIrFraction + sw.RedFraction + sw.BlueFraction - 1.0) > 1.0e-5,
          "PenetratingShortwaveTendency fractions do not sum to 1 (Omega aborts)")
    check(penSW && !sfcTracer,
          "PenetratingShortwaveTendency without SfcTracerForcingTendencyEnable (Omega aborts)")

    VMx = get(O, "VertMix", Dict())
    KP = get(VMx, "KPP", Dict())
    # KPPMix fields are only computed when some vertical mixing is on
    kpp = on("Enable", KP; default=true) && (velVMix || trVMix)
    nonLocalOn = (velVMix || trVMix) && on("KPPNonLocalTracerFluxTendencyEnable")
    kppNonLocal = kpp && trVMix && nonLocalOn && sfcTracer
    match = string(get(KP, "MatchTechnique", "SimpleShapes"))
    check(kpp && !(match in ("SimpleShapes", "MatchBoth")),
          "VertMix.KPP.MatchTechnique = $match (Omega aborts)")
    langmuir = kpp && on("UseLangmuirTurbulence", KP; default=true)
    check(kppNonLocal && nT > 2,
          "KPP non-local flux of tracers other than Temperature/Salinity (SurfaceTracerFlux from forcing)")
    kppP = (CriticalRi=_cfg_float(get(KP, "CriticalBulkRichardsonNumber", 0.25)),
            SurfaceLayerExtent=_cfg_float(get(KP, "SurfaceLayerExtent", 0.1)),
            IceFracThreshLangmuir=_cfg_float(get(KP, "IceFractionThresholdForLangmuir", 0.05)),
            IceFracThreshMinOSBL=_cfg_float(get(KP, "IceFractionThresholdForMinimumOSBL", 0.15)),
            MinOSBLUnderSeaIce=_cfg_float(get(KP, "MinimumOSBLUnderSeaIce", 5.0)))

    opts = (sfcThick=sfcThick, sfcTracer=sfcTracer, penSW=penSW,
            # Forcing::readConfigOptions: TracerForcingFieldsEnabled
            trForcing=sfcThick || sfcTracer || penSW,
            kpp=kpp, kppNonLocal=kppNonLocal, kppTracerForcing=sfcTracer || nonLocalOn,
            kppMatch=match == "MatchBoth", kppLangmuir=langmuir,
            kppSmooth=on("UseOSBLSmoothing", KP; default=true),
            kppEnhanced=on("UseEnhancedDiffusion", KP; default=true),
            kppFullRi=on("DebugDiagnostics", KP))
    return opts, (sw=sw, kpp=kppP)
end

# ---------------------------------------------------------------------------
# Arrays and startup reads (Forcing::readStreamIntoArrays)
# ---------------------------------------------------------------------------
function _read_cell_field(fp, names, nC)
    for n in names
        v = _read_host(fp, n, 1)
        v === nothing || return Float64.(v)
    end
    return zeros(nC)
end

"""
    layered_column_arrays(Config, Mesh, o, params, nTracers, backend) -> NamedTuple

The column-physics arrays merged into the [`OmegaLayered`](@ref) state: the
surface flux matrix `sflux (13, nCells)` (zero unless the tracer forcing fields
are enabled), `sfcTrFlux (nTracers, nCells)` (Omega `SurfaceTracerFluxCell`),
the shortwave extinction coefficients and band parameters, and the KPP state
`kpp` (with the forcing it reads: cell surface stress, ice fraction, 10 m wind).
"""
function layered_column_arrays(Config, Mesh, o, params, nTracers, backend)
    HM = Mesh.HorzMesh; VM = Mesh.VertMesh
    N = VM.nVertLevels; nC = HM.PrimaryCells.nCells; nE = HM.Edges.nEdges
    z(d...) = KA.zeros(backend, Float64, d...)
    dev(x) = Adapt.adapt(backend, x)
    O = Config.namelist.dict["omega"]
    fs = config_has(Config.streams, "forcing") ?
         config_get(config_get(Config.streams, "forcing"), "filename_template") : nothing
    sflux = zeros(OSF.NSFLUX, nC)
    if get(o, :trForcing, false) && fs !== nothing
        for (i, n) in enumerate(OSF.SFLUX_NAMES)
            sflux[i, :] .= _read_cell_field(fs, (n,), nC)
        end
    end
    kRed = zeros(nC); kBlue = zeros(nC)
    if get(o, :penSW, false)
        sws = get(get(O, "IOStreams", Dict()), "ShortwaveExtinctionIn", Dict())
        swf = get(sws, "Filename", "shortwave_extinction_coeffs.nc")
        kRed .= _read_cell_field(swf, ("ExtinctionCoeffRedCell",), nC)
        kBlue .= _read_cell_field(swf, ("ExtinctionCoeffBlueCell",), nC)
    end
    sw = params === nothing ? (NearIrFraction=0.58, NearIrCoeff=2.86, RedFraction=0.21,
                               BlueFraction=0.21) : params.sw
    col = (sflux=dev(sflux), sfcTrFlux=z(max(nTracers, 1), nC), kRed=dev(kRed), kBlue=dev(kBlue),
           swParams=dev([sw.NearIrFraction, sw.NearIrCoeff, sw.RedFraction, sw.BlueFraction]))
    get(o, :kpp, false) || return col
    # KPP: cell surface stress (only read with SfcStressForcingTendencyEnable),
    # ice fraction (KPP on), 10 m wind (Langmuir on)
    stressZ = zeros(nC); stressM = zeros(nC)
    if o.sfcStress && fs !== nothing
        stressZ .= _read_cell_field(fs, ("SfcStressZonal", "windStressZonal"), nC)
        stressM .= _read_cell_field(fs, ("SfcStressMeridional", "windStressMeridional"), nC)
    end
    ice = fs === nothing ? zeros(nC) : _read_cell_field(fs, ("IceFraction", "iceFraction"), nC)
    wind = (o.kppLangmuir && fs !== nothing) ?
           _read_cell_field(fs, ("WindSpeed10m", "windSpeed10m"), nC) : zeros(nC)
    kp = params.kpp
    kpp = (osbl=z(nC), osblIdx=dev(zeros(Int32, nC)), diff=z(N + 1, nC), visc=z(N + 1, nC),
           nonLocal=z(N + 1, nC), riBulk=z(N + 1, nC), riShear=z(N + 1, nC), vt2=z(N + 1, nC),
           bJump=z(N + 1, nC), wTurb=z(N + 1, nC), rho=z(N, nC), uStar=z(nC), b0=z(nC),
           refP=z(N, nC), svDisp=z(N, nC), lfac=dev(ones(nC)), smooth=z(nC),
           iceFrac=dev(ice), wind=dev(wind), stressZ=dev(stressZ), stressM=dev(stressM),
           vt=z(N, nE), intDiff=z(N + 1, nC), intVisc=z(N + 1, nC),
           P=dev(OmegaKPP.kpp_params(; CriticalRi=kp.CriticalRi,
                                     SurfaceLayerExtent=kp.SurfaceLayerExtent,
                                     IceFracThreshLangmuir=kp.IceFracThreshLangmuir,
                                     IceFracThreshMinOSBL=kp.IceFracThreshMinOSBL,
                                     MinOSBLUnderSeaIce=kp.MinOSBLUnderSeaIce)))
    return merge(col, (kpp=kpp,))
end

# ---------------------------------------------------------------------------
# Tendency hooks
# ---------------------------------------------------------------------------
"SfcThicknessForcingOnCell, after the flux divergence and vertical advection."
function layered_sfc_thickness!(L::OmegaLayered, Tend, Mesh; nthreads=DEFAULT_NTHREADS)
    o = layered_options(L)
    get(o, :sfcThick, false) || return nothing
    a = L.a
    OSF.sfc_thickness_forcing!(Tend.tendLayerThickness, a.sflux, a.minLC, a.maxLC; nthreads)
    return nothing
end

"""
    layered_column_tracer_terms!(L, Tend, Prog, Mesh)

The tracer tendency terms after the surface restoring: surface tracer forcing
(and `SurfaceTracerFlux`), the KPP non-local flux and the penetrating shortwave
heating.
"""
function layered_column_tracer_terms!(L::OmegaLayered, Tend, Prog, Mesh;
                                      nthreads=DEFAULT_NTHREADS)
    o = layered_options(L)
    a = L.a
    tend = Tend.tendTracers
    if get(o, :sfcTracer, false)
        OSF.sfc_tracer_forcing!(tend, a.sfcTrFlux, Prog.tracers[end], a.sflux, a.minLC, a.maxLC;
                                iTemp=o.iTemp, iSalt=o.iSalt, teos10=o.eos === :teos10,
                                include_shortwave=!o.penSW, nthreads)
    end
    if get(o, :kppNonLocal, false)
        OmegaKPP.kpp_nonlocal_tendency!(tend, a.sfcTrFlux, a.kpp.nonLocal, a.minLC, a.maxLC;
                                        nthreads)
    end
    if get(o, :penSW, false)
        OSF.penetrating_shortwave!(tend, a.zInt, a.sflux, a.kRed, a.kBlue, a.swParams, a.minLC,
                                   a.maxLC; iTemp=o.iTemp, nthreads)
    end
    return nothing
end

# ---------------------------------------------------------------------------
# KPP
# ---------------------------------------------------------------------------
"""
    layered_kpp_update!(L, Prog, Mesh)

TimeStepper::updateKPPFields at the end of `prepareNextStep`, on the current
state and the auxiliary state just computed (specific volume, N², geometric
heights, `SshCell`).
"""
function layered_kpp_update!(L::OmegaLayered, Prog, Mesh; nthreads=DEFAULT_NTHREADS)
    o = layered_options(L)
    get(o, :kpp, false) || return nothing
    a = L.a; K = a.kpp
    C = Mesh.HorzMesh.PrimaryCells; E = Mesh.HorzMesh.Edges
    u = Prog.normalVelocity[end]; tr = Prog.tracers[end]
    OmegaVertMix.compute_tangential_velocity!(K.vt, u, E.nEdgesOnEdge, a.eoeT, a.woeT; nthreads)
    OmegaKPP.kpp_update!(K, L.eos, _tracer_view(tr, o.iTemp), _tracer_view(tr, o.iSalt), u, K.vt,
                         a.sflux, K.stressZ, K.stressM, a.pMid, a.sfcP, a.sv, a.bvf, a.zInt,
                         a.zMid, a.sshCell,
                         (C.nEdgesOnCell, C.edgesOnCell, C.cellsOnCell, C.areaCell, E.dcEdge,
                          E.dvEdge),
                         a.minLC, a.maxLC, a.minLEB, a.maxLET, K.P, K.intDiff, K.intVisc;
                         use_tracer_forcing=o.kppTracerForcing, langmuir=o.kppLangmuir,
                         smoothing=o.kppSmooth, enhanced=o.kppEnhanced, match_both=o.kppMatch,
                         full_ri_profile=o.kppFullRi, nthreads)
    return nothing
end

"VertMix::computeVertMix with the KPP merge (KPP on) or without it."
function layered_vert_mix_coeffs!(L::OmegaLayered, u, Mesh; nthreads=DEFAULT_NTHREADS)
    o = layered_options(L); a = L.a
    C = Mesh.HorzMesh.PrimaryCells; E = Mesh.HorzMesh.Edges
    mesh = (C.nEdgesOnCell, C.edgesOnCell, C.cellsOnCell, E.dcEdge, E.dvEdge)
    if get(o, :kpp, false)
        K = a.kpp
        OmegaKPP.compute_vert_mix_kpp!(a.vertDiff, a.vertVisc, a.ri, a.riSm, a.vmWork, u, a.vt,
                                       a.bvf, a.zMid, mesh, a.minLC, a.maxLC, a.maxLET,
                                       a.vmixParams, K.diff, K.visc, K.osblIdx, K.intDiff,
                                       K.intVisc; shear=o.shear, convective=o.conv,
                                       ri_smooth_loops=o.riSmoothLoops, match_both=o.kppMatch,
                                       nthreads)
    else
        OmegaVertMix.compute_vert_mix!(a.vertDiff, a.vertVisc, a.ri, a.riSm, a.vmWork, u, a.vt,
                                       a.bvf, a.zMid, mesh, a.minLC, a.maxLC, a.maxLET,
                                       a.vmixParams; shear=o.shear, convective=o.conv,
                                       ri_smooth_loops=o.riSmoothLoops, nthreads)
    end
    return nothing
end

