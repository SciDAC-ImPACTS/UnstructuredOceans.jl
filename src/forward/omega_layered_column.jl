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
# Order of the tracer tendency terms (Tendencies::computeTracerTendenciesOnly,
# Omega develop 0e560b5d30): horizontal advection, vertical advection, surface
# restoring, surface tracer forcing (fills SurfaceTracerFlux), penetrating
# shortwave (adds the shortwave absorbed above SurfaceBuoyancyDepth to
# SurfaceTracerFlux when KPP is on), KPP non-local flux.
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
function layered_column_physics(O, T, names, nT, vmix, unsupported; hist_contents=String[])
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
          BlueFraction=_cfg_float(get(PS, "BlueFraction", 0.21)),
          SurfaceBuoyancyDepth=_cfg_float(get(get(get(O, "VertMix", Dict()), "KPP", Dict()),
                                              "SurfaceBuoyancyDepth", 1.0)))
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
    # Omega develop (#718): UseLangmuirTurbulence defaults to false
    langmuir = kpp && on("UseLangmuirTurbulence", KP; default=false)
    # Omega develop (#747): shortwave absorbed above this depth (m) enters B0 and
    # the non-local temperature flux (with PenetratingShortwaveTendency on)
    sbd = _cfg_float(get(KP, "SurfaceBuoyancyDepth", 1.0))
    check(kpp && !(sbd >= 0.0), "VertMix.KPP.SurfaceBuoyancyDepth < 0 (Omega aborts)")
    # Omega develop (#734): river runoff spread over depth is not ported
    RR = get(T, "RiverRunoffVerticalSpreading", Dict())
    check(on("Enable", RR), "Tendencies.RiverRunoffVerticalSpreading.Enable")
    check(kppNonLocal && nT > 2,
          "KPP non-local flux of tracers other than Temperature/Salinity (SurfaceTracerFlux from forcing)")
    kppP = (CriticalRi=_cfg_float(get(KP, "CriticalBulkRichardsonNumber", 0.25)),
            SurfaceLayerExtent=_cfg_float(get(KP, "SurfaceLayerExtent", 0.1)),
            IceFracThreshLangmuir=_cfg_float(get(KP, "IceFractionThresholdForLangmuir", 0.05)),
            IceFracThreshMinOSBL=_cfg_float(get(KP, "IceFractionThresholdForMinimumOSBL", 0.15)),
            MinOSBLUnderSeaIce=_cfg_float(get(KP, "MinimumOSBLUnderSeaIce", 5.0)))

    kppTieTol = _cfg_float(get(KP, "OSBLIndexTieTolerance", 0.0))
    kppTopFix = Int(get(KP, "TopBuoyancyJumpFix", 0))
    check(!(kppTieTol >= 0.0), "VertMix.KPP.OSBLIndexTieTolerance < 0")
    check(!(kppTopFix in (0, 1, 2)), "VertMix.KPP.TopBuoyancyJumpFix not in (0, 1, 2)")

    # submesoscale eddies (mixed-layer eddy) parameterization
    SM = get(O, "Submeso", Dict())
    submeso = on("Enable", SM)
    sm = (Tau=_cfg_float(get(SM, "Tau", 172800.0)), Ce=_cfg_float(get(SM, "Ce", 0.08)),
          LfMin=_cfg_float(get(SM, "LfMin", 1.0e3)), DsMax=_cfg_float(get(SM, "DsMax", 100.0e3)))

    opts = (sfcThick=sfcThick, sfcTracer=sfcTracer, penSW=penSW,
            # Forcing::readConfigOptions: TracerForcingFieldsEnabled
            trForcing=sfcThick || sfcTracer || penSW,
            kpp=kpp, kppNonLocal=kppNonLocal, kppTracerForcing=sfcTracer || nonLocalOn,
            # KPPMix::Enabled (VertMix.KPP.Enable): the penetrating shortwave adds to
            # SurfaceTracerFlux whenever the surface tracer forcing and KPP are on
            kppSwFlux=sfcTracer && on("Enable", KP; default=true),
            kppMatch=match == "MatchBoth", kppLangmuir=langmuir,
            kppSmooth=on("UseOSBLSmoothing", KP; default=true),
            kppEnhanced=on("UseEnhancedDiffusion", KP; default=true),
            kppFullRi=on("DebugDiagnostics", KP),
            # not in Omega e17561c, off by default (see OmegaKPP.kpp_update!):
            # OSBL index tie tolerance in m (Omega issue draft 01) and top-level
            # buoyancy jump exactly 0 (draft 03; 0 off, 1 or 2)
            kppTieTol=kppTieTol, kppTopFix=kppTopFix,
            # the mixed-layer depth (MixedLayerAuxVars) is computed for the
            # submeso parameterization or when the History stream writes it
            submeso=submeso, mld=submeso || ("DenMixLayerDepth" in hist_contents),
            # VertAdv's VerticalPseudoVelocity (no ALE term) for the output streams
            vpv="VerticalPseudoVelocity" in hist_contents)
    return opts, (sw=sw, kpp=kppP, submeso=sm)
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
                               BlueFraction=0.21, SurfaceBuoyancyDepth=1.0) : params.sw
    col = (sflux=dev(sflux), sfcTrFlux=z(max(nTracers, 1), nC), kRed=dev(kRed), kBlue=dev(kBlue),
           swParams=dev([sw.NearIrFraction, sw.NearIrCoeff, sw.RedFraction, sw.BlueFraction,
                         sw.SurfaceBuoyancyDepth]))
    if get(o, :mld, false)
        refP = fill(OmegaSubmeso.ReferencePressureVal, N, nC)
        col = merge(col, (mlIdx=dev(zeros(Int32, nC)), mlDepth=z(nC), svDispML=z(N, nC),
                          refPML=dev(refP)))
    end
    get(o, :vpv, false) && (col = merge(col, (vpv=z(N + 1, nC),)))
    if get(o, :submeso, false)
        sm = params.submeso
        ts = OmegaSubmeso.submeso_time_scale(HM.Edges.fᵉ, sm.Tau)
        col = merge(col, (gbI=z(N + 1, nE), eddyVel=z(N, nE), smTimeScale=dev(ts),
                          smParams=dev([sm.Ce, sm.LfMin, sm.DsMax])))
    end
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
    if KA.isgpu(backend)
        # per-edge OSBL shear terms (OmegaKPP.osbl_edge_term_kernel!: GPU adjoint compile time)
        ME = size(HM.PrimaryCells.edgesOnCell, 1)
        kpp = merge(kpp, (edgeTerms=z(2ME, N, nC),))
    end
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
                                include_shortwave=!o.penSW, pMid=a.pMid,
                                code=OmegaEos.eos_code(L.eos), nthreads)
    end
    # Omega develop: penetrating shortwave before the KPP non-local flux
    if get(o, :penSW, false)
        OSF.penetrating_shortwave!(tend, a.zInt, a.sflux, a.kRed, a.kBlue, a.swParams, a.minLC,
                                   a.maxLC; iTemp=o.iTemp,
                                   sfcTrFlux=get(o, :kppSwFlux, false) ? a.sfcTrFlux : nothing,
                                   nthreads)
    end
    if get(o, :kppNonLocal, false)
        OmegaKPP.kpp_nonlocal_tendency!(tend, a.sfcTrFlux, a.kpp.nonLocal, a.minLC, a.maxLC;
                                        nthreads)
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
                         MeshArrays((C.nEdgesOnCell, C.edgesOnCell, C.cellsOnCell, C.areaCell, E.dcEdge,
                          E.dvEdge)),
                         a.minLC, a.maxLC, a.minLEB, a.maxLET, K.P, K.intDiff, K.intVisc;
                         use_tracer_forcing=o.kppTracerForcing, langmuir=o.kppLangmuir,
                         smoothing=o.kppSmooth, enhanced=o.kppEnhanced, match_both=o.kppMatch,
                         full_ri_profile=o.kppFullRi, tie_tol=get(o, :kppTieTol, 0.0),
                         top_fix=get(o, :kppTopFix, 0), pen_sw=get(o, :penSW, false),
                         kRed=a.kRed, kBlue=a.kBlue, swP=a.swParams, nthreads)
    return nothing
end

"VertMix::computeVertMix with the KPP merge (KPP on) or without it."
function layered_vert_mix_coeffs!(L::OmegaLayered, u, Mesh; nthreads=DEFAULT_NTHREADS)
    o = layered_options(L); a = L.a
    C = Mesh.HorzMesh.PrimaryCells; E = Mesh.HorzMesh.Edges
    mesh = MeshArrays((C.nEdgesOnCell, C.edgesOnCell, C.cellsOnCell, E.dcEdge, E.dvEdge))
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

# ---------------------------------------------------------------------------
# Mixed-layer depth and submesoscale eddies
# ---------------------------------------------------------------------------
"MixedLayerAuxVars::computeVarsOnCell, at the end of computeMomVertAux."
function layered_mixed_layer!(L::OmegaLayered, Ct, Sa; nthreads=DEFAULT_NTHREADS)
    o = layered_options(L)
    get(o, :mld, false) || return nothing
    a = L.a
    OmegaEos.compute_specvol!(a.svDispML, L.eos, Ct, Sa, a.refPML, a.minLC, a.maxLC; nthreads)
    OmegaSubmeso.mixed_layer_depth!(a.mlIdx, a.mlDepth, a.svDispML, a.zInt, a.zMid, a.minLC,
                                    a.maxLC; nthreads)
    return nothing
end

"SubmesoEddies::computeBuoyGrad + computeEddyVelocity (in computeTransportVelocity)."
function layered_eddy_velocity!(L::OmegaLayered, Mesh; nthreads=DEFAULT_NTHREADS)
    o = layered_options(L)
    get(o, :submeso, false) || return nothing
    a = L.a; E = Mesh.HorzMesh.Edges
    OmegaSubmeso.submeso_buoyancy_gradient!(a.gbI, a.sv, a.meanHEdge, a.zMid, a.bvf,
                                            E.cellsOnEdge, E.dcEdge, a.minLEB, a.maxLET; nthreads)
    OmegaSubmeso.submeso_eddy_velocity!(a.eddyVel, a.mlDepth, a.mlIdx, a.bvf, a.meanHEdge, a.gbI,
                                        a.smTimeScale, a.zInt, E.cellsOnEdge, E.dcEdge, a.minLC,
                                        a.minLEB, a.maxLET, a.smParams; nthreads)
    return nothing
end

# one thread per (level, edge)
@kernel function ol_add_eddy!(transVel, ev, minLEB, maxLET, ::Val{N}) where {N}
    k, e = @index(Global, NTuple)
    @inbounds if k >= minLEB[e] && k <= maxLET[e]
        transVel[k, e] += ev[k, e]
    end
end

"NormalTransportVelocity += EddyVelocity on the active edge layers."
function layered_add_eddy_velocity!(L::OmegaLayered, Mesh; nthreads=DEFAULT_NTHREADS)
    o = layered_options(L)
    get(o, :submeso, false) || return nothing
    a = L.a
    layered_eddy_velocity!(L, Mesh; nthreads)
    N = size(a.transVel, 1)
    ol_add_eddy!(KA.get_backend(a.transVel), column_wg(N))(a.transVel, a.eddyVel, a.minLEB,
                                                           a.maxLET, Val(N),
                                                           ndrange=size(a.transVel))
    return nothing
end

# ---------------------------------------------------------------------------
# prepareNextStep (computeAll) parts of the column physics
# ---------------------------------------------------------------------------
"""
    omega_output_contents(O) -> Vector{String}

Contents of every Omega output stream (History and the other `Mode: write`
streams except restarts), for the diagnostics that only exist to be written.
"""
function omega_output_contents(O)
    out = String[]
    for (name, st) in get(O, "IOStreams", Dict())
        (st isa AbstractDict && lowercase(string(get(st, "Mode", ""))) == "write") || continue
        startswith(string(name), "Restart") && continue
        append!(out, string.(get(st, "Contents", Any[])))
    end
    return unique(out)
end

"""
    layered_column_prepare!(L, Prog, Mesh, dt)

The column-physics parts of TimeStepper::prepareNextStep: the submesoscale
eddy velocity of computeAll's transport velocity, VertAdv's
VerticalPseudoVelocity (written by the output streams) and the KPP fields
(TimeStepper::updateKPPFields).
"""
function layered_column_prepare!(L::OmegaLayered, Prog, Mesh, dt; nthreads=DEFAULT_NTHREADS)
    o = layered_options(L); a = L.a
    layered_eddy_velocity!(L, Mesh; nthreads)
    if get(o, :vpv, false)
        C = Mesh.HorzMesh.PrimaryCells; E = Mesh.HorzMesh.Edges
        VN, VME, _ = _val_sizes(Mesh)
        h = Prog.layerThickness[end]
        # the pseudo-velocity of the flux divergence alone: target = h, so the
        # ALE term is zero
        ol_vert_pseudo_velocity!(KA.get_backend(a.vpv), a.vpv, Prog.normalVelocity[end],
                                 a.fluxHEdge, h, h, C.nEdgesOnCell, C.edgesOnCell,
                                 C.edgeSignOnCell, E.dvEdge, C.areaCell, a.maxLET, a.minLC,
                                 a.maxLC, dt, Val(1.0), VN, VME)
    end
    layered_kpp_update!(L, Prog, Mesh; nthreads)
    return nothing
end
