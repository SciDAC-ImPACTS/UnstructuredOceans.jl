using .NormalVelocity: linearCoriolis, vectorInvariant, vectorInvariantSplit, WindForcing,
                                         ManufacturedSolutionForcing, Del2, Del4, noCoriolis,
                                         noPressureGradient
using .LayerThickness: ManufacturedThicknessForcing
using .TracerTendency: NoHorzTracerAdv, StdHorzTracerAdv, FCTHorzTracerAdv,
                       NoVertTracerAdv, StdVertTracerAdv, FCTVertTracerAdv

"""
    ocn_physics(Config, Mesh) -> NamedTuple

Choose the compile-time physics passed to [`ocn_timestep`](@ref) as keyword
arguments: `coriolis` (momentum advection/Coriolis scheme), `forcings` (momentum
source terms) and `thicknessForcings` (thickness source terms).

- MPAS-style configs keep the historical behaviour: linear Coriolis plus wind
  forcing (a no-op when wind stress is off).
- Omega configs (`omega.yml`) with more than one layer and the
  `SplitExplicitRK2` stepper run Omega's multilayer dynamics: the tuple is
  `(layered = OmegaLayered(...),)` (see [`ocn_physics_layered`](@ref)).
- Other Omega configs (`omega.yml`) follow Omega's `Tendencies` switches. A switch that
  would change the velocity, thickness or (transported) tracer solution but is not
  yet ported raises an error, so a run never silently differs from Omega's physics.

Keys beyond the four above are added only when they differ from the defaults, so
the tuple can be splatted into every stepper: `pressureGradient`
(`noPressureGradient` when `PressureGradTendencyEnable = false`), `thicknessFlux`
(`Val(false)` when `ThicknessFluxTendencyEnable = false`), and for the RK4 stepper
`tracerHorzAdv`/`tracerVertAdv` (tracer transport schemes) and
`prescribeVelocity` (`State.PrescribeVelocityType`).
"""
function ocn_physics(Config::GlobalConfig, Mesh)
    if !config_has(Config.namelist, "omega")
        return (coriolis=linearCoriolis, forcings=(WindForcing,), thicknessForcings=(),
                mixing=(Del2,))
    end
    O = Config.namelist.dict["omega"]
    T = get(O, "Tendencies", Dict{Any,Any}())
    on(key, d=T; default=false) = Bool(get(d, key, default))
    nLayers = Mesh.VertMesh.nVertLevels
    # multilayer split-explicit dynamics (Milestone 3, forward/omega_layered.jl)
    omega_layered_config(Config, nLayers) && return ocn_physics_layered(Config, Mesh)

    unsupported = String[]
    check(cond, what) = cond && push!(unsupported, what)

    stepper = lowercase(string(get(get(O, "TimeIntegration", Dict()), "TimeStepper", "")))
    skey = replace(stepper, "-" => "", "_" => "", " " => "")
    split_stepper = occursin("rk2", stepper)   # UnsplitRK2 / SplitExplicitRK2
    is_rk4 = skey in ("rungekutta4", "rk4")
    is_se = skey == "splitexplicitrk2"

    thickflux = on("ThicknessFluxTendencyEnable"; default=true)
    check(!thickflux && is_se, "ThicknessFluxTendencyEnable = false with SplitExplicitRK2")

    pv, ke = on("PVTendencyEnable"; default=true), on("KETendencyEnable"; default=true)
    coriolis = if pv && ke
        # Omega's (un)split RK2 steppers take the Coriolis term out of the PV flux
        split_stepper ? vectorInvariantSplit : vectorInvariant
    elseif !pv && !ke
        noCoriolis           # no momentum advection / Coriolis at all
    else
        push!(unsupported, "PVTendencyEnable=$pv / KETendencyEnable=$ke (only both on or both off is ported)")
        vectorInvariant
    end

    # pressure gradient: for one layer of constant density the general pressure
    # gradient reduces to g ∇η, which is what the model computes
    # split-explicit stepper (Omega SplitExplicitRK2Stepper / setModeSplit)
    if replace(stepper, "-" => "", "_" => "") == "splitexplicitrk2"
        check(on("SSHTendencyEnable"),
              "SSHTendencyEnable = true with SplitExplicitRK2 (Omega aborts: the " *
              "barotropic pressure anomaly gradient replaces it)")
        MS = get(get(O, "TimeIntegration", Dict()), "ModeSplitShare", Dict())
        btrts = string(get(MS, "BtrTimeStepper", "Predictor-Corrector"))
        check(btrts != "Predictor-Corrector", "BtrTimeStepper = $btrts (only Predictor-Corrector)")
        check(on("ReinitSplitVelocity", MS), "ModeSplitShare.ReinitSplitVelocity = true")
        fluxthick = string(get(get(O, "Advection", Dict()), "FluxThicknessType", "Center"))
        check(lowercase(fluxthick) != "center",
              "Advection.FluxThicknessType = $fluxthick with SplitExplicitRK2 (only Center)")
    end

    pgrad = on("PressureGradTendencyEnable"; default=true) || on("SSHTendencyEnable")
    check(!pgrad && is_se, "pressure gradient disabled with SplitExplicitRK2")
    eos = lowercase(string(get(get(O, "Eos", Dict()), "EosType", "teos10")))
    check(pgrad && (nLayers > 1 || eos != "constant"),
          "baroclinic pressure gradient (nVertLayers=$nLayers, EosType=$eos; M3)")

    drag = get(T, "BottomDragTendency", Dict())
    check(on("Enable", drag; default=true), "BottomDragTendency (bottom drag)")
    check(on("SfcThicknessForcingTendencyEnable"), "SfcThicknessForcingTendencyEnable")
    check(on("Enable", get(O, "RayleighDamping", Dict())), "RayleighDamping")
    check(on("Enable", get(O, "Submeso", Dict())), "Submeso")
    check((on("VelDiffTendencyEnable") || on("VelHyperDiffTendencyEnable")) &&
          on("MeshScalingEnable", get(O, "HorzMesh", Dict())),
          "HorzMesh.MeshScalingEnable with momentum del2/del4 (single-layer steppers)")
    if nLayers > 1
        check(on("VelocityVertAdvTendencyEnable"; default=true), "VelocityVertAdvTendencyEnable (M3)")
        check(on("ThicknessVertAdvTendencyEnable"; default=true), "ThicknessVertAdvTendencyEnable (M3)")
        check(on("VelVertMixTendencyEnable"; default=true), "VelVertMixTendencyEnable (M3)")
    end
    # prescribed state (Omega TimeStepper::prescribeState)
    St = get(O, "State", Dict())
    pvel = lowercase(string(get(St, "PrescribeVelocityType", "None")))
    pthk = lowercase(string(get(St, "PrescribeThicknessType", "None")))
    pvel in ("none", "init", "nondivergent", "divergent") ||
        push!(unsupported, "State.PrescribeVelocityType = $pvel")
    pthk in ("none", "init") || push!(unsupported, "State.PrescribeThicknessType = $pthk")
    # in RK4, "Init" re-copies the stage state onto itself (a no-op); the other
    # steppers apply it differently and are not ported
    check(pvel != "none" && !is_rk4, "PrescribeVelocityType = $pvel with stepper $stepper (RK4 only)")
    check(pthk != "none" && !is_rk4, "PrescribeThicknessType = $pthk with stepper $stepper (RK4 only)")
    prescribe = pvel == "nondivergent" ? PrescribeNonDivergent :
                pvel == "divergent" ? PrescribeDivergent :
                pvel == "init" ? PrescribeInit : PrescribeNone

    # tracer transport (M2): RK4 only
    nTr = length(tracer_names(Config))
    A = get(O, "Advection", Dict())
    horzOn = nTr > 0 && on("TracerHorzAdvTendencyEnable"; default=true)
    vertOn = nTr > 0 && nLayers > 1 && on("TracerVertAdvTendencyEnable"; default=true)
    tracerHorzAdv, tracerVertAdv = nothing, NoVertTracerAdv
    if horzOn || vertOn
        check(!is_rk4, "tracer transport with stepper $stepper (only RungeKutta4 is ported)")
        horder = Int(get(A, "HorzTracerFluxOrder", 3))
        hfct = on("HorzTracerFluxLimiterEnable", A; default=true)
        check(!(horder in (2, 3, 4)), "HorzTracerFluxOrder = $horder")
        check(horzOn && hfct && horder == 2,
              "HorzTracerFluxLimiterEnable with HorzTracerFluxOrder = 2 (Omega aborts)")
        tracerHorzAdv = !horzOn ? NoHorzTracerAdv : (hfct ? FCTHorzTracerAdv : StdHorzTracerAdv)
        if vertOn
            vorder = Int(get(A, "VerticalTracerFluxOrder", 3))
            check(!(vorder in (2, 3, 4)), "VerticalTracerFluxOrder = $vorder")
            tracerVertAdv = on("VerticalTracerFluxLimiterEnable", A; default=true) ?
                FCTVertTracerAdv{vorder} : StdVertTracerAdv{vorder}
        end
        check(on("TracerDiffTendencyEnable"), "TracerDiffTendencyEnable (tracer del2)")
        check(on("TracerHyperDiffTendencyEnable"), "TracerHyperDiffTendencyEnable (tracer del4)")
        check(on("SfcTracerForcingTendencyEnable"), "SfcTracerForcingTendencyEnable")
        check(on("SurfaceTracerRestoringEnable"), "SurfaceTracerRestoringEnable")
        check(on("FrazilTendencyEnable"), "FrazilTendencyEnable")
        check(on("Enable", get(T, "PenetratingShortwaveTendency", Dict())), "PenetratingShortwaveTendency")
        check(nLayers > 1 && on("TracerVertMixTendencyEnable"; default=true),
              "TracerVertMixTendencyEnable (M3)")
        check(lowercase(string(get(A, "FluxThicknessType", "Center"))) != "center",
              "Advection.FluxThicknessType = $(get(A, "FluxThicknessType", "")) (only Center)")
    elseif nTr > 0 && is_rk4
        # tracers present but not transported: Omega still renormalizes φ h / h^{n+1}
        tracerHorzAdv = NoHorzTracerAdv
    end

    custom = on("UseCustomTendency")
    check(custom && !on("ManufacturedSolutionTendency"), "UseCustomTendency without ManufacturedSolutionTendency")

    isempty(unsupported) || error("Omega options not yet supported by UnstructuredOceans.jl:\n  - " *
                                  join(unsupported, "\n  - "))

    forcings = Any[]
    on("SfcStressForcingTendencyEnable") && push!(forcings, WindForcing)
    thicknessForcings = Any[]
    if custom && on("ManufacturedSolutionTendency")
        push!(forcings, ManufacturedSolutionForcing)
        push!(thicknessForcings, ManufacturedThicknessForcing)
    end
    # Del2 is applied with ν₂ = 0 when VelDiffTendencyEnable is off (see init.jl)
    mixing = on("VelHyperDiffTendencyEnable") ? (Del2, Del4) : (Del2,)
    physics = (coriolis=coriolis, forcings=Tuple(forcings),
               thicknessForcings=Tuple(thicknessForcings), mixing=mixing)
    pgrad || (physics = merge(physics, (pressureGradient=noPressureGradient,)))
    thickflux || (physics = merge(physics, (thicknessFlux=Val(false),)))
    tracerHorzAdv === nothing ||
        (physics = merge(physics, (tracerHorzAdv=tracerHorzAdv, tracerVertAdv=tracerVertAdv)))
    # Advection.FCTDerivative (derivative rule of the FCT limiters; values unchanged): passed
    # only when not Stock
    fctDeriv = TracerTendency.fct_deriv_option(A)
    (fctDeriv === nothing || tracerHorzAdv === nothing) ||
        (physics = merge(physics, (fctDeriv=Val(fctDeriv),)))
    prescribe === PrescribeNone || (physics = merge(physics, (prescribeVelocity=prescribe,)))
    return physics
end

"""
    omega_transport_options(Config, nVertLevels) -> NamedTuple or nothing

What the tracer-transport mesh data ([`TransportVars`](@ref)) must be built with:
`(order, coef3rd)` from the Omega `Advection` group, or `nothing` when the run
needs neither tracer advection nor a prescribed analytic velocity.
"""
function omega_transport_options(Config::GlobalConfig, nVertLevels::Integer)
    config_has(Config.namelist, "omega") || return nothing
    O = Config.namelist.dict["omega"]
    pvel = lowercase(string(get(get(O, "State", Dict()), "PrescribeVelocityType", "None")))
    (tracers_required(Config, nVertLevels) || pvel in ("nondivergent", "divergent")) || return nothing
    A = get(O, "Advection", Dict())
    T = get(O, "Tendencies", Dict())
    order = Bool(get(T, "TracerHorzAdvTendencyEnable", true)) ? Int(get(A, "HorzTracerFluxOrder", 3)) : 2
    return (order=order, coef3rd=Float64(get(A, "Coef3rdOrder", 0.25)))
end

"""
    omega_manufactured_params(Config, v_mesh) -> Vector{Float64}

Manufactured-solution constants for an Omega config with the term enabled
(empty otherwise). ``H_0`` is the resting column depth of the first cell, as in
Omega (`BottomGeomDepthH(0)`); viscous source terms are included only for the
enabled viscosity terms.
"""
function omega_manufactured_params(Config::GlobalConfig, v_mesh, gravity)
    config_has(Config.namelist, "omega") || return Float64[]
    O = Config.namelist.dict["omega"]
    T = get(O, "Tendencies", Dict{Any,Any}())
    (Bool(get(T, "UseCustomTendency", false)) &&
     Bool(get(T, "ManufacturedSolutionTendency", false))) || return Float64[]
    M  = O["ManufacturedSolution"]
    H0 = Float64(Array(v_mesh.restingThicknessSum)[1])
    visc2 = Bool(get(T, "VelDiffTendencyEnable", false)) ? Float64(T["ViscDel2"]) : 0.0
    visc4 = Bool(get(T, "VelHyperDiffTendencyEnable", false)) ? Float64(T["ViscDel4"]) : 0.0
    return MPASMesh.manufactured_params(; H0=H0, amplitude=Float64(M["Amplitude"]),
                                        wavelength_x=Float64(M["WavelengthX"]),
                                        wavelength_y=Float64(M["WavelengthY"]),
                                        gravity=gravity, visc_del2=visc2, visc_del4=visc4)
end
