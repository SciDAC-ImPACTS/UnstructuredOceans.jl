using .NormalVelocity: linearCoriolis, vectorInvariant, vectorInvariantSplit, WindForcing,
                                         ManufacturedSolutionForcing, Del2, Del4
using .LayerThickness: ManufacturedThicknessForcing

"""
    ocn_physics(Config, Mesh) -> NamedTuple

Choose the compile-time physics passed to [`ocn_timestep`](@ref) as keyword
arguments: `coriolis` (momentum advection/Coriolis scheme), `forcings` (momentum
source terms) and `thicknessForcings` (thickness source terms).

- MPAS-style configs keep the historical behaviour: linear Coriolis plus wind
  forcing (a no-op when wind stress is off).
- Omega configs (`omega.yml`) follow Omega's `Tendencies` switches. A switch that
  would change the velocity or thickness solution but is not yet ported raises an
  error, so a run never silently differs from Omega's physics.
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

    unsupported = String[]
    check(cond, what) = cond && push!(unsupported, what)

    on("ThicknessFluxTendencyEnable"; default=true) ||
        push!(unsupported, "ThicknessFluxTendencyEnable = false (prescribed-flow transport, M2)")

    pv, ke = on("PVTendencyEnable"; default=true), on("KETendencyEnable"; default=true)
    stepper = lowercase(string(get(get(O, "TimeIntegration", Dict()), "TimeStepper", "")))
    split_stepper = occursin("rk2", stepper)   # UnsplitRK2 / SplitExplicitRK2
    coriolis = if pv && ke
        # Omega's (un)split RK2 steppers take the Coriolis term out of the PV flux
        split_stepper ? vectorInvariantSplit : vectorInvariant
    else
        push!(unsupported, "PVTendencyEnable=$pv / KETendencyEnable=$ke (only both on is ported)")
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
    pgrad || push!(unsupported, "pressure gradient disabled")
    eos = lowercase(string(get(get(O, "Eos", Dict()), "EosType", "teos10")))
    check(pgrad && (nLayers > 1 || eos != "constant"),
          "baroclinic pressure gradient (nVertLayers=$nLayers, EosType=$eos; M3)")

    drag = get(T, "BottomDragTendency", Dict())
    check(on("Enable", drag; default=true), "BottomDragTendency (bottom drag)")
    check(on("SfcThicknessForcingTendencyEnable"), "SfcThicknessForcingTendencyEnable")
    check(on("Enable", get(O, "RayleighDamping", Dict())), "RayleighDamping")
    check(on("Enable", get(O, "Submeso", Dict())), "Submeso")
    if nLayers > 1
        check(on("VelocityVertAdvTendencyEnable"; default=true), "VelocityVertAdvTendencyEnable (M3)")
        check(on("ThicknessVertAdvTendencyEnable"; default=true), "ThicknessVertAdvTendencyEnable (M3)")
        check(on("VelVertMixTendencyEnable"; default=true), "VelVertMixTendencyEnable (M3)")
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
    return (coriolis=coriolis, forcings=Tuple(forcings),
            thicknessForcings=Tuple(thicknessForcings), mixing=mixing)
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
