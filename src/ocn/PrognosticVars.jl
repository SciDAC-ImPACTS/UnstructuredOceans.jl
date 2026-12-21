using UnPack

import Adapt
#using MPAS_O: GlobalConfig, Mesh, config_get, NCDataset

"""
    PrognosticVars

The state variables advanced in time by the model. Each field is a `Vector` over
time levels (typically two, the current and next step) so the integrator can hold
successive states:

- `ssh` — sea-surface height ``[\\mathrm{m}]``, dimensioned `(nCells,)` per level.
- `normalVelocity` — edge-normal horizontal velocity ``[\\mathrm{m\\,s^{-1}}]``,
  dimensioned `(nVertLevels, nEdges)` per level.
- `layerThickness` — layer thickness ``[\\mathrm{m}]``, dimensioned
  `(nVertLevels, nCells)` per level.
- `normalBarotropicVelocity` — the barotropic (column-mean) edge velocity
  ``[\\mathrm{m\\,s^{-1}}]``, `(nEdges,)` per level. Only the split-explicit stepper
  ([`SplitExplicitRK2`](@ref)) advances it (Omega `NormalBarotropicVelocity`); it
  defaults to the unweighted column mean of `normalVelocity` (exact for one layer),
  and [`split_explicit_init!`](@ref) sets Omega's thickness-weighted split.
- `tracers` — tracer concentrations, dimensioned `(nTracers, nVertLevels, nCells)`
  per level (Omega `TracerArray`, stored here with the tracer index first so a
  column of every tracer is contiguous). Advanced like the thickness: the RK4
  stepper carries the thickness-weighted tracer and divides by the new thickness
  at the end of the step (Omega `TimeStepper::updateTracersByTend`). Empty
  (`nTracers = 0`) when the run has no tracers.

Construct one from a config and [`Mesh`](@ref) with
`PrognosticVars(config, mesh; backend=...)` (reads the initial state from the
input stream), or directly from arrays. Arrays live on the requested
KernelAbstractions backend; `Adapt.adapt` moves the whole struct between host and
device. See [`ocn_init`](@ref).
"""
mutable struct PrognosticVars{F<:AbstractFloat, FV1 <: AbstractArray{F,1}, FV2 <: AbstractArray{F,2}, VFV1 <: AbstractVector{FV1}, VFV2 <: AbstractVector{FV2}, FV3 <: AbstractArray{F,3}, VFV3 <: AbstractVector{FV3}}
    # var: sea surface height [m] 
    # dim: (nCells, Time)
    ssh::VFV1

    # var: horizonal velocity, normal component to an edge [m s^{-1}]
    # dim: (nVertLevels, nEdges, Time)
    normalVelocity::VFV2

    # var: layer thickness [m]
    # dim: (nVertLevels, nCells, Time)
    layerThickness::VFV2

    # var: barotropic normal velocity (split-explicit stepper) [m s^{-1}]
    # dim: (nEdges, Time)
    normalBarotropicVelocity::VFV1

    # var: tracer concentrations [tracer units]
    # dim: (nTracers, nVertLevels, nCells, Time)
    tracers::VFV3

    function PrognosticVars(ssh::AT1D,
                            normalVelocity::AT2D,
                            layerThickness::AT2D,
                            nTimeLevels,
                            normalBarotropicVelocity::AT1D,
                            tracers::AT3D) where {AT1D, AT2D, AT3D}

        # pack all the arguments into a tuple for type and backend checking
        args = (ssh, normalVelocity, layerThickness, normalBarotropicVelocity, tracers)
        
        # check the type names; irrespective of type parameters
        # (e.g. `Array` instead of `Array{Float64, 1}`)
        check_typeof_args(args)
        # check that all args are on the same backend
        check_args_backend(args)
        # check that all args have the same `eltype` and get that type
        type = check_eltype_args(args)

        # Stack args into vectors:
        sshVector = Vector{AT1D}(undef, nTimeLevels)
        normalVelocityVector = Vector{AT2D}(undef, nTimeLevels)
        layerThicknessVector = Vector{AT2D}(undef, nTimeLevels)
        btrVector = Vector{AT1D}(undef, nTimeLevels)
        tracerVector = Vector{AT3D}(undef, nTimeLevels)

        for j = 1:nTimeLevels
            sshVector[j] = deepcopy(ssh)
            normalVelocityVector[j] = deepcopy(normalVelocity)
            layerThicknessVector[j] = deepcopy(layerThickness)
            btrVector[j] = deepcopy(normalBarotropicVelocity)
            tracerVector[j] = deepcopy(tracers)
        end

        new{type, AT1D, AT2D, Vector{AT1D}, Vector{AT2D}, AT3D, Vector{AT3D}}(
            sshVector, normalVelocityVector, layerThicknessVector, btrVector, tracerVector)
    end      
end 

# No tracers: an empty (0, nVertLevels, nCells) array on the thickness backend.
PrognosticVars(ssh, normalVelocity, layerThickness, nTimeLevels, normalBarotropicVelocity) =
    PrognosticVars(ssh, normalVelocity, layerThickness, nTimeLevels, normalBarotropicVelocity,
                   similar(layerThickness, 0, size(layerThickness, 1), size(layerThickness, 2)))

# Without an explicit barotropic velocity, use the unweighted column mean of the
# normal velocity (exact for a single layer). `split_explicit_init!` replaces it
# with Omega's thickness-weighted split.
function PrognosticVars(ssh, normalVelocity, layerThickness, nTimeLevels)
    ubtr = similar(ssh, size(normalVelocity, 2))
    ubtr .= vec(sum(normalVelocity; dims=1)) ./ size(normalVelocity, 1)
    PrognosticVars(ssh, normalVelocity, layerThickness, nTimeLevels, ubtr)
end

# With tracers (nTracers, nVertLevels, nCells) and the default barotropic velocity.
function PrognosticVars(ssh, normalVelocity, layerThickness, nTimeLevels,
                        tracers::AbstractArray{<:Any,3})
    ubtr = similar(ssh, size(normalVelocity, 2))
    ubtr .= vec(sum(normalVelocity; dims=1)) ./ size(normalVelocity, 1)
    PrognosticVars(ssh, normalVelocity, layerThickness, nTimeLevels, ubtr, tracers)
end

function PrognosticVars(config::GlobalConfig, mesh::Mesh; backend=KA.CPU())
    
    timeManagementConfig = config_get(config.namelist, "time_management")
    do_restart = config_get(timeManagementConfig, "config_do_restart")
    
    if do_restart
        # Omega StartType Continue/Branch/Hybrid: the state is the Restart field
        # group of the RestartRead file (see infra/Restart.jl, restart_read!)
        input_filename = restart_input_filename(config)
    else
        inputConfig = config_get(config.streams, "input")
        input_filename = config_get(inputConfig, "filename_template")
    end 
    
    # Read the number of desired time levels from the config file 
    timeIntegrationConfig = config_get(config.namelist, "time_integration")
    nTimeLevels = config_get(timeIntegrationConfig, "config_number_of_time_levels")
    
    @unpack HorzMesh, VertMesh = mesh    
    @unpack PrimaryCells, Edges = HorzMesh

    nEdges = Edges.nEdges
    nCells = PrimaryCells.nCells
    nVertLevels = VertMesh.nVertLevels

    input = MPASMesh.open_model_dataset(input_filename)

    #
    # TODO: Replace these with Vector{CuMatrix} objects or something similar
    #

    ssh = zeros(Float64, nCells)
    normalVelocity = zeros(Float64, nVertLevels, nEdges)
    layerThickness = zeros(Float64, nVertLevels, nCells)

    # TO DO: check that the input file only has one time level 
    # broadcast the input value across all the time levels in the Prog struct
    normalVelocity[:,:] .= MPASMesh.read_first_time(input["normalVelocity"], 2)
    # Omega's prognostic layer variable is the pseudo-thickness; the multilayer
    # dynamics read it explicitly (Polaris also writes the geometric
    # `layerThickness`, which differs from it unless the density is RhoSw)
    thick_name = omega_layered_config(config, nVertLevels) && haskey(input, "PseudoThickness") ?
                 "PseudoThickness" : "layerThickness"
    layerThickness[:,:] .= MPASMesh.read_first_time(input[thick_name], 2)
    if haskey(input, "ssh")
        ssh[:] .= MPASMesh.read_first_time(input["ssh"], 1)
    else
        # Omega initial states carry no SSH: recover it from the column
        # thickness exactly as update_sea_surface_height! does each step.
        restingSum = vec(Adapt.adapt(Array, VertMesh.restingThicknessSum))
        ssh[:] .= vec(sum(layerThickness; dims=1)) .- restingSum
    end
    # tracers, in the order of Omega's tracer groups (see `omega_tracer_names`)
    names = tracer_names(config)
    tracers = zeros(Float64, length(names), nVertLevels, nCells)
    for (l, name) in enumerate(names)
        if haskey(input, name)
            tracers[l, :, :] .= MPASMesh.read_first_time(input[name], 2)
        elseif tracers_required(config, nVertLevels)
            close(input)
            error("tracer \"$name\" (Omega Tracers group) not found in the initial " *
                  "state $input_filename")
        else
            @warn "tracer $name not in $input_filename; initialized to 0 (tracers are not transported)"
        end
    end
    close(input)
    
    # return instance of Prognostic struct 
    PrognosticVars(Adapt.adapt(backend, ssh),
                   Adapt.adapt(backend, normalVelocity),
                   Adapt.adapt(backend, layerThickness),
                   nTimeLevels,
                   Adapt.adapt(backend, tracers))
end

function Adapt.adapt_structure(to, x::PrognosticVars)
    return PrognosticVars(Adapt.adapt(to, x.ssh[end]),
                          Adapt.adapt(to, x.normalVelocity[end]),
                          Adapt.adapt(to, x.layerThickness[end]),
                          length(x.ssh),
                          Adapt.adapt(to, x.normalBarotropicVelocity[end]),
                          Adapt.adapt(to, x.tracers[end]))
end
