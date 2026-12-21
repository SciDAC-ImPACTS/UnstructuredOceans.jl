"""
    write_netcdf(Setup, Diag, Prog, d_Prog)
    write_netcdf(Setup, Diag, Prog)

Write the model state to a NetCDF file in one shot (mesh coordinates plus the
prognostic and diagnostic fields).

The four-argument method additionally writes the AD shadow/sensitivity fields
carried in `d_Prog` (as `d_*` variables), for visualizing adjoints. State on a
GPU backend is copied back to the host before writing. For time-stepped output
during a run, use [`io_initialize`](@ref) / [`io_write_timestep`](@ref) /
[`io_finalize`](@ref) instead.
"""
function write_netcdf(Setup::ModelSetup,
                      Diag::DiagnosticVars,
                      Prog::PrognosticVars,
                      d_Prog::PrognosticVars)

    # copy the data structures back to the CPU
    Mesh = Adapt.adapt_structure(KA.CPU(), Setup.mesh)
    Diag = Adapt.adapt_structure(KA.CPU(), Diag)
    Prog = Adapt.adapt_structure(KA.CPU(), Prog)
    d_Prog = Adapt.adapt_structure(KA.CPU(), d_Prog)

    clock = Setup.timeManager
    config = Setup.config

    outputConfig = config_get(config.streams, "output")
    output_filename = config_get(outputConfig, "filename_template")
    
    # create the netCDF dataset
    ds = NCDataset(output_filename,"c")
    
    @unpack HorzMesh, VertMesh = Mesh    
    @unpack PrimaryCells, DualCells, Edges = HorzMesh

    nEdges = Edges.nEdges
    nCells = PrimaryCells.nCells
    nVertices = DualCells.nVertices
    nVertLevels = VertMesh.nVertLevels
    maxEdges = PrimaryCells.maxEdges
    TWO = 2

    # hardcode everything for now out of convenience
    defDim(ds,"time",1)
    defDim(ds,"nCells", nCells)
    defDim(ds,"nEdges", nEdges)
    defDim(ds,"nVertices", nVertices)
    defDim(ds,"nVertLevels", nVertLevels)
    defDim(ds,"maxEdges", maxEdges)
    defDim(ds,"TWO", TWO)
   
    dt = Dates.value(Millisecond(clock.timeStep)) / 1000 
    # define timestep as global attribute
    ds.attrib["dt"] = dt
    
    #units_string = "seconds since $(Dates.format(clock.startTime, "yyyy-mm-dd HH:MM:SS"))"
    
    # Define the coordinate variables 
    xtime = defVar(ds,"time", Float64,("time",)) #attrib = [ "units" => units_string,
                                                #           "calendar" => "julian"])
    xCell = defVar(ds,"xCell",Float64,("nCells",))
    yCell = defVar(ds,"yCell",Float64,("nCells",))
    xEdge = defVar(ds,"xEdge",Float64,("nEdges",))
    yEdge = defVar(ds,"yEdge",Float64,("nEdges",))
    xVertex = defVar(ds,"xVertex",Float64,("nVertices",))
    yVertex = defVar(ds,"yVertex",Float64,("nVertices",))
    
    # Define the mesh metric variables 
    dcEdge = defVar(ds,"dcEdge",Float64,("nEdges",))
    areaCell = defVar(ds,"areaCell",Float64,("nCells",))
    angleEdge = defVar(ds,"angleEdge",Float64,("nEdges",))
    areaTriangle = defVar(ds,"areaTriangle",Float64,("nVertices",))
    
    # Define the mesh connectivity variables 
    edgeSignOnCell = defVar(ds,"edgeSignOnCell",Int32,("maxEdges","nCells"))
    nEdgesOnCell = defVar(ds,"nEdgesOnCell",Int32,("nCells",))
    nEdgesOnEdge = defVar(ds,"nEdgesOnEdge",Int32,("nEdges",))
    cellsOnEdge = defVar(ds,"cellsOnEdge",Int32,("TWO","nEdges"))
    verticesOnCell = defVar(ds,"verticesOnCell",Int32,("maxEdges","nCells"))
    verticesOnEdge = defVar(ds,"verticesOnEdge",Int32,("TWO","nEdges"))
    
    # Define the data variables 
    ssh = defVar(ds,"ssh",Float64,("nCells","time"))
    layerThickness = defVar(ds,"layerThickness",Float64,("nCells","nVertLevels","time"))
    normalVelocity = defVar(ds,"normalVelocity",Float64,("nEdges","nVertLevels","time"))

    # Define the shadoe arrays of the data variables we're interested in
    d_ssh = defVar(ds,"d_ssh",Float64,("nCells","time"))
    d_layerThickness = defVar(ds,"d_layerThickness",Float64,("nCells","nVertLevels","time"))
    d_normalVelocity = defVar(ds,"d_normalVelocity",Float64,("nEdges","nVertLevels","time"))
    
    # dump the variables into the dataset. 
    xtime[:] = Dates.value(Second(clock.currTime - clock.startTime))
    xCell[:] = PrimaryCells.xᶜ
    yCell[:] = PrimaryCells.yᶜ
    xEdge[:] = Edges.xᵉ
    yEdge[:] = Edges.yᵉ
    xVertex[:] = DualCells.xᵛ
    yVertex[:] = DualCells.yᵛ
    
    dcEdge[:] = Edges.dcEdge
    areaCell[:] = PrimaryCells.areaCell
    #angleEdge[:] = mesh.angleEdge
    areaTriangle[:] = DualCells.areaTriangle
    
    #edgeSignOnCell[:] = mesh.HorzMesh.PrimaryCells.ESoC
    nEdgesOnCell[:] = PrimaryCells.nEdgesOnCell
    nEdgesOnEdge[:] = Edges.nEdgesOnEdge
    #cellsOnEdge[:] = mesh.HorzMesh.Edges.CoE
    #verticesOnCell[:,:] = mesh.HorzMesh.PrimaryCells.VoC
    #verticesOnEdge[:,:] = mesh.HorzMesh.Edges.VoE
    
    #@show Prog.ssh[end]
    #@show d_Prog.ssh[end]

    #@show typeof(Prog.ssh[end]), typeof(d_Prog.ssh[end])

    ssh[:,:] = Prog.ssh[end]
    layerThickness[:,:,:] = Prog.layerThickness[end] 
    normalVelocity[:,:,:] = Prog.normalVelocity[end]

    d_ssh[:,:] = d_Prog.ssh[end]
    d_layerThickness[:,:,:] = d_Prog.layerThickness[end] 
    d_normalVelocity[:,:,:] = d_Prog.normalVelocity[end]

    close(ds)
end

function write_netcdf(Setup::ModelSetup,
                      Diag::DiagnosticVars,
                      Prog::PrognosticVars)

    # copy the data structures back to the CPU
    Mesh = Adapt.adapt_structure(KA.CPU(), Setup.mesh)
    Diag = Adapt.adapt_structure(KA.CPU(), Diag)
    Prog = Adapt.adapt_structure(KA.CPU(), Prog)

    clock = Setup.timeManager
    config = Setup.config

    outputConfig = config_get(config.streams, "output")
    output_filename = config_get(outputConfig, "filename_template")

    # create the netCDF dataset
    ds = NCDataset(output_filename,"c")

    @unpack HorzMesh, VertMesh = Mesh    
    @unpack PrimaryCells, DualCells, Edges = HorzMesh

    nEdges = Edges.nEdges
    nCells = PrimaryCells.nCells
    nVertices = DualCells.nVertices
    nVertLevels = VertMesh.nVertLevels
    maxEdges = PrimaryCells.maxEdges
    TWO = 2

    # hardcode everything for now out of convenience
    defDim(ds,"time",1)
    defDim(ds,"nCells", nCells)
    defDim(ds,"nEdges", nEdges)
    defDim(ds,"nVertices", nVertices)
    defDim(ds,"nVertLevels", nVertLevels)
    defDim(ds,"maxEdges", maxEdges)
    defDim(ds,"TWO", TWO)

    dt = Dates.value(Millisecond(clock.timeStep)) / 1000 
    # define timestep as global attribute
    ds.attrib["dt"] = dt

    #units_string = "seconds since $(Dates.format(clock.startTime, "yyyy-mm-dd HH:MM:SS"))"

    # Define the coordinate variables 
    xtime = defVar(ds,"time", Float64,("time",)) #attrib = [ "units" => units_string,
                                #           "calendar" => "julian"])
    xCell = defVar(ds,"xCell",Float64,("nCells",))
    yCell = defVar(ds,"yCell",Float64,("nCells",))
    xEdge = defVar(ds,"xEdge",Float64,("nEdges",))
    yEdge = defVar(ds,"yEdge",Float64,("nEdges",))
    xVertex = defVar(ds,"xVertex",Float64,("nVertices",))
    yVertex = defVar(ds,"yVertex",Float64,("nVertices",))

    # Define the mesh metric variables 
    dcEdge = defVar(ds,"dcEdge",Float64,("nEdges",))
    areaCell = defVar(ds,"areaCell",Float64,("nCells",))
    angleEdge = defVar(ds,"angleEdge",Float64,("nEdges",))
    areaTriangle = defVar(ds,"areaTriangle",Float64,("nVertices",))

    # Define the mesh connectivity variables 
    edgeSignOnCell = defVar(ds,"edgeSignOnCell",Int32,("maxEdges","nCells"))
    nEdgesOnCell = defVar(ds,"nEdgesOnCell",Int32,("nCells",))
    nEdgesOnEdge = defVar(ds,"nEdgesOnEdge",Int32,("nEdges",))
    cellsOnEdge = defVar(ds,"cellsOnEdge",Int32,("TWO","nEdges"))
    verticesOnCell = defVar(ds,"verticesOnCell",Int32,("maxEdges","nCells"))
    verticesOnEdge = defVar(ds,"verticesOnEdge",Int32,("TWO","nEdges"))

    # Define the data variables 
    ssh = defVar(ds,"ssh",Float64,("nCells",))
    layerThickness = defVar(ds,"layerThickness",Float64,("nCells","nVertLevels"))
    normalVelocity = defVar(ds,"normalVelocity",Float64,("nEdges","nVertLevels"))

    # dump the variables into the dataset. 
    xtime[:] = Dates.value(Second(clock.currTime - clock.startTime))
    xCell[:] = PrimaryCells.xᶜ
    yCell[:] = PrimaryCells.yᶜ
    xEdge[:] = Edges.xᵉ
    yEdge[:] = Edges.yᵉ
    xVertex[:] = DualCells.xᵛ
    yVertex[:] = DualCells.yᵛ

    dcEdge[:] = Edges.dcEdge
    areaCell[:] = PrimaryCells.areaCell
    #angleEdge[:] = mesh.angleEdge
    areaTriangle[:] = DualCells.areaTriangle

    #edgeSignOnCell[:] = mesh.HorzMesh.PrimaryCells.ESoC
    nEdgesOnCell[:] = PrimaryCells.nEdgesOnCell
    nEdgesOnEdge[:] = Edges.nEdgesOnEdge
    #cellsOnEdge[:] = mesh.HorzMesh.Edges.CoE
    #verticesOnCell[:,:] = mesh.HorzMesh.PrimaryCells.VoC
    #verticesOnEdge[:,:] = mesh.HorzMesh.Edges.VoE

    ssh[:] = Prog.ssh[end]
    layerThickness[:,:] = Prog.layerThickness[end]
    normalVelocity[:,:] = Prog.normalVelocity[end]

    close(ds)
end

"""
    io_initialize(Setup, Prog) -> NCDataset

Create the output NetCDF file with an unlimited time dimension, write all static
mesh variables once, and append the initial state (t = 0) as frame 1.
Returns the open dataset so subsequent frames can be streamed in with
[`io_write_timestep`](@ref) and closed with [`io_finalize`](@ref).
"""
function io_initialize(Setup::ModelSetup,
                       Prog::PrognosticVars; layered=nothing)

    Mesh = Adapt.adapt_structure(KA.CPU(), Setup.mesh)
    Prog = Adapt.adapt_structure(KA.CPU(), Prog)

    clock  = Setup.timeManager
    config = Setup.config

    outputConfig    = config_get(config.streams, "output")
    output_filename = config_get(outputConfig, "filename_template")

    if config_get(outputConfig, "naming", "mpas") == "omega"
        return io_initialize_omega(output_filename, Setup, Mesh, Prog; layered=layered)
    end

    ds = NCDataset(output_filename, "c")

    @unpack HorzMesh, VertMesh = Mesh
    @unpack PrimaryCells, DualCells, Edges = HorzMesh

    nEdges     = Edges.nEdges
    nCells     = PrimaryCells.nCells
    nVertices  = DualCells.nVertices
    nVertLevels = VertMesh.nVertLevels
    maxEdges   = PrimaryCells.maxEdges
    TWO        = 2

    defDim(ds, "time",       Inf)   # unlimited — grows as frames are appended
    defDim(ds, "nCells",     nCells)
    defDim(ds, "nEdges",     nEdges)
    defDim(ds, "nVertices",  nVertices)
    defDim(ds, "nVertLevels", nVertLevels)
    defDim(ds, "maxEdges",   maxEdges)
    defDim(ds, "TWO",        TWO)

    dt = Dates.value(Millisecond(clock.timeStep)) / 1000
    ds.attrib["dt"] = dt

    # Coordinate variables
    defVar(ds, "time",    Float64, ("time",))
    defVar(ds, "xCell",   Float64, ("nCells",))
    defVar(ds, "yCell",   Float64, ("nCells",))
    defVar(ds, "xEdge",   Float64, ("nEdges",))
    defVar(ds, "yEdge",   Float64, ("nEdges",))
    defVar(ds, "xVertex", Float64, ("nVertices",))
    defVar(ds, "yVertex", Float64, ("nVertices",))

    # Mesh metric variables
    defVar(ds, "dcEdge",      Float64, ("nEdges",))
    defVar(ds, "areaCell",    Float64, ("nCells",))
    defVar(ds, "angleEdge",   Float64, ("nEdges",))
    defVar(ds, "areaTriangle", Float64, ("nVertices",))

    # Mesh connectivity variables
    defVar(ds, "edgeSignOnCell", Int32, ("maxEdges", "nCells"))
    defVar(ds, "nEdgesOnCell",   Int32, ("nCells",))
    defVar(ds, "nEdgesOnEdge",   Int32, ("nEdges",))
    defVar(ds, "cellsOnEdge",    Int32, ("TWO", "nEdges"))
    defVar(ds, "verticesOnCell", Int32, ("maxEdges", "nCells"))
    defVar(ds, "verticesOnEdge", Int32, ("TWO", "nEdges"))

    # Data variables — trailing `time` dimension for time series
    defVar(ds, "ssh",            Float64, ("nCells",   "time"))
    defVar(ds, "layerThickness", Float64, ("nCells",   "nVertLevels", "time"))
    defVar(ds, "normalVelocity", Float64, ("nEdges",   "nVertLevels", "time"))

    # Write static mesh data
    ds["xCell"][:]   = PrimaryCells.xᶜ
    ds["yCell"][:]   = PrimaryCells.yᶜ
    ds["xEdge"][:]   = Edges.xᵉ
    ds["yEdge"][:]   = Edges.yᵉ
    ds["xVertex"][:] = DualCells.xᵛ
    ds["yVertex"][:] = DualCells.yᵛ

    ds["dcEdge"][:]      = Edges.dcEdge
    ds["areaCell"][:]    = PrimaryCells.areaCell
    ds["areaTriangle"][:] = DualCells.areaTriangle
    ds["nEdgesOnCell"][:] = PrimaryCells.nEdgesOnCell
    ds["nEdgesOnEdge"][:] = Edges.nEdgesOnEdge

    # Write initial state as frame 1 (t = 0)
    ds["time"][1]              = 0.0
    ds["ssh"][:, 1]            = Prog.ssh[end]
    ds["layerThickness"][:, :, 1] = Prog.layerThickness[end]
    ds["normalVelocity"][:, :, 1] = Prog.normalVelocity[end]

    return ds
end

"""
    io_write_timestep(ds, Setup, Prog, frame)

Append one snapshot of the prognostic fields at the current clock time to the
open dataset `ds` at the given (1-based) `frame` index.
"""
function io_write_timestep(ds::NCDataset,
                          Setup::ModelSetup,
                          Prog::PrognosticVars,
                          frame::Int; layered=nothing)

    Prog  = Adapt.adapt_structure(KA.CPU(), Prog)
    clock = Setup.timeManager

    t = Float64(Dates.value(Second(clock.currTime - clock.startTime)))

    if get(ds.attrib, "naming", "mpas") == "omega"
        # Omega-named files are appended to (the multilayer runs, like Omega's
        # History stream, have no initial record)
        return io_write_omega_record(ds, Prog, t, ds.dim["time"] + 1; layered=layered)
    end

    ds["time"][frame]              = t
    ds["ssh"][:, frame]            = Prog.ssh[end]
    ds["layerThickness"][:, :, frame] = Prog.layerThickness[end]
    ds["normalVelocity"][:, :, frame] = Prog.normalVelocity[end]

    return nothing
end

"""
    io_finalize(ds)

Close the output dataset.
"""
function io_finalize(ds::NCDataset)
    for x in pop!(_EXTRA_STREAMS, objectid(ds), ())
        close(x.ds)
    end
    close(ds)
    return nothing
end


# ---------------------------------------------------------------------------
# Omega-format history output (used when the run is driven by an Omega yaml).
# Names, dimension order and time convention follow what Omega writes and what
# Polaris reads back: `time` holds seconds since the start of the run, and the
# fields are NormalVelocity / PseudoThickness / SshCell. Julia's column-major
# dims are the reverse of the file's C-order dims (time, NEdges, NVertLayers).
# For the constant-density shallow-water configurations the Julia model runs,
# Omega's pseudo-thickness equals the geometric layer thickness.
# ---------------------------------------------------------------------------
function io_initialize_omega(output_filename, Setup::ModelSetup, Mesh, Prog; layered=nothing)
    clock = Setup.timeManager
    @unpack HorzMesh, VertMesh = Mesh
    nCells = HorzMesh.PrimaryCells.nCells
    nEdges = HorzMesh.Edges.nEdges
    nVertLayers = VertMesh.nVertLevels

    ds = NCDataset(output_filename, "c")
    ds.attrib["naming"] = "omega"
    ds.attrib["Conventions"] = "CF-1.8"
    ds.attrib["source"] = "UnstructuredOceans.jl"

    defDim(ds, "time", Inf)
    defDim(ds, "NCells", nCells)
    defDim(ds, "NEdges", nEdges)
    defDim(ds, "NVertLayers", nVertLayers)

    start = Dates.format(clock.startTime, "yyyy-mm-dd HH:MM:SS")
    defVar(ds, "time", Float64, ("time",);
           attrib = ["units" => "seconds since $start", "calendar" => "noleap",
                     "long_name" => "time", "standard_name" => "time"])
    defVar(ds, "NormalVelocity", Float64, ("NVertLayers", "NEdges", "time");
           attrib = ["units" => "m s-1",
                     "long_name" => "velocity component normal to each edge"])
    defVar(ds, "PseudoThickness", Float64, ("NVertLayers", "NCells", "time");
           attrib = ["units" => "m", "long_name" => "pseudo-thickness of each layer"])
    defVar(ds, "SshCell", Float64, ("NCells", "time");
           attrib = ["units" => "m", "long_name" => "sea surface height"])

    # tracers, one variable per Omega tracer name (e.g. Debug1), dims as PseudoThickness
    names = tracer_names(Setup.config)
    nTr = size(Prog.tracers[end], 1)
    if nTr > 0
        length(names) == nTr || error("tracer names $names do not match $nTr tracers")
        for name in names
            defVar(ds, name, Float64, ("NVertLayers", "NCells", "time");
                   attrib = ["long_name" => "tracer $name"])
        end
        ds.attrib["tracer_names"] = join(names, ",")
    end

    if layered !== nothing
        # multilayer runs write what the History stream's Contents ask for, and
        # (as Omega) only at the output alarms, not the initial state
        contents = string.(config_get(config_get(Setup.config.streams, "output"), "contents", Any[]))
        io_define_layered!(ds, Setup, Mesh, contents; layered=layered)
        io_define_extra_streams!(ds, Setup, Mesh, Prog, layered)
        return ds
    end
    io_write_omega_record(ds, Prog, 0.0, 1)
    return ds
end

# Omega History-stream fields written by the multilayer runs, by Contents group
# (name, dims, units, long_name, getter(L) -> device array)
const _LAYERED_FIELDS = Dict(
    "GeomZMid" => [("GeomZMid", ("NVertLayers", "NCells"), "m", "geometric height of layer midpoints", L -> L.a.zMid)],
    "GeomZInterface" => [("GeomZInterface", ("NVertLayersP1", "NCells"), "m", "geometric height of layer interfaces", L -> L.a.zInt)],
    "SshCell" => [("SshCell", ("NCells",), "m", "sea surface height", L -> L.a.sshCell)],
    "Eos" => [("SpecVol", ("NVertLayers", "NCells"), "m3 kg-1", "specific volume", L -> L.a.sv),
              ("SpecVolDCt", ("NVertLayers", "NCells"), "m3 kg-1 K-1", "derivative of specific volume with respect to conservative temperature", L -> L.a.svDCt),
              ("SpecVolDSa", ("NVertLayers", "NCells"), "m3 kg-1", "derivative of specific volume with respect to absolute salinity (per g kg-1)", L -> L.a.svDSa),
              ("SpecVolDP", ("NVertLayers", "NCells"), "m3 kg-1 Pa-1", "derivative of specific volume with respect to pressure", L -> L.a.svDP),
              ("BruntVaisalaFreqSq", ("NVertLayersP1", "NCells"), "s-2", "squared Brunt-Vaisala frequency", L -> L.a.bvf),
              ("DepthMeanSpecificVolume", ("NCells",), "m3 kg-1", "depth-mean specific volume", L -> L.a.dmsv),
              ("SurfacePressure", ("NCells",), "Pa", "surface pressure", L -> L.a.sfcP)],
    # single fields of the History Contents (Milestone 4 planar tasks)
    "SpecVol" => [("SpecVol", ("NVertLayers", "NCells"), "m3 kg-1", "specific volume", L -> L.a.sv)],
    "KineticEnergyCell" => [("KineticEnergyCell", ("NVertLayers", "NCells"), "m2 s-2", "kinetic energy of horizontal velocity on cells", L -> L.a.keCell)],
    "PressureMid" => [("PressureMid", ("NVertLayers", "NCells"), "Pa", "Relative pressure (gauge pressure) at layer midpoints", L -> L.a.pMid)],
    "PressureInterface" => [("PressureInterface", ("NVertLayersP1", "NCells"), "Pa", "Relative pressure (gauge pressure) at layer interfaces", L -> L.a.pInt)],
    "BottomGeomDepth" => [("BottomGeomDepth", ("NCells",), "m", "Depth of the bottom of the ocean", L -> L.a.botDepth)],
    "NormalVelocityTend" => [("NormalVelocityTend", ("NVertLayers", "NEdges"), "m s-2", "Normal velocity tendency", L -> L.a.velTendOut)],
    # Omega writes its 0-based layer indices
    "TotalVerticalPseudoVelocity" => [("TotalVerticalPseudoVelocity", ("NVertLayersP1", "NCells"), "m s-1", "total vertical pseudo-velocity (incl. the ALE term)", L -> L.a.wMom)],
    "TotalVerticalTransportPseudoVelocity" => [("TotalVerticalTransportPseudoVelocity", ("NVertLayersP1", "NCells"), "m s-1", "total vertical transport pseudo-velocity (incl. the ALE term)", L -> L.a.wTr)],
    "PseudoThicknessTarget" => [("PseudoThicknessTarget", ("NVertLayers", "NCells"), "m", "ALE target pseudo-thickness", L -> L.a.target)],
    "MinLayerCell" => [("MinLayerCell", ("NCells",), "", "Index to first active cell in each column", L -> Int32.(Array(L.a.minLC)) .- Int32(1))],
    "MaxLayerCell" => [("MaxLayerCell", ("NCells",), "", "Index to last active cell in each column", L -> Int32.(Array(L.a.maxLC)) .- Int32(1))],
    "AuxiliaryState" => [("KineticEnergyCell", ("NVertLayers", "NCells"), "m2 s-2", "kinetic energy of horizontal velocity on cells", L -> L.a.keCell),
                         ("MeanPseudoThickEdge", ("NVertLayers", "NEdges"), "m", "mean pseudo-thickness on edges", L -> L.a.meanHEdge),
                         ("FluxPseudoThickEdge", ("NVertLayers", "NEdges"), "m", "flux pseudo-thickness on edges", L -> L.a.fluxHEdge),
                         # Milestone 4: vorticity and velocity Laplacian (omega_layered_horz.jl)
                         ("RelVortVertex", ("NVertLayers", "NVertices"), "s-1", "curl of horizontal velocity, defined at vertices", L -> L.a.horz.relVortV),
                         ("NormRelVortVertex", ("NVertLayers", "NVertices"), "m-1 s-1", "curl of horizontal velocity divided by layer thickness, defined at vertices", L -> L.a.horz.normRelVortV),
                         ("NormPlanetVortVertex", ("NVertLayers", "NVertices"), "m-1 s-1", "Earth's rotational vorticity divided by layer thickness, defined at vertices", L -> L.a.horz.normPlanetVortV),
                         ("NormRelVortEdge", ("NVertLayers", "NEdges"), "m-1 s-1", "curl of horizontal velocity divided by layer thickness, averaged from vertices to edges", L -> L.a.horz.normRelVortE),
                         ("NormPlanetVortEdge", ("NVertLayers", "NEdges"), "m-1 s-1", "Earth's rotational vorticity divided by layer thickness, averaged from vertices to edges", L -> L.a.horz.normPlanetVortE),
                         ("VelocityDivCell", ("NVertLayers", "NCells"), "s-1", "divergence of horizontal velocity", L -> L.a.horz.velDivCell),
                         ("VelDel2Edge", ("NVertLayers", "NEdges"), "m-1 s-1", "Laplacian of horizontal velocity on edges", L -> L.a.horz.del2Edge),
                         ("VelDel2DivCell", ("NVertLayers", "NCells"), "m-2 s-1", "divergence of the velocity Laplacian", L -> L.a.horz.del2DivCell),
                         ("VelDel2RelVortVertex", ("NVertLayers", "NVertices"), "m-2 s-1", "curl of the velocity Laplacian", L -> L.a.horz.del2RelVortV),
                         ("NormalTransportVelocity", ("NVertLayers", "NEdges"), "m s-1", "normal transport velocity", L -> L.a.transVel),
                         ("ProvPseudoThickness", ("NVertLayers", "NCells"), "m", "provisional pseudo-thickness after horizontal thickness flux", L -> L.a.provH)],
    # Milestone 4 (forward/omega_layered_column.jl)
    "VertMix" => [("VertDiff", ("NVertLayersP1", "NCells"), "m2 s-1", "Vertical diffusivity at center of cell and top of layer", L -> L.a.vertDiff),
                  ("VertVisc", ("NVertLayersP1", "NCells"), "m2 s-1", "Vertical viscosity at center of cell and top of layer", L -> L.a.vertVisc),
                  ("GradRichNum", ("NVertLayersP1", "NCells"), "1", "Gradient Richardson number", L -> L.a.ri),
                  ("GradRichNumSmoothed", ("NVertLayersP1", "NCells"), "1", "Smoothed Gradient Richardson number", L -> L.a.riSm)],
    # KPPMix fields exist (zero) even when KPP is off, as in Omega
    "KPPMix" => [("OSBLDepth", ("NCells",), "m", "ocean surface boundary layer depth", L -> _kppf(L, :osbl, :sshCell; fill=true)),
                 ("OSBLDepthIndex", ("NCells",), "", "ocean surface boundary layer depth index", L -> _kpp_index(L)),
                 ("VertNonLocalFlux", ("NVertLayersP1", "NCells"), "1", "KPP non-local tracer flux profile", L -> _kppf(L, :nonLocal, :bvf; fill=true)),
                 ("BulkRichardsonNumber", ("NVertLayersP1", "NCells"), "1", "bulk Richardson number", L -> _kppf(L, :riBulk, :bvf; fill=true)),
                 ("BulkRichardsonShear", ("NVertLayersP1", "NCells"), "m2 s-2", "bulk Richardson shear term", L -> _kppf(L, :riShear, :bvf; fill=true)),
                 ("UnresolvedShear", ("NVertLayersP1", "NCells"), "m2 s-2", "KPP unresolved shear term Vt2", L -> _kppf(L, :vt2, :bvf; fill=true)),
                 ("BuoyancyJump", ("NVertLayersP1", "NCells"), "m s-2", "KPP buoyancy jump (density anomaly)", L -> _kppf(L, :bJump, :bvf; fill=true)),
                 ("TurbulentVelocityScale", ("NVertLayersP1", "NCells"), "m s-1", "KPP turbulent velocity scale", L -> _kppf(L, :wTurb, :bvf; fill=true)),
                 ("PotentialDensity", ("NVertLayers", "NCells"), "kg m-3", "KPP potential density", L -> _kppf(L, :rho, :sv)),
                 ("SurfaceFrictionVelocity", ("NCells",), "m s-1", "KPP surface friction velocity u*", L -> _kppf(L, :uStar, :sshCell)),
                 ("SurfaceBuoyancyFlux", ("NCells",), "m2 s-3", "KPP surface buoyancy flux", L -> _kppf(L, :b0, :sshCell)),
                 ("KPPLangmuirFactor", ("NCells",), "1", "KPP Langmuir enhancement factor", L -> haskey(L.a, :kpp) ? L.a.kpp.lfac : one.(Array(L.a.sshCell)))],
    # single fields named in Contents (mixed_layer_eddies)
    "BruntVaisalaFreqSq" => [("BruntVaisalaFreqSq", ("NVertLayersP1", "NCells"), "s-2", "squared Brunt-Vaisala frequency", L -> L.a.bvf)],
    "DenMixLayerDepth" => [("DenMixLayerDepth", ("NCells",), "m", "Mixed Layer Depth", L -> haskey(L.a, :mlDepth) ? L.a.mlDepth : zero(Array(L.a.sshCell)))],
    "EddyVelocity" => [("EddyVelocity", ("NVertLayers", "NEdges"), "m/s", "Eddy Velocity", L -> haskey(L.a, :eddyVel) ? L.a.eddyVel : zero(Array(L.a.transVel)))],
    "VerticalPseudoVelocity" => [("VerticalPseudoVelocity", ("NVertLayersP1", "NCells"), "m s-1", "vertical pseudo-velocity", L -> L.a.vpv)],
)
# Omega's netCDF fill values (base/FillValues.h): the KPP fields that Omega
# attaches with FillOnAttach stay at the fill value when KPP is off
const _FILL_REAL = 9.969209968386869e36
const _FILL_I4 = Int32(-2147483647)
const _KPP_FILLED = ("OSBLDepth", "OSBLDepthIndex", "VertNonLocalFlux", "BulkRichardsonNumber",
                     "BulkRichardsonShear", "UnresolvedShear", "BuoyancyJump", "TurbulentVelocityScale")
_kppf(L, f, like; fill=false) = haskey(L.a, :kpp) ? getfield(L.a.kpp, f) :
    fill!(similar(Array(getfield(L.a, like))), fill ? _FILL_REAL : 0.0)
# Omega's OSBLDepthIndex is 0-based
_kpp_index(L) = haskey(L.a, :kpp) ? Int32.(Array(L.a.kpp.osblIdx)) .- Int32(1) :
                fill(_FILL_I4, length(L.a.sshCell))

function io_define_layered!(ds, Setup, Mesh, contents; layered=nothing)
    nV = Mesh.VertMesh.nVertLevels
    haskey(ds.dim, "NVertLayersP1") || defDim(ds, "NVertLayersP1", nV + 1)
    haskey(ds.dim, "NVertices") || defDim(ds, "NVertices", Mesh.HorzMesh.DualCells.nVertices)
    fields = Any[]
    for g in contents
        for (name, dims, units, long, getter) in get(_LAYERED_FIELDS, g, ())
            haskey(ds, name) && continue
            if name == "SshCell"
                push!(fields, (name, getter)); continue      # already defined
            end
            T = (startswith(name, "M") && endswith(name, "LayerCell")) || name == "OSBLDepthIndex" ?
                Int32 : Float64
            fv = name in _KPP_FILLED ? (T == Int32 ? _FILL_I4 : _FILL_REAL) : nothing
            defVar(ds, name, T, (dims..., "time"); fillvalue = fv,
                   attrib = isempty(units) ? ["long_name" => long] :
                                             ["units" => units, "long_name" => long])
            push!(fields, (name, getter))
        end
    end
    # Forcing: the (constant) surface stress read from the forcing stream
    if "Forcing" in contents && config_has(Setup.config.streams, "forcing")
        fp = config_get(config_get(Setup.config.streams, "forcing"), "filename_template")
        fd = MPASMesh.open_model_dataset(fp)
        for n in ("SfcStressZonal", "SfcStressMeridional")
            haskey(fd, n) || continue
            v = Array{Float64}(MPASMesh.read_first_time(fd[n], 1))
            defVar(ds, n, Float64, ("NCells", "time");
                   attrib = ["units" => "N m-2",
                             "long_name" => n == "SfcStressZonal" ? "zonal surface stress" :
                                                                    "meridional surface stress"])
            push!(fields, (n, _ -> v))
        end
        close(fd)
    end
    # Forcing, Milestone 4: the tracer forcing fields (when any of the surface
    # thickness / tracer forcing or penetrating shortwave is on), SurfaceTracerFlux,
    # and the KPP inputs (ice fraction; 10 m wind with Langmuir turbulence)
    if "Forcing" in contents && layered !== nothing
        o = layered_options(layered)
        if get(o, :trForcing, false)
            for (i, n) in enumerate(OmegaSfcForcing.SFLUX_NAMES)
                haskey(ds, n) && continue
                defVar(ds, n, Float64, ("NCells", "time"); attrib = ["long_name" => n])
                push!(fields, (n, L -> view(L.a.sflux, i, :)))
            end
            nT = size(layered.a.sfcTrFlux, 1)
            haskey(ds.dim, "NTracers") || defDim(ds, "NTracers", nT)
            defVar(ds, "SurfaceTracerFlux", Float64, ("NCells", "NTracers", "time");
                   attrib = ["long_name" => "surface tracer flux for KPP non-local mixing"])
            push!(fields, ("SurfaceTracerFlux", L -> permutedims(Array(L.a.sfcTrFlux))))
        end
        if get(o, :kpp, false)
            defVar(ds, "IceFraction", Float64, ("NCells", "time"); attrib = ["long_name" => "sea ice fraction"])
            push!(fields, ("IceFraction", L -> L.a.kpp.iceFrac))
            if o.kppLangmuir
                defVar(ds, "WindSpeed10m", Float64, ("NCells", "time"); attrib = ["long_name" => "10 m wind speed"])
                push!(fields, ("WindSpeed10m", L -> L.a.kpp.wind))
            end
        end
    end
    _LAYERED_WRITERS[objectid(ds)] = fields
    return nothing
end
const _LAYERED_WRITERS = Dict{UInt, Any}()

function io_write_omega_record(ds::NCDataset, Prog, t::Float64, frame::Int; layered=nothing)
    ds["time"][frame] = t
    ds["NormalVelocity"][:, :, frame]  = Prog.normalVelocity[end]
    ds["PseudoThickness"][:, :, frame] = Prog.layerThickness[end]
    ds["SshCell"][:, frame]            = Prog.ssh[end]
    if haskey(ds.attrib, "tracer_names")
        tr = Prog.tracers[end]
        for (l, name) in enumerate(split(ds.attrib["tracer_names"], ","))
            ds[name][:, :, frame] = tr[l, :, :]
        end
    end
    if layered !== nothing
        for (name, getter) in get(_LAYERED_WRITERS, objectid(ds), ())
            v = Array(getter(layered))
            if ndims(v) == 1
                ds[name][:, frame] = v
            else
                ds[name][:, :, frame] = v
            end
        end
    end
    return nothing
end

# ---------------------------------------------------------------------------
# Other Omega output streams of the multilayer runs (e.g. mixed_layer_eddies'
# EddyOutput): every IOStreams entry with `Mode: write`, other than History and
# the restarts, written as Omega's alarms do: at the first step at or after each
# multiple of the interval (the next ring time is the previous one plus the
# interval).
# ---------------------------------------------------------------------------
const _EXTRA_STREAMS = Dict{UInt, Any}()

_stream_interval_seconds(p::Dates.Period) =
    p isa Union{Dates.Second, Dates.Minute, Dates.Hour, Dates.Day} ?
        Float64(Dates.value(Second(p))) :
        error("output stream interval $p is not supported (seconds to days only)")

function io_define_extra_streams!(main, Setup, Mesh, Prog, layered)
    O = get(Setup.config.namelist.dict, "omega", nothing)
    O === nothing && return nothing
    streams = Any[]
    hist = config_get(config_get(Setup.config.streams, "output"), "filename_template")
    for (name, st) in get(O, "IOStreams", Dict())
        (st isa AbstractDict && lowercase(string(get(st, "Mode", ""))) == "write") || continue
        (name == "History" || startswith(string(name), "Restart")) && continue
        fn = string(get(st, "Filename", ""))
        (isempty(fn) || fn == hist) && continue
        occursin('$', fn) && error("Filename templates (\"$fn\") of stream $name are not supported")
        period = _omega_period(get(st, "Freq", 1), get(st, "FreqUnits", "Never"))
        period === nothing && continue
        dt = _stream_interval_seconds(period)
        contents = string.(get(st, "Contents", Any[]))
        ds = io_initialize_omega_stream(fn, Setup, Mesh, Prog, contents, layered)
        push!(streams, (ds=ds, interval=dt, next=Ref(dt), contents=contents))
    end
    isempty(streams) || (_EXTRA_STREAMS[objectid(main)] = streams)
    return nothing
end

# a stream file holding the Contents groups: "State" (NormalVelocity,
# PseudoThickness), "Tracers" or single tracer names, and the multilayer fields
function io_initialize_omega_stream(fn, Setup, Mesh, Prog, contents, layered)
    clock = Setup.timeManager
    HM = Mesh.HorzMesh; nV = Mesh.VertMesh.nVertLevels
    ds = NCDataset(fn, "c")
    ds.attrib["naming"] = "omega"
    ds.attrib["Conventions"] = "CF-1.8"
    ds.attrib["source"] = "UnstructuredOceans.jl"
    defDim(ds, "time", Inf)
    defDim(ds, "NCells", HM.PrimaryCells.nCells)
    defDim(ds, "NEdges", HM.Edges.nEdges)
    defDim(ds, "NVertLayers", nV)
    defDim(ds, "NVertLayersP1", nV + 1)
    start = Dates.format(clock.startTime, "yyyy-mm-dd HH:MM:SS")
    defVar(ds, "time", Float64, ("time",);
           attrib = ["units" => "seconds since $start", "calendar" => "noleap",
                     "long_name" => "time", "standard_name" => "time"])
    names = tracer_names(Setup.config)
    fields = Any[]
    if "State" in contents
        defVar(ds, "NormalVelocity", Float64, ("NVertLayers", "NEdges", "time");
               attrib = ["units" => "m s-1",
                         "long_name" => "velocity component normal to each edge"])
        defVar(ds, "PseudoThickness", Float64, ("NVertLayers", "NCells", "time");
               attrib = ["units" => "m", "long_name" => "pseudo-thickness of each layer"])
        push!(fields, ("NormalVelocity", (L, P) -> P.normalVelocity[end]))
        push!(fields, ("PseudoThickness", (L, P) -> P.layerThickness[end]))
    end
    for (l, n) in enumerate(names)
        ("Tracers" in contents || n in contents) || continue
        defVar(ds, n, Float64, ("NVertLayers", "NCells", "time");
               attrib = ["long_name" => "tracer $n"])
        push!(fields, (n, (L, P) -> view(P.tracers[end], l, :, :)))
    end
    for g in contents
        for (name, dims, units, long, getter) in get(_LAYERED_FIELDS, g, ())
            haskey(ds, name) && continue
            T = name == "OSBLDepthIndex" ? Int32 : Float64
            fv = name in _KPP_FILLED ? (T == Int32 ? _FILL_I4 : _FILL_REAL) : nothing
            defVar(ds, name, T, (dims..., "time"); fillvalue = fv,
                   attrib = ["units" => units, "long_name" => long])
            push!(fields, (name, (L, P) -> getter(L)))
        end
    end
    _EXTRA_FIELDS[objectid(ds)] = fields
    return ds
end
const _EXTRA_FIELDS = Dict{UInt, Any}()

"""
    io_write_extra_outputs(ds, Setup, Prog; layered)

Write a record to each additional output stream of the run whose next ring
time has been reached (called by the run loop after every step; a no-op when
the run has no such streams).
"""
function io_write_extra_outputs(main, Setup, Prog; layered=nothing)
    streams = get(_EXTRA_STREAMS, objectid(main), nothing)
    streams === nothing && return nothing
    clock = Setup.timeManager
    t = Dates.value(Millisecond(clock.currTime - clock.startTime)) / 1000
    for s in streams
        t >= s.next[] || continue
        s.next[] += s.interval
        P = Adapt.adapt_structure(KA.CPU(), Prog)
        frame = s.ds.dim["time"] + 1
        s.ds["time"][frame] = t
        for (name, getter) in _EXTRA_FIELDS[objectid(s.ds)]
            v = Array(getter(layered, P))
            if ndims(v) == 1
                s.ds[name][:, frame] = v
            else
                s.ds[name][:, :, frame] = v
            end
        end
    end
    return nothing
end
