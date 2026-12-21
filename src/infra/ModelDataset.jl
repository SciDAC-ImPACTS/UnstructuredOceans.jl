using NCDatasets

# Omega (E3SM) names for MPAS-Ocean mesh/state variables and dimensions, as used
# by Polaris when it writes input files for, and reads output from, Omega
# (polaris/ocean/model/mpaso_to_omega.yaml). The Julia model's readers use the
# MPAS names; `ModelDataset` resolves them against either naming convention so
# the same reader works on MPAS-style examples and on Polaris/Omega inputs.
const MPAS_TO_OMEGA_DIMS = Dict(
    "Time" => "time",
    "nCells" => "NCells", "nEdges" => "NEdges", "nVertices" => "NVertices",
    "nTracers" => "NTracers", "maxEdges" => "MaxEdges", "maxEdges2" => "MaxEdges2",
    "TWO" => "MaxCellsOnEdge", "vertexDegree" => "VertexDegree",
    "nVertLevels" => "NVertLayers", "nVertLevelsP1" => "NVertLayersP1",
)

const MPAS_TO_OMEGA_VARS = Dict(
    # mesh topology
    "cellsOnCell" => "CellsOnCell", "edgesOnCell" => "EdgesOnCell",
    "verticesOnCell" => "VerticesOnCell", "cellsOnEdge" => "CellsOnEdge",
    "edgesOnEdge" => "EdgesOnEdge", "verticesOnEdge" => "VerticesOnEdge",
    "cellsOnVertex" => "CellsOnVertex", "edgesOnVertex" => "EdgesOnVertex",
    "nEdgesOnCell" => "NEdgesOnCell", "nEdgesOnEdge" => "NEdgesOnEdge",
    # mesh coordinates and metrics
    "xCell" => "XCell", "yCell" => "YCell", "zCell" => "ZCell",
    "latCell" => "LatCell", "lonCell" => "LonCell",
    "xEdge" => "XEdge", "yEdge" => "YEdge", "zEdge" => "ZEdge",
    "latEdge" => "LatEdge", "lonEdge" => "LonEdge",
    "xVertex" => "XVertex", "yVertex" => "YVertex", "zVertex" => "ZVertex",
    "latVertex" => "LatVertex", "lonVertex" => "LonVertex",
    "areaCell" => "AreaCell", "meshDensity" => "MeshDensity",
    "areaTriangle" => "AreaTriangle", "dvEdge" => "DvEdge", "dcEdge" => "DcEdge",
    "angleEdge" => "AngleEdge", "kiteAreasOnVertex" => "KiteAreasOnVertex",
    "weightsOnEdge" => "WeightsOnEdge",
    # Coriolis
    "fCell" => "FCell", "fEdge" => "FEdge", "fVertex" => "FVertex",
    # vertical coordinate
    "minLevelCell" => "MinLayerCell", "maxLevelCell" => "MaxLayerCell",
    "bottomDepth" => "BottomGeomDepth",
    # Omega prognoses pseudo-thickness; for constant density it equals the
    # geometric layer thickness the Julia model uses.
    "layerThickness" => "PseudoThickness",
    "restingThickness" => "RefPseudoThickness",
    # state
    "normalVelocity" => "NormalVelocity", "ssh" => "SshCell",
    "relativeVorticity" => "RelVortVertex", "kineticEnergyCell" => "KineticEnergyCell",
    # tracers
    "temperature" => "Temperature", "salinity" => "Salinity",
    "tracer1" => "Debug1", "tracer2" => "Debug2", "tracer3" => "Debug3",
    # forcing
    "windStressZonal" => "SfcStressZonal", "windStressMeridional" => "SfcStressMeridional",
)

"""
    ModelDataset(ds)

Read-only view of an `NCDataset` that resolves MPAS-Ocean variable and dimension
names, falling back to their Omega equivalents. Supports `md["xCell"]`,
`haskey(md, "fCell")`, `md.dim["nCells"]`, `naming(md)` and `close(md)`.
"""
struct ModelDataset
    ds::NCDataset
end

struct ModelDims
    ds::NCDataset
end

"""Open `path` read-only as a [`ModelDataset`](@ref)."""
open_model_dataset(path::AbstractString) = ModelDataset(NCDataset(path, "r"))

_resolve(ds, name, map) = haskey(map, name) && !haskey(ds, name) ? map[name] : name

function Base.getindex(m::ModelDataset, name::AbstractString)
    ds = getfield(m, :ds)
    key = _resolve(ds, name, MPAS_TO_OMEGA_VARS)
    haskey(ds, key) || error("variable \"$name\" (or Omega \"$key\") not found in $(NCDatasets.path(ds))")
    return ds[key]
end

Base.haskey(m::ModelDataset, name::AbstractString) =
    haskey(getfield(m, :ds), _resolve(getfield(m, :ds), name, MPAS_TO_OMEGA_VARS))

function Base.getindex(d::ModelDims, name::AbstractString)
    dims = d.ds.dim
    haskey(dims, name) && return dims[name]
    alt = get(MPAS_TO_OMEGA_DIMS, name, name)
    haskey(dims, alt) || error("dimension \"$name\" (or Omega \"$alt\") not found")
    return dims[alt]
end

Base.haskey(d::ModelDims, name::AbstractString) =
    haskey(d.ds.dim, name) || haskey(d.ds.dim, get(MPAS_TO_OMEGA_DIMS, name, name))

Base.getproperty(m::ModelDataset, s::Symbol) =
    s === :dim ? ModelDims(getfield(m, :ds)) : getfield(m, s)

Base.close(m::ModelDataset) = close(getfield(m, :ds))

"""`:omega` if the file uses Omega names (has an `NCells` dimension), else `:mpas`."""
naming(m::ModelDataset) = haskey(getfield(m, :ds).dim, "NCells") ? :omega : :mpas

"""
    global_attrib(m, names, default)

First present global attribute among `names` (e.g. MPAS `on_a_sphere` vs Omega
`OnSphere`), or `default`.
"""
function global_attrib(m::ModelDataset, names, default)
    attrib = getfield(m, :ds).attrib
    for n in names
        haskey(attrib, n) && return attrib[n]
    end
    return default
end

"""
    read_first_time(var, nd)

Read an `nd`-dimensional field from NetCDF variable `var`, taking the first time
record if the variable also has a (trailing, in Julia order) time dimension.
"""
function read_first_time(var, nd::Int)
    a = Array(var)
    # fill values (e.g. Omega/Polaris inactive layers below the sea floor) -> 0
    if Missing <: eltype(a) && nonmissingtype(eltype(a)) !== Union{}
        a = coalesce.(a, zero(nonmissingtype(eltype(a))))
    end
    ndims(a) == nd && return a
    ndims(a) == nd + 1 || error("expected $nd or $(nd+1) dims, got size $(size(a))")
    return selectdim(a, ndims(a), 1) |> collect
end
