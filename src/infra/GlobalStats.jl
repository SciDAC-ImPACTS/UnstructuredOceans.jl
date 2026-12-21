# ---------------------------------------------------------------------------
# Omega's GlobalStats analysis group (src/analysis, Omega e17561c), snapshot
# output only: at every SnapshotPeriod the spatial maximum, minimum, mean and
# standard deviation of each listed field, written to
# `<Filename>_<period>Instants` (e.g. Polaris realistic_global's
# global_stats_1DayInstants, which Polaris declares as an output of the forward
# step and reads in its global_stats and dynamic_adjustment steps).
#
#   SpatialMaxOp / SpatialMinOp  over the active layers (CellMask / EdgeMask)
#   SpatialMeanOp                sum(w x) / sum(w)
#   SpatialStdDevOp              sqrt(sum(w (x - mean)^2) / sum(w))
#   SpatialWeights               w = AreaCell * PseudoThickness on cells;
#                                dcEdge * dvEdge * (half the pseudo-thickness of
#                                each active neighbour cell) on edges
#
# Host-side diagnostics of the multilayer runs, outside the differentiated
# code. Sums are in cell (edge) order rather than Omega's reproducible global
# sum, so means can differ from Omega's in the last bits.
# ---------------------------------------------------------------------------

const _GS_STATS = ("Max", "Min", "Mean", "StdDev")

# CF metadata of the fields Polaris asks for (Omega's field attributes)
const _GS_META = Dict(
    "NormalVelocity" => ("m s-1", nothing),
    "PseudoThickness" => ("m", "cell_thickness"),
    "Temperature" => ("degree_C", "sea_water_conservative_temperature"),
    "Salinity" => ("g kg-1", "sea_water_absolute_salinity"),
    "KineticEnergyCell" => ("m2 s-2", "specific_kinetic_energy_of_sea_water"),
    "SshCell" => ("m", "sea_surface_height"),
)

mutable struct GlobalStatsWriter
    filename::String
    fields::Vector{String}
    stats::Vector{String}
    alarm::Any                         # RestartAlarm (Omega alarm semantics)
    ds::Union{Nothing,NCDataset}
    times::Vector{String}
end

# Omega TimeInterval strings of the analysis periods: "<n><Unit>" (1Day, 6Hours)
function _gs_period(s::AbstractString)
    m = match(r"^\s*(\d+)\s*([A-Za-z]+)\s*$", s)
    m === nothing && error("Analysis.GlobalStats: cannot parse the period \"$s\"")
    n = parse(Int, m.captures[1]); u = lowercase(m.captures[2])
    u = endswith(u, "s") ? u[1:end-1] : u
    u == "second" && return Second(n)
    u == "minute" && return Minute(n)
    u == "hour" && return Hour(n)
    u == "day" && return Day(n)
    error("Analysis.GlobalStats: period \"$s\" (only seconds to days are supported)")
end

"""
    global_stats_writer(Setup) -> GlobalStatsWriter or nothing

The GlobalStats analysis group of an Omega configuration (`Analysis.GlobalStats`
with `Enable: true`), with its snapshot alarm started from the clock start.
Temporal reductions (`ReductionPeriod`) and the other analysis groups (MOC,
MonthlyAverages) are not ported and raise an error.
"""
function global_stats_writer(Setup)
    O = get(Setup.config.namelist.dict, "omega", nothing)
    O === nothing && return nothing
    A = get(O, "Analysis", Dict())
    for g in ("MOC", "MonthlyAverages")
        Bool(get(get(A, g, Dict()), "Enable", false)) &&
            error("Omega options not yet supported by UnstructuredOceans.jl:\n  - Analysis.$g")
    end
    G = get(A, "GlobalStats", Dict())
    Bool(get(G, "Enable", false)) || return nothing
    isempty(get(G, "ReductionPeriod", Any[])) ||
        error("Omega options not yet supported by UnstructuredOceans.jl:\n" *
              "  - Analysis.GlobalStats.ReductionPeriod (temporal reductions)")
    snaps = string.(get(G, "SnapshotPeriod", Any[]))
    isempty(snaps) && return nothing
    length(snaps) == 1 ||
        error("Analysis.GlobalStats: more than one SnapshotPeriod ($snaps) is not supported")
    stats = string.(get(G, "SpatialStats", Any[]))
    for s in stats
        s in _GS_STATS || error("Analysis.GlobalStats: unknown SpatialStats entry $s")
    end
    clock = Setup.timeManager
    fname = string(get(G, "Filename", "global_stats")) * "_" * snaps[1] * "Instants"
    return GlobalStatsWriter(fname, string.(get(G, "Fields", Any[])), stats,
                             RestartAlarm(_gs_period(snaps[1]), clock.startTime, clock.currTime),
                             nothing, String[])
end

# (values, :cell or :edge) of a GlobalStats field, on the host
function _gs_field(name, P, L, names)
    name == "NormalVelocity" && return Array(P.normalVelocity[end]), :edge
    # horizontal fields: one "layer", weighted by the area (Omega's Horizontal
    # SpatialWeights), active where the top layer is
    name == "SshCell" && return reshape(Array(P.ssh[end]), 1, :), :horizontal
    name == "PseudoThickness" && return Array(P.layerThickness[end]), :cell
    i = findfirst(==(name), names)
    i === nothing || return Array(P.tracers[end])[i, :, :], :cell
    name == "KineticEnergyCell" && return Array(L.a.keCell), :cell
    for (_, list) in _LAYERED_FIELDS, (n, dims, _, _, getter) in list
        n == name && dims == ("NVertLayers", "NCells") && return Array(getter(L)), :cell
    end
    error("Analysis.GlobalStats: field $name is not available")
end

"""
    global_stats_values(x, space, h, mesh, layers) -> Dict(stat => value)

Omega's spatial statistics of `x` (layers × cells, layers × edges, or 1 × cells
for a horizontal field) with the SpatialWeights mass (or area) weights; `layers = (minLC, maxLC, minLEB, maxLET)` give the
active layers (CellMask, EdgeMask).
"""
function global_stats_values(x, space, h, mesh, layers)
    minLC, maxLC, minLEB, maxLET = layers
    area = mesh.areaCell; nC = length(area)
    N = size(x, 1)
    if space === :horizontal
        n = size(x, 2)
        active = (k, i) -> minLC[i] <= 1 <= maxLC[i]
        weight = (k, i) -> area[i]
    elseif space === :cell
        n = size(x, 2)
        active = (k, i) -> minLC[i] <= k <= maxLC[i]
        weight = (k, i) -> area[i] * h[k, i]
    else
        n = size(x, 2)
        coe = mesh.cellsOnEdge; dc = mesh.dcEdge; dv = mesh.dvEdge
        active = (k, e) -> minLEB[e] <= k <= maxLET[e]
        weight = (k, e) -> begin
            th = 0.0
            for j in 1:2
                c = coe[j, e]
                (1 <= c <= nC && minLC[c] <= k <= maxLC[c]) && (th += 0.5 * h[k, c])
            end
            (dc[e] * dv[e]) * th
        end
    end
    mx = -Inf; mn = Inf; ws = 0.0; vs = 0.0
    for i in 1:n, k in 1:N
        active(k, i) || continue
        v = x[k, i]
        mx = max(mx, v); mn = min(mn, v)
        w = weight(k, i)
        ws += w; vs += w * v
    end
    mean = vs / ws
    ds = 0.0
    for i in 1:n, k in 1:N
        active(k, i) || continue
        d = x[k, i] - mean
        ds += weight(k, i) * (d * d)
    end
    return Dict("Max" => mx, "Min" => mn, "Mean" => mean, "StdDev" => sqrt(ds / ws))
end

function _gs_define!(g::GlobalStatsWriter, Setup)
    clock = Setup.timeManager
    ds = NCDataset(g.filename, "c"; format=:netcdf5_64bit_data)
    ds.attrib["Conventions"] = "CF-1.8"
    defDim(ds, "time", Inf)
    defDim(ds, "Scalar", 1)
    start = Dates.format(clock.startTime, "yyyy-mm-dd HH:MM:SS")
    defVar(ds, "time", Float64, ("time",); fillvalue=_FILL_REAL,
           attrib=["units" => "seconds since $start", "calendar" => "noleap",
                   "long_name" => "time", "standard_name" => "time",
                   "valid_min" => 0.0, "valid_max" => 1.0e20])
    method = Dict("Max" => "maximum", "Min" => "minimum", "Mean" => "mean",
                  "StdDev" => "standard_deviation")
    for f in g.fields, s in g.stats
        units, std = get(_GS_META, f, ("", nothing))
        long = s == "StdDev" ? "Standard deviation of $f" :
               "Spatial $(method[s]) of $f"
        attrib = Pair{String,Any}["cell_methods" => "area: depth: $(method[s])",
                                  "long_name" => long]
        std === nothing || push!(attrib, "standard_name" => std)
        isempty(units) || push!(attrib, "units" => units)
        push!(attrib, "valid_max" => floatmax(Float64))
        push!(attrib, "valid_min" => s == "StdDev" ? 0.0 : -floatmax(Float64))
        defVar(ds, "$(f)_Spatial$(s)", Float64, ("Scalar", "time"); fillvalue=_FILL_REAL,
               attrib=attrib)
    end
    g.ds = ds
    return ds
end

function history_maybe_write!(g::GlobalStatsWriter, Setup, Prog; layered=nothing)
    now = Setup.timeManager.currTime
    restart_alarm_ringing(g.alarm, now) || return nothing
    restart_alarm_reset!(g.alarm, now)
    layered === nothing &&
        error("Analysis.GlobalStats is only supported for the multilayer (Omega) dynamics")
    L = layered; a = L.a
    P = Adapt.adapt_structure(KA.CPU(), Prog)
    HM = Adapt.adapt(Array, Setup.mesh.HorzMesh)
    mesh = (areaCell=HM.PrimaryCells.areaCell, cellsOnEdge=HM.Edges.cellsOnEdge,
            dcEdge=HM.Edges.dcEdge, dvEdge=HM.Edges.dvEdge)
    layers = (Array(a.minLC), Array(a.maxLC), Array(a.minLEB), Array(a.maxLET))
    h = Array(P.layerThickness[end])
    names = tracer_names(Setup.config)
    ds = g.ds === nothing ? _gs_define!(g, Setup) : g.ds
    frame = ds.dim["time"] + 1
    ds["time"][frame] = Float64(Dates.value(Second(now - Setup.timeManager.startTime)))
    for f in g.fields
        x, space = _gs_field(f, P, L, names)
        vals = global_stats_values(x, space, h, mesh, layers)
        for s in g.stats
            ds["$(f)_Spatial$(s)"][1, frame] = vals[s]
        end
    end
    t = omega_time_string(now)
    ds.attrib["SimulationTime$(length(g.times))"] = t
    push!(g.times, t)
    ds.attrib["SimulationTime"] = t
    NCDatasets.sync(ds)
    return nothing
end

history_finalize!(g::GlobalStatsWriter) = (g.ds === nothing || close(g.ds); g.ds = nothing; nothing)
