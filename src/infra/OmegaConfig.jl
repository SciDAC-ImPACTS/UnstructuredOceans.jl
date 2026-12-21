# Translate an Omega configuration (`omega.yml`, as written by Polaris for Omega)
# into the internal namelist/streams dictionaries the Julia model reads.
#
# The model historically consumed MPAS-Ocean-style sections (`time_management`,
# `time_integration`, `hmix_del2`, `forcing`, `streams.{mesh,input,output}`).
# An Omega yaml is mapped onto those same sections so the setup code is shared,
# and the Omega-only physics switches are kept verbatim under `omega` (the
# `Tendencies`, `Advection`, `ManufacturedSolution`, ... groups) for the newer
# terms to read. Option names follow Omega's `configs/Default.yml`.

# Omega's physical constants (Physical Constants Dictionary, pcd_const.h)
# (defined once in ocn/OmegaConstants.jl: Gravity = 9.80665, RhoSw = 1026.0)
const OMEGA_GRAVITY = OmegaConstants.Gravity   # standard_acceleration_of_gravity [m s^-2]
const OMEGA_RHO_SW  = OmegaConstants.RhoSw     # seawater_density_reference [kg m^-3]

"""Whether a loaded yaml dict is an Omega config (top-level `Omega:` group)."""
is_omega_config(d::AbstractDict) = haskey(d, "Omega")

_get(d::AbstractDict, path...; default=nothing) = begin
    cur = d
    for k in path
        (cur isa AbstractDict && haskey(cur, k)) || return default
        cur = cur[k]
    end
    cur
end

# Omega output frequency (Freq, FreqUnits) -> Dates.Period, or nothing if the
# stream never writes on a period (OnStartup / Never / AtTime ...).
function _omega_period(freq, units)
    u = lowercase(string(units))
    n = Int(freq)
    u in ("seconds", "second") && return Second(n)
    u in ("minutes", "minute") && return Minute(n)
    u in ("hours", "hour")     && return Hour(n)
    u in ("days", "day")       && return Day(n)
    u in ("months", "month")   && return Month(n)
    u in ("years", "year")     && return Year(n)
    return nothing
end

"""
    omega_interval_seconds(s) -> Float64

Seconds in an Omega `TimeInterval` string `"DDDD_hh:mm:ss[.frac]"` (or
`"hh:mm:ss[.frac]"`), keeping the fractional seconds Polaris writes for e.g.
`BtrTimeStep` (the generic timestamp parser drops them).
"""
function omega_interval_seconds(s::AbstractString)
    m = match(r"^\s*(?:(\d+)_)?(\d+):(\d+):(\d+(?:\.\d*)?)\s*$", s)
    m === nothing && error("Cannot parse Omega time interval \"$s\"")
    days = m.captures[1] === nothing ? 0 : parse(Int, m.captures[1])
    return 86400.0 * days + 3600.0 * parse(Int, m.captures[2]) +
           60.0 * parse(Int, m.captures[3]) + parse(Float64, m.captures[4])
end
omega_interval_seconds(x::Real) = Float64(x)

_omega_interval_string(x) = x isa AbstractString &&
    occursin(r"^\s*\d+:\d+:\d+(?:\.\d*)?\s*$", x) ? "0000_" * strip(x) : x

"""
    omega_to_internal(raw) -> (namelist::Dict, streams::Dict)

Build the internal (MPAS-style) namelist and streams dictionaries from a raw
Omega config dictionary `raw` (the parsed yaml, timestamps still strings).
"""
function omega_to_internal(raw::AbstractDict)
    O  = raw["Omega"]
    TI = _get(O, "TimeIntegration"; default=Dict{Any,Any}())
    T  = _get(O, "Tendencies"; default=Dict{Any,Any}())
    IO = _get(O, "IOStreams"; default=Dict{Any,Any}())

    # Omega TimeIntervals may omit the day field ("01:00:00", as Polaris writes
    # for the realistic_global tasks); give them one so they parse as
    # durations, not times of day
    for key in ("TimeStep",)
        haskey(TI, key) && (TI[key] = _omega_interval_string(TI[key]))
    end
    MSS = get(TI, "ModeSplitShare", nothing)
    MSS isa AbstractDict && haskey(MSS, "BtrTimeStep") &&
        (MSS["BtrTimeStep"] = _omega_interval_string(MSS["BtrTimeStep"]))
    get(TI, "StopType", "AtTime") == "AfterDuration" && haskey(TI, "StopCriterion") &&
        (TI["StopCriterion"] = _omega_interval_string(TI["StopCriterion"]))
    start_time = get(TI, "StartTime", "0001-01-01_00:00:00")
    stop_type  = get(TI, "StopType", "AtTime")
    stop_crit  = get(TI, "StopCriterion", "none")
    stop_time, run_duration = if stop_type == "AfterDuration"
        "none", stop_crit
    elseif stop_type == "AtTime"
        stop_crit, "none"
    else
        error("Omega StopType \"$stop_type\" is not supported (use AtTime or AfterDuration)")
    end

    namelist = Dict{Any,Any}(
        "time_management" => Dict{Any,Any}(
            "config_do_restart" => lowercase(string(get(TI, "StartType", "StartUp"))) != "startup",
            "config_start_time" => start_time,
            "config_stop_time" => stop_time,
            "config_run_duration" => run_duration,
            "config_restart_timestamp_name" => "Restart_timestamp",
            "config_calendar_type" => get(TI, "CalendarType", "No Leap"),
        ),
        "time_integration" => Dict{Any,Any}(
            "config_dt" => TI["TimeStep"],
            "config_time_integrator" => get(TI, "TimeStepper", "Forward-Backward"),
            "config_number_of_time_levels" => _get(O, "State", "NTimeLevels"; default=2),
        ),
        "hmix_del2" => Dict{Any,Any}(
            "config_use_mom_del2" => Bool(get(T, "VelDiffTendencyEnable", false)),
            "config_mom_del2" => Float64(get(T, "ViscDel2", 0.0)),
        ),
        "hmix_del4" => Dict{Any,Any}(
            "config_use_mom_del4" => Bool(get(T, "VelHyperDiffTendencyEnable", false)),
            "config_mom_del4" => Float64(get(T, "ViscDel4", 0.0)),
            "config_mom_del4_div_factor" => Float64(get(T, "DivFactor", 1.0)),
        ),
        "forcing" => Dict{Any,Any}(
            "config_use_bulk_wind_stress" => Bool(get(T, "SfcStressForcingTendencyEnable", false)),
        ),
        "constants" => Dict{Any,Any}(
            "config_gravity" => OMEGA_GRAVITY,
            "config_density" => OMEGA_RHO_SW,
        ),
        # Omega-only switches, read by the newer physics (see ModelOptions)
        "omega" => O,
    )

    # exact step lengths in seconds (before timestamp parsing truncates fractions),
    # used by the split-explicit stepper to count barotropic subcycles
    ti = namelist["time_integration"]
    TI["TimeStep"] isa AbstractString &&
        (ti["config_dt_seconds"] = omega_interval_seconds(TI["TimeStep"]))
    btr = _get(TI, "ModeSplitShare", "BtrTimeStep")
    btr isa Union{AbstractString,Real} && (ti["config_btr_dt_seconds"] = omega_interval_seconds(btr))

    mesh_file  = _get(IO, "HorzMeshIn", "Filename"; default="OmegaMesh.nc")
    input_file = _get(IO, "InitialState", "Filename"; default=mesh_file)
    hist       = _get(IO, "History"; default=Dict{Any,Any}())
    hist_file  = get(hist, "Filename", "output.nc")
    occursin('$', hist_file) &&
        error("History Filename templates (\"$hist_file\") are not supported yet")
    period = _omega_period(get(hist, "Freq", 1), get(hist, "FreqUnits", "Never"))
    # a stream that never writes on a period still gets one record at the end
    output_interval = isnothing(period) ? "none" : period

    vert_file = _get(IO, "InitialVertCoord", "Filename"; default=mesh_file)
    streams = Dict{Any,Any}(
        "mesh"  => Dict{Any,Any}("filename_template" => mesh_file),
        "vert_coord" => Dict{Any,Any}("filename_template" => vert_file),
        "input" => Dict{Any,Any}("filename_template" => input_file),
        "output" => Dict{Any,Any}(
            "filename_template" => hist_file,
            "output_interval" => output_interval,
            "reference_time" => start_time,
            "contents" => get(hist, "Contents", Any[]),
            "naming" => "omega",
            "if_exists" => lowercase(string(get(hist, "IfExists", "replace"))),
        ),
        # other history-like write streams (e.g. Polaris' HistoryBeforeRestart);
        # see `ExtraHistory` in OutPut.jl
        "extra_outputs" => omega_extra_outputs(IO),
    )
    forcing = _get(IO, "Forcing"; default=nothing)
    if forcing !== nothing && lowercase(string(get(forcing, "FreqUnits", "Never"))) != "never"
        streams["forcing"] = Dict{Any,Any}("filename_template" => forcing["Filename"])
    end
    return namelist, streams
end

"""
    omega_extra_outputs(IOStreams) -> Vector{Dict}

The Omega write streams other than `History` and `RestartWrite` that write on
a period (`FreqUnits` a time unit): name, filename, period, the optional
`UseStartEnd` window, contents and `IfExists`. Streams that never write
(`FreqUnits: Never`, e.g. Default.yml's Highfreq) are left out. Streams whose
alarm never rings inside their window during a run (e.g. Polaris' Highfreq,
June-July) write nothing, as in Omega.
"""
function omega_extra_outputs(IO::AbstractDict)
    out = Dict{Any,Any}[]
    for name in sort(collect(string.(keys(IO))))
        name in ("History", "RestartWrite") && continue
        st = IO[name]
        st isa AbstractDict || continue
        lowercase(string(get(st, "Mode", "read"))) == "write" || continue
        units = lowercase(string(get(st, "FreqUnits", "never")))
        units == "never" && continue
        period = _omega_period(get(st, "Freq", 1), units)
        period === nothing &&
            error("IOStreams.$name: FreqUnits \"$units\" is not supported for a history stream")
        # (a Filename template is an error only if the stream writes; see
        # `history_maybe_write!`)
        fname = string(get(st, "Filename", "$name.nc"))
        d = Dict{Any,Any}("name" => name, "filename" => fname, "interval" => period,
                          "contents" => get(st, "Contents", Any[]),
                          "if_exists" => lowercase(string(get(st, "IfExists", "fail"))))
        if Bool(get(st, "UseStartEnd", false))
            d["start_time"] = string(st["StartTime"])
            d["end_time"] = string(st["EndTime"])
        end
        push!(out, d)
    end
    return out
end

"""
    tracer_names(Config) -> Vector{String}

Omega tracer names in tracer-index order: the `Tracers` groups (`Base` first,
then the remaining groups alphabetically; Omega orders them by config
iteration), each group's names in order. Empty for MPAS-style configs.
"""
function tracer_names(Config)
    config_has(Config.namelist, "omega") || return String[]
    T = get(Config.namelist.dict["omega"], "Tracers", nothing)
    T isa AbstractDict || return String[]
    groups = sort(collect(keys(T)); by = g -> (string(g) == "Base" ? 0 : 1, string(g)))
    names = String[]
    for g in groups
        v = T[g]
        v === nothing && continue
        append!(names, string.(v))
    end
    return names
end

"""
    tracers_required(Config, nVertLevels=2) -> Bool

Whether the Omega config transports its tracers (horizontal advection on, or
vertical advection on with more than one layer), so the initial state must
contain them.
"""
function tracers_required(Config, nVertLevels::Integer=2)
    config_has(Config.namelist, "omega") || return false
    isempty(tracer_names(Config)) && return false
    T = get(Config.namelist.dict["omega"], "Tendencies", Dict())
    return Bool(get(T, "TracerHorzAdvTendencyEnable", true)) ||
           (nVertLevels > 1 && Bool(get(T, "TracerVertAdvTendencyEnable", true)))
end
