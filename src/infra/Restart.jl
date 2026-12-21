# ---------------------------------------------------------------------------
# Omega-compatible restart I/O (Milestone 5)
# ---------------------------------------------------------------------------
#
# Mirrors Omega e17561c:
#   ocn/OceanInit.cpp      ocnInit: StartType StartUp reads InitialState;
#                          Continue/Branch read RestartRead (with the global
#                          `SimulationTime` attribute), reset the clock to that
#                          time and the end alarm (resetEndAlarm); Hybrid reads
#                          the restart but keeps StartTime
#   ocn/OceanRun.cpp       IOStream::writeAll after every step (RestartWrite
#                          writes when its alarm rings)
#   infra/IOStream.cpp     buildFilename ($Y $M $D $h $m $s $S tokens), the
#                          pointer file (UsePointerFile/PointerFilename), the
#                          `time` variable (seconds since the clock start) and
#                          the SimulationTime global attribute
#   ocn/OceanState.cpp,    the "Restart" field group: NormalVelocity,
#   ocn/Tracers.cpp,       PseudoThickness, every tracer, SurfacePressure and,
#   ocn/VertCoord.cpp      for the split-explicit steppers, NormalBaroclinicVelocity,
#                          NormalBarotropicVelocity and BarotropicPressureAnomaly,
#                          and for RungeKutta4 its provisional state
#                          (NormalVelocityProvisDefault, PseudoThicknessProvisDefault)
#   timeStepping/*         prepareFirstStep(ReadRestart): the auxiliary state is
#                          recomputed from the restart state; the split-explicit
#                          steppers keep the barotropic velocity and pressure
#                          anomaly read from the file instead of re-splitting
#
# The file also carries `SshCell` (not in Omega's Restart group), which the
# Julia single-layer steppers keep as a prognostic diagnostic. Restart I/O is
# host-side and outside any differentiated code.

"""
    RestartConfig

The restart settings of an Omega configuration (`TimeIntegration.StartType`,
`IOStreams.RestartRead` and `IOStreams.RestartWrite`), built by
[`omega_restart_config`](@ref).

- `startType`: `:startup`, `:continue`, `:branch` or `:hybrid`.
- `readTemplate` / `readPointer`: the RestartRead filename template and, when
  `UsePointerFile` is true, the pointer file that names the restart to read.
- `writeTemplate` / `writePointer`: the same for RestartWrite.
- `writeInterval`: the RestartWrite period (`nothing` if it never writes on a
  period); `writeOnStartup` / `writeOnShutdown`: Omega's `OnStartup` /
  `OnShutdown` frequency units.
- `writeIfExists`: `"replace"` (the default) or `"fail"`.
"""
struct RestartConfig
    startType::Symbol
    readTemplate::String
    readPointer::Union{Nothing,String}
    writeTemplate::String
    writePointer::Union{Nothing,String}
    writeInterval::Union{Nothing,Dates.Period}
    writeOnStartup::Bool
    writeOnShutdown::Bool
    writeIfExists::String
end

"""Whether a run reads its initial state from a restart file."""
restart_reads(r::RestartConfig) = r.startType !== :startup
restart_reads(::Nothing) = false

"""Whether a continuation resets the clock to the restart time (Continue/Branch)."""
restart_continues(r::RestartConfig) = r.startType === :continue || r.startType === :branch

function _start_type(s)
    k = lowercase(replace(string(s), "-" => "", "_" => "", " " => ""))
    k == "startup" && return :startup
    k == "continue" && return :continue
    k == "branch" && return :branch
    k == "hybrid" && return :hybrid
    k == "coupled" && error("StartType Coupled is only valid for coupled runs (Omega aborts)")
    error("Unknown Omega TimeIntegration.StartType \"$s\"")
end

function _stream_get(st, key, default)
    st isa AbstractDict || return default
    v = get(st, key, default)
    return v === nothing ? default : v
end

"""
    omega_restart_config(Config) -> RestartConfig or nothing

The restart settings of an Omega configuration (`nothing` for MPAS-style
configs). The raw (unparsed) Omega groups are kept in `Config.namelist["omega"]`.
"""
function omega_restart_config(Config)
    config_has(Config.namelist, "omega") || return nothing
    O = Config.namelist.dict["omega"]
    TI = get(O, "TimeIntegration", Dict())
    IOS = get(O, "IOStreams", Dict())
    rr = get(IOS, "RestartRead", nothing)
    rw = get(IOS, "RestartWrite", nothing)
    startType = _start_type(get(TI, "StartType", "StartUp"))

    readTemplate = string(_stream_get(rr, "Filename", "restart.\$Y-\$M-\$D_\$h.\$m.\$s.nc"))
    readPointer = Bool(_stream_get(rr, "UsePointerFile", false)) ?
                  string(_stream_get(rr, "PointerFilename", "ocn.pointer")) : nothing
    writeTemplate = string(_stream_get(rw, "Filename", "restart.\$Y-\$M-\$D_\$h.\$m.\$s.nc"))
    writePointer = Bool(_stream_get(rw, "UsePointerFile", false)) ?
                   string(_stream_get(rw, "PointerFilename", "ocn.pointer")) : nothing

    units = lowercase(string(_stream_get(rw, "FreqUnits", "never")))
    freq = _stream_get(rw, "Freq", 1)
    interval = rw === nothing ? nothing : _omega_period(freq, units)
    onStartup = units == "onstartup"
    onShutdown = units == "onshutdown"
    if rw !== nothing && interval === nothing && !(units in ("never", "onstartup", "onshutdown"))
        error("RestartWrite FreqUnits \"$units\" is not supported (use a period, " *
              "OnStartup, OnShutdown or Never)")
    end
    Bool(_stream_get(rw, "UseStartEnd", false)) &&
        error("RestartWrite UseStartEnd = true is not supported")
    ifExists = lowercase(string(_stream_get(rw, "IfExists", "replace")))
    ifExists in ("replace", "fail") ||
        error("RestartWrite IfExists \"$ifExists\" is not supported (replace or fail)")
    return RestartConfig(startType, readTemplate, readPointer, writeTemplate, writePointer,
                         interval, onStartup, onShutdown, ifExists)
end

"""
    omega_build_filename(template, t::DateTime) -> String

Omega `IOStream::buildFilename`: replace `\$Y` (year, at least 4 digits),
`\$M`, `\$D`, `\$h`, `\$m`, `\$s` (2 digits), `\$S` (seconds of the day, 5
digits) and `\$SimTime` with the fields of `t`. Each token is replaced once, as
in Omega.
"""
function omega_build_filename(template::AbstractString, t::DateTime)
    f = String(template)
    pad(x, n) = lpad(string(x), n, '0')
    simtime = Dates.format(t, "yyyy-mm-dd_HH:MM:SS")
    for tok in ("\$SimTime", "\$Simtime", "\$simtime", "\$SIMTIME")
        if occursin(tok, f)
            f = replace(f, tok => simtime; count=1)
            break
        end
    end
    secday = Dates.hour(t) * 3600 + Dates.minute(t) * 60 + Dates.second(t)
    for (tok, val) in (("\$Y", pad(Dates.year(t), 4)), ("\$M", pad(Dates.month(t), 2)),
                       ("\$D", pad(Dates.day(t), 2)), ("\$h", pad(Dates.hour(t), 2)),
                       ("\$m", pad(Dates.minute(t), 2)), ("\$s", pad(Dates.second(t), 2)),
                       ("\$S", pad(secday, 5)))
        f = replace(f, tok => val; count=1)
    end
    return f
end

"""Omega's `SimulationTime` string: `TimeInstant::getString(4, 0, "_")`."""
omega_time_string(t::DateTime) = Dates.millisecond(t) == 0 ?
    Dates.format(t, "yyyy-mm-dd_HH:MM:SS") :
    Dates.format(t, "yyyy-mm-dd_HH:MM:SS.sss")   # (Omega drops the fraction)

"""
    restart_read_filename(r::RestartConfig, t::DateTime) -> String

The file RestartRead opens at clock time `t` (the configured StartTime): the
name in the pointer file when `UsePointerFile` is set, otherwise the template
filled in at `t`.
"""
function restart_read_filename(r::RestartConfig, t::DateTime)
    if r.readPointer !== nothing
        isfile(r.readPointer) || error("restart pointer file $(r.readPointer) not found")
        return strip(first(split(read(r.readPointer, String))))
    end
    return omega_build_filename(r.readTemplate, t)
end

"""
    restart_input_filename(Config) -> String

The restart file a Continue/Branch/Hybrid run reads its state from, at the
configured start time.
"""
function restart_input_filename(Config)
    r = omega_restart_config(Config)
    restart_reads(r) || error("the configuration does not read a restart (StartType StartUp)")
    t0 = config_get(config_get(Config.namelist, "time_management"), "config_start_time")
    fn = restart_read_filename(r, t0)
    isfile(fn) || error("restart file $fn not found (RestartRead at $(omega_time_string(t0)))")
    return fn
end

# ---------------------------------------------------------------------------
# Restart alarm (Omega Alarm semantics: rings once the clock reaches or passes
# the ring time; after a write the next ring time is the first multiple of the
# interval past the current time, counted from the clock start)
# ---------------------------------------------------------------------------
mutable struct RestartAlarm
    interval::Dates.Period
    ringTime::DateTime
end

function RestartAlarm(interval::Dates.Period, start::DateTime, now::DateTime)
    t = start + interval
    while t <= now
        t += interval
    end
    return RestartAlarm(interval, t)
end

restart_alarm_ringing(a::RestartAlarm, now::DateTime) = now >= a.ringTime
function restart_alarm_reset!(a::RestartAlarm, now::DateTime)
    while a.ringTime <= now
        a.ringTime += a.interval
    end
    return a
end

"""
    RestartWriter(r::RestartConfig, clock)

The RestartWrite stream of a run: its alarm, started from the clock start time
and positioned after the current time (Omega creates stream alarms when the
streams are initialized, before a restart resets the clock, and they ring at
the first multiple of the interval at or after the current time).
"""
mutable struct RestartWriter
    config::RestartConfig
    alarm::Union{Nothing,RestartAlarm}
    pendingStartup::Bool
end

function RestartWriter(r::RestartConfig, clock)
    alarm = r.writeInterval === nothing ? nothing :
            RestartAlarm(r.writeInterval, clock.startTime, clock.currTime)
    return RestartWriter(r, alarm, r.writeOnStartup)
end

"""
    restart_writes_before(r::RestartConfig, start, stop) -> Bool

Whether the RestartWrite stream writes during a run from `start` to `stop`.
"""
function restart_writes_before(r::RestartConfig, start::DateTime, stop::DateTime)
    (r.writeOnStartup || r.writeOnShutdown) && return true
    r.writeInterval === nothing && return false
    return start + r.writeInterval <= stop
end

"""
    history_initial_record(Config, clock, stopTime) -> Bool

Whether the History file starts with a record of the initial state. Omega never
writes one; the Julia single-layer runs always have (and Polaris accepts both).
It is left out whenever restarts are involved (the run reads a restart, or
writes one before it ends), so that a restarted and a continuous run write the
same records, as Polaris' restart tasks compare record by record.
"""
function history_initial_record(Config, clock, stopTime)
    r = omega_restart_config(Config)
    r === nothing && return true
    restart_reads(r) && return false
    return !restart_writes_before(r, clock.startTime, stopTime)
end

# ---------------------------------------------------------------------------
# Writing
# ---------------------------------------------------------------------------

# the Omega TimeStepper name, lower case without separators
function _omega_stepper(Config)
    config_has(Config.namelist, "omega") || return ""
    TI = get(Config.namelist.dict["omega"], "TimeIntegration", Dict())
    return lowercase(replace(string(get(TI, "TimeStepper", "")), "-" => "", "_" => "", " " => ""))
end

# whether the configuration runs a split (barotropic/baroclinic) stepper and so
# carries Omega's mode-split restart fields
_mode_split(Config) = _omega_stepper(Config) == "splitexplicitrk2"

"""
    restart_write(fname, Setup, Prog, t; layered=nothing, ifexists="replace")

Write Omega's Restart field group at clock time `t` to `fname` (one record of a
`time` dimension, as Omega writes it). `Prog.*[end]` is the state; with the
multilayer dynamics, `layered` provides the surface pressure, the barotropic
pressure anomaly and the baroclinic velocity.
"""
function restart_write(fname::AbstractString, Setup, Prog; layered=nothing,
                       time::DateTime=Setup.timeManager.currTime, ifexists="replace")
    clock = Setup.timeManager
    Mesh = Setup.mesh
    nC = Mesh.HorzMesh.PrimaryCells.nCells
    nE = Mesh.HorzMesh.Edges.nEdges
    nV = Mesh.VertMesh.nVertLevels
    if isfile(fname)
        ifexists == "fail" && error("restart file $fname exists (RestartWrite IfExists = fail)")
        rm(fname)
    end
    u = Array(Prog.normalVelocity[end])
    h = Array(Prog.layerThickness[end])
    ssh = Array(Prog.ssh[end])
    tr = Array(Prog.tracers[end])
    names = tracer_names(Setup.config)

    # CDF-5, the format Omega writes its restarts in (PIO with PnetCDF), so that
    # Omega reads them with its default IO type
    NCDataset(fname, "c"; format=:netcdf5_64bit_data) do ds
        ds.attrib["Conventions"] = "CF-1.8"
        ds.attrib["source"] = "UnstructuredOceans.jl"
        ds.attrib["SimulationTime"] = omega_time_string(time)
        defDim(ds, "time", Inf)
        defDim(ds, "NCells", nC)
        defDim(ds, "NEdges", nE)
        defDim(ds, "NVertLayers", nV)
        start = omega_time_string(clock.startTime)
        defVar(ds, "time", Float64, ("time",);
               attrib=["units" => "seconds since $(replace(start, '_' => ' '))",
                       "calendar" => "noleap", "long_name" => "time"])
        ds["time"][1] = Dates.value(Millisecond(time - clock.startTime)) / 1000
        def(name, data, dims, units, long) = begin
            defVar(ds, name, Float64, (dims..., "time");
                   attrib=["units" => units, "long_name" => long])
            if ndims(data) == 1
                ds[name][:, 1] = data
            else
                ds[name][:, :, 1] = data
            end
        end
        def("NormalVelocity", u, ("NVertLayers", "NEdges"), "m s-1",
            "Velocity component normal to edge")
        def("PseudoThickness", h, ("NVertLayers", "NCells"), "m", "Pseudo thickness")
        size(tr, 1) == length(names) || error("tracer names $names do not match $(size(tr, 1)) tracers")
        for (l, name) in enumerate(names)
            def(name, tr[l, :, :], ("NVertLayers", "NCells"), "", "tracer $name")
        end
        sfcP = layered === nothing ? zeros(nC) : Array(layered.a.sfcP)
        def("SurfacePressure", sfcP, ("NCells",), "Pa", "Surface pressure")
        if _mode_split(Setup.config)
            ubtr = Array(Prog.normalBarotropicVelocity[end])
            if layered === nothing
                ubcl = u .- reshape(ubtr, 1, :)
                bpa = OL_RHOG .* ssh
            else
                ubcl = Array(layered.a.uBclNext)
                bpa = Array(layered.a.btrPANext)
            end
            def("NormalBaroclinicVelocity", ubcl, ("NVertLayers", "NEdges"), "m s-1",
                "Baroclinic velocity component normal to edge")
            def("NormalBarotropicVelocity", ubtr, ("NEdges",), "m s-1",
                "Barotropic velocity component normal to edge")
            def("BarotropicPressureAnomaly", bpa, ("NCells",), "Pa",
                "Barotropic pressure anomaly")
        end
        if _omega_stepper(Setup.config) == "rungekutta4"
            # RungeKutta4Stepper's provisional state (OceanState "ProvisDefault")
            # is also in Omega's Restart group; it is scratch that the next
            # stage overwrites, written here as the current state
            def("NormalVelocityProvisDefault", u, ("NVertLayers", "NEdges"), "m s-1",
                "Velocity component normal to edge")
            def("PseudoThicknessProvisDefault", h, ("NVertLayers", "NCells"), "m",
                "Pseudo-thickness of layer at cell center")
        end
        def("SshCell", ssh, ("NCells",), "m", "Sea surface height (UnstructuredOceans.jl)")
    end
    return fname
end

"""
    restart_maybe_write!(w::RestartWriter, Setup, Prog; layered=nothing, final=false)

IOStream::write for RestartWrite after a step: write when the alarm rings (or
on startup / at shutdown when so configured), then update the pointer file.
"""
function restart_maybe_write!(w::RestartWriter, Setup, Prog; layered=nothing, final=false)
    r = w.config
    now = Setup.timeManager.currTime
    due = w.pendingStartup ||
          (w.alarm !== nothing && restart_alarm_ringing(w.alarm, now)) ||
          (final && r.writeOnShutdown)
    due || return nothing
    w.pendingStartup = false
    w.alarm === nothing || restart_alarm_reset!(w.alarm, now)
    fname = omega_build_filename(r.writeTemplate, now)
    dir = dirname(fname)
    isempty(dir) || mkpath(dir)
    restart_write(fname, Setup, Prog; layered=layered, ifexists=r.writeIfExists)
    if r.writePointer !== nothing
        open(r.writePointer, "w") do io
            println(io, fname)
        end
    end
    println("Wrote restart ", fname)
    return fname
end

# ---------------------------------------------------------------------------
# Reading
# ---------------------------------------------------------------------------

function _read_var(ds, name, nd)
    haskey(ds, name) || return nothing
    return Array{Float64}(MPASMesh.read_first_time(ds[name], nd))
end

"""
    restart_read!(Setup, Prog; layered=nothing) -> DateTime

Finish a restart start (ocnInit for StartType Continue/Branch/Hybrid). The
prognostic state was already read from the restart file by
`PrognosticVars(config, mesh)`; this reads the remaining Restart fields
(the split-explicit barotropic velocity and, for the multilayer dynamics,
SurfacePressure and BarotropicPressureAnomaly), and for Continue/Branch sets
the clock to the file's `SimulationTime` and resets the end alarm
(TimeStepper::resetEndAlarm) and the output alarm. Returns the clock time.
"""
function restart_read!(Setup, Prog; layered=nothing)
    Config = Setup.config
    r = omega_restart_config(Config)
    restart_reads(r) || return Setup.timeManager.currTime
    fname = restart_input_filename(Config)
    println("Reading restart ", fname)
    clock = Setup.timeManager
    ds = MPASMesh.open_model_dataset(fname)
    raw = getfield(ds, :ds)
    try
        if restart_continues(r)
            haskey(raw.attrib, "SimulationTime") ||
                error("restart file $fname has no SimulationTime attribute")
            tstr = string(raw.attrib["SimulationTime"])
            t = datetime_from_string(String(strip(tstr)))
            t isa DateTime || error("cannot parse SimulationTime \"$tstr\" in $fname")
            _restart_set_clock!(Config, clock, t)
        end
        if _mode_split(Config)
            ubtr = _read_var(raw, "NormalBarotropicVelocity", 1)
            ubtr === nothing && error("split-explicit restart needs NormalBarotropicVelocity in $fname")
            for lev in eachindex(Prog.normalBarotropicVelocity)
                copyto!(Prog.normalBarotropicVelocity[lev], ubtr)
            end
        end
        if layered !== nothing
            sfcP = _read_var(raw, "SurfacePressure", 1)
            sfcP === nothing || copyto!(layered.a.sfcP, sfcP)
            # (the multilayer RungeKutta4 and ForwardBackward steppers carry no
            # barotropic state)
            if _mode_split(Config)
                bpa = _read_var(raw, "BarotropicPressureAnomaly", 1)
                bpa === nothing && error("split-explicit restart needs BarotropicPressureAnomaly in $fname")
                copyto!(layered.a.btrPACur, bpa)
                copyto!(layered.a.btrPANext, bpa)
            end
        end
    finally
        close(ds)
    end
    return clock.currTime
end

# Continue/Branch: the clock moves to the restart time; an AfterDuration run
# stops `duration` after it (resetEndAlarm), and the periodic output alarm is
# moved past it
function _restart_set_clock!(Config, clock, t::DateTime)
    t < clock.startTime && error("restart time $(omega_time_string(t)) precedes StartTime " *
                                 omega_time_string(clock.startTime))
    set_current_time!(clock, t)
    tm = config_get(Config.namelist, "time_management")
    dur = config_get(tm, "config_run_duration")
    endAlarm = clock.alarms["simulation_end"]
    if dur != "none"
        endAlarm.ringTime = t + dur
    end
    endAlarm.ringing = false
    out = clock.alarms["outputAlarm"]
    while out.ringTime <= t
        out.ringTimePrev = out.ringTime
        out.ringTime += out.ringInterval
    end
    out.ringing = false
    return clock
end

"""
    restart_sim_time(clock) -> Float64

Seconds from the clock start (the configured StartTime) to the current time:
Omega's elapsed simulation time (`SimTime - StartTime`) used by time-dependent
terms, which after a Continue restart starts from the restart time.
"""
restart_sim_time(clock) = Dates.value(Millisecond(clock.currTime - clock.startTime)) / 1000
