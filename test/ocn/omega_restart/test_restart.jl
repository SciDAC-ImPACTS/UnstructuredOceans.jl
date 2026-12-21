# Omega-compatible restart I/O (src/infra/Restart.jl): a run restarted halfway
# from its own restart file must be bitwise identical to the continuous run, as
# Polaris' restart tasks require. Both cases use the committed Polaris
# ocean/column inertial inputs (16 cells):
#   layered/       100 layers, SplitExplicitRK2 multilayer dynamics (the restart
#                  carries the barotropic velocity and pressure anomaly)
#   layered_rk4/   100 layers, the multilayer RungeKutta4 stepper
#   single_layer/  the same column collapsed to one layer, RungeKutta4 with
#                  advected temperature and salinity
# Also checks the restart file contents and the Omega filename template.
#
#   julia --project=<repo>/examples <repo>/test/ocn/omega_restart/test_restart.jl
using Test
using Dates
using NCDatasets
using UnstructuredOceans

const UOR = UnstructuredOceans
const INERTIAL = joinpath(@__DIR__, "..", "omega_layered", "inertial")

# the driver (defines `ocn_run`)
include(joinpath(pkgdir(UnstructuredOceans), "src", "driver", "mpas_ocean.jl"))

function copy_case(src)
    tmp = mktempdir()
    for f in readdir(src)
        cp(joinpath(src, f), joinpath(tmp, f))
    end
    return tmp
end

# the inertial column collapsed to one layer (column sums of the thickness,
# thickness-weighted velocity and tracers)
function single_layer_case()
    dir = copy_case(INERTIAL)
    NCDataset(joinpath(INERTIAL, "vert_coord.nc")) do vc
        rm(joinpath(dir, "vert_coord.nc"))
        NCDataset(joinpath(dir, "vert_coord.nc"), "c") do ds
            nC = vc.dim["NCells"]
            defDim(ds, "NCells", nC); defDim(ds, "NVertLayers", 1)
            ref = Array(vc["RefPseudoThickness"].var)
            defVar(ds, "RefPseudoThickness", sum(ref; dims=1), ("NVertLayers", "NCells"))
            defVar(ds, "MinLayerCell", ones(Int32, nC), ("NCells",))
            defVar(ds, "MaxLayerCell", ones(Int32, nC), ("NCells",))
            defVar(ds, "BottomGeomDepth", Array(vc["BottomGeomDepth"].var), ("NCells",))
            defVar(ds, "VertCoordMovementWeights", [1.0], ("NVertLayers",))
        end
    end
    NCDataset(joinpath(INERTIAL, "init.nc")) do src
        rm(joinpath(dir, "init.nc"))
        NCDataset(joinpath(dir, "init.nc"), "c") do ds
            nC = src.dim["NCells"]; nE = src.dim["NEdges"]
            defDim(ds, "NCells", nC); defDim(ds, "NEdges", nE); defDim(ds, "NVertLayers", 1)
            defDim(ds, "time", Inf)
            h = Array(src["PseudoThickness"].var)[:, :, 1]
            H = sum(h; dims=1)
            u = Array(src["NormalVelocity"].var)[:, :, 1]
            uc = sum(u; dims=1) ./ size(u, 1)
            defVar(ds, "PseudoThickness", reshape(H, 1, nC, 1), ("NVertLayers", "NCells", "time"))
            defVar(ds, "NormalVelocity", reshape(uc, 1, nE, 1), ("NVertLayers", "NEdges", "time"))
            for n in ("Temperature", "Salinity")
                t = Array(src[n].var)[:, :, 1]
                defVar(ds, n, reshape(sum(t .* h; dims=1) ./ H, 1, nC, 1),
                       ("NVertLayers", "NCells", "time"))
            end
        end
    end
    yml = joinpath(dir, "omega.yml")
    s = read(yml, String)
    s = replace(s, "TimeStepper: SplitExplicitRK2" => "TimeStepper: RungeKutta4",
                   "EosType: linear" => "EosType: constant",
                   "EosType: teos10" => "EosType: constant",
                   r"BottomDragTendency:\n      Enable: true" => "BottomDragTendency:\n      Enable: false",
                   "PressureGradTendencyEnable: true" => "PressureGradTendencyEnable: false",
                   "SSHTendencyEnable: false" => "SSHTendencyEnable: true",
                   "SurfaceTracerRestoringEnable: true" => "SurfaceTracerRestoringEnable: false",
                   "TracerDiffTendencyEnable: true" => "TracerDiffTendencyEnable: false",
                   "TracerHyperDiffTendencyEnable: true" => "TracerHyperDiffTendencyEnable: false",
                   "TimeStep: 0000_00:10:00.000" => "TimeStep: 0000_00:01:00.000")
    write(yml, s)
    return dir
end

# Polaris-style restart edits (polaris/tasks/ocean/cosine_bell/restart/forward.yaml):
# restarts every second into ../restarts, history once per run
function restart_yaml(s; start, duration, hist_s, continue_run)
    s = replace(s, r"StartType: \w+" => "StartType: " * (continue_run ? "Continue" : "StartUp"),
                   r"StartTime: 0001-01-01_00:00:00\n" => "StartTime: $start\n",
                   r"StopType: \w+\n    StopCriterion: [^\n]+" =>
                       "StopType: AfterDuration\n    StopCriterion: $duration")
    rr = r"    RestartRead:\n(?:      [^\n]*\n)+?    RestartWrite:\n(?:      [^\n]*\n)+?    History:\n"
    s = replace(s, rr => """
    RestartRead:
      UsePointerFile: false
      Filename: ../restarts/rst.\$Y-\$M-\$D_\$h.\$m.\$s.nc
      Mode: read
      Precision: double
      Freq: 1
      FreqUnits: OnStartup
      UseStartEnd: false
      Contents:
      - Restart
    RestartWrite:
      UsePointerFile: false
      Filename: ../restarts/rst.\$Y-\$M-\$D_\$h.\$m.\$s.nc
      Mode: write
      IfExists: replace
      Precision: double
      Freq: 1
      FreqUnits: seconds
      UseStartEnd: false
      Contents:
      - Restart
    History:
""")
    s = replace(s, r"(    History:\n(?:      [^\n]*\n)*?)      Freq: 1\n      FreqUnits: Hours" =>
                   SubstitutionString("\\1      Freq: $hist_s\n      FreqUnits: seconds"))
    return s
end

# the 100-layer column with the multilayer RungeKutta4 stepper (no barotropic
# state in the restart)
function layered_rk4_case()
    dir = copy_case(INERTIAL)
    yml = joinpath(dir, "omega.yml")
    write(yml, replace(read(yml, String), "TimeStepper: SplitExplicitRK2" => "TimeStepper: RungeKutta4"))
    return dir
end

function run_in(dir, yml)
    write(joinpath(dir, "omega.yml"), yml)
    cd(() -> ocn_run("omega.yml"), dir)
    return joinpath(dir, "output.nc")
end

function compare_files(f1, f2; vars=nothing)
    maxd = 0.0; n = 0
    NCDataset(f1) do a
        NCDataset(f2) do b
            for v in (vars === nothing ? keys(a) : vars)
                v == "time" && continue
                haskey(b, v) || error("$v missing in $f2")
                A = Array(a[v].var); B = Array(b[v].var)
                @test size(A) == size(B)
                size(A) == size(B) || continue
                d = maximum(abs.(A .- B); init=0.0)
                maxd = max(maxd, d); n += 1
            end
        end
    end
    return maxd, n
end

@testset "Omega restart: restarted run == continuous run (bitwise)" begin
    for (case, mkdir_case, dt, nsteps) in (("layered", () -> copy_case(INERTIAL), 600, 6),
                                          ("layered_rk4", layered_rk4_case, 600, 6),
                                          ("single_layer", single_layer_case, 60, 10))
        @testset "$case" begin
            base = mkdir_case()
            yml0 = read(joinpath(base, "omega.yml"), String)
            half = nsteps ÷ 2
            fmt(s) = Dates.format(DateTime(1, 1, 1) + Second(s), "yyyy-mm-dd_HH:MM:SS")
            dur(s) = "0000_" * Dates.format(DateTime(1, 1, 1) + Second(s), "HH:MM:SS")
            full = joinpath(base, "full_run"); mkpath(full)
            rest = joinpath(base, "restart_run"); mkpath(rest)
            # the restart run has no initial-state file, as the continued
            # stages of Polaris realistic_global/dynamic_adjustment
            for f in ("mesh.nc", "vert_coord.nc", "init.nc", "forcing.nc")
                isfile(joinpath(base, f)) || continue
                for d in (f == "init.nc" ? (full,) : (full, rest))
                    cp(joinpath(base, f), joinpath(d, f))
                end
            end
            out_full = run_in(full, restart_yaml(yml0; start=fmt(0), duration=dur(nsteps * dt),
                                                 hist_s=nsteps * dt, continue_run=false))
            rdir = joinpath(base, "restarts")
            @test isfile(joinpath(rdir, "rst.0001-01-01_$(Dates.format(DateTime(1,1,1)+Second(half*dt), "HH.MM.SS")).nc"))
            # the full run's last restart, kept aside before the restart run replaces it
            last = joinpath(rdir, "rst.0001-01-01_$(Dates.format(DateTime(1,1,1)+Second(nsteps*dt), "HH.MM.SS")).nc")
            cp(last, joinpath(base, "rst_full_last.nc"))
            out_rest = run_in(rest, restart_yaml(yml0; start=fmt(half * dt), duration=dur(half * dt),
                                                 hist_s=half * dt, continue_run=true))
            NCDataset(out_full) do a
                NCDataset(out_rest) do b
                    # one record each, at the end of the run (no initial record)
                    @test a.dim["time"] == 1
                    @test b.dim["time"] == 1
                    if case == "single_layer"
                        # the History Eos group of a constant EOS, from which
                        # Polaris derives layerThickness
                        @test all(Array(a["SpecVol"].var) .== 1.0 / 1026.0)
                        @test all(Array(a["SpecVolDCt"].var) .== 0.0)
                    end
                end
            end
            d, n = compare_files(out_full, out_rest)
            @info "$case output.nc" n_vars = n max_abs_diff = d
            @test n >= 3
            @test d == 0.0
            d, n = compare_files(joinpath(base, "rst_full_last.nc"), last)
            @info "$case restart file at the end" n_vars = n max_abs_diff = d
            @test d == 0.0
            NCDataset(last) do ds
                @test ds.attrib["SimulationTime"] == fmt(nsteps * dt)
                for v in ("NormalVelocity", "PseudoThickness", "Temperature", "Salinity",
                          "SurfacePressure")
                    @test haskey(ds, v)
                end
                if case in ("single_layer", "layered_rk4")     # RungeKutta4's provisional state
                    @test haskey(ds, "NormalVelocityProvisDefault")
                    @test haskey(ds, "PseudoThicknessProvisDefault")
                end
                if case == "layered"
                    for v in ("NormalBarotropicVelocity", "NormalBaroclinicVelocity",
                              "BarotropicPressureAnomaly")
                        @test haskey(ds, v)
                    end
                elseif case == "layered_rk4"
                    @test !haskey(ds, "BarotropicPressureAnomaly")
                end
            end
        end
    end
end

# Polaris realistic_global/restart: the full run also writes its history up to
# the restart to a second stream (HistoryBeforeRestart, UseStartEnd); the
# restart run starts from a copy of that file and appends to it (IfExists
# append), keeping the full run's StartTime so that the time axis continues
@testset "Omega restart: history appended across a restart" begin
    base = copy_case(INERTIAL)
    yml0 = read(joinpath(base, "omega.yml"), String)
    dt, nsteps = 600, 6
    full = joinpath(base, "full_run"); rest = joinpath(base, "restart_run")
    for d in (full, rest)
        mkpath(d)
        for f in ("mesh.nc", "vert_coord.nc", "init.nc", "forcing.nc")
            cp(joinpath(base, f), joinpath(d, f))
        end
    end
    before = """
    HistoryBeforeRestart:
      UsePointerFile: false
      Filename: output_before_restart.nc
      FileFreq: 9999
      FileFreqUnits: Years
      Mode: write
      IfExists: append
      Precision: double
      Freq: $dt
      FreqUnits: seconds
      UseStartEnd: true
      StartTime: 0001-01-01_00:00:00
      EndTime: 0001-01-01_00:35:00
      Contents:
      - State
      - GeomZMid
      - Tracers
      - Eos
    HighfreqTemplate:
      UsePointerFile: false
      Filename: ocn.hifreq.\$Y-\$M.nc
      Mode: write
      IfExists: append
      Precision: single
      Freq: 10
      FreqUnits: days
      UseStartEnd: true
      StartTime: 0001-06-01_00:00:00
      EndTime: 0001-07-31_00:00:00
      Contents:
      - Tracers
"""
    y = restart_yaml(yml0; start="0001-01-01_00:00:00", duration="0000_01:00:00",
                     hist_s=dt, continue_run=false)
    y = replace(y, "    History:\n" => before * "    History:\n"; count=1)
    out_full = run_in(full, y)
    @test isfile(joinpath(full, "output_before_restart.nc"))
    # a templated stream whose window is not reached writes nothing (Polaris' Highfreq)
    @test !any(startswith("ocn.hifreq"), readdir(full))
    cp(joinpath(full, "output_before_restart.nc"), joinpath(rest, "output.nc"))
    y = restart_yaml(yml0; start="0001-01-01_00:00:00", duration="0000_00:30:00",
                     hist_s=dt, continue_run=true)
    # read the halfway restart by name, as the Polaris task does
    y = replace(y, "Filename: ../restarts/rst.\$Y-\$M-\$D_\$h.\$m.\$s.nc\n      Mode: read" =>
                   "Filename: ../restarts/rst.0001-01-01_00.30.00.nc\n      Mode: read")
    out_rest = run_in(rest, y)
    NCDataset(out_full) do a
        NCDataset(out_rest) do b
            NCDataset(joinpath(full, "output_before_restart.nc")) do c
                @test a["time"].var[:] == Float64.(dt .* (1:nsteps))
                @test b["time"].var[:] == a["time"].var[:]
                @test c["time"].var[:] == Float64.(dt .* (1:3))
            end
        end
    end
    d, n = compare_files(out_full, out_rest)
    @info "appended history" n_vars = n max_abs_diff = d
    @test n >= 5
    @test d == 0.0
end

@testset "Omega restart filename template" begin
    t = DateTime(12, 3, 4, 5, 6, 7)
    @test UOR.omega_build_filename("rst.\$Y-\$M-\$D_\$h.\$m.\$s.nc", t) == "rst.0012-03-04_05.06.07.nc"
    @test UOR.omega_build_filename("a.\$S.nc", t) == "a.18367.nc"
    @test UOR.omega_build_filename("h.\$Y-\$M.nc", t) == "h.0012-03.nc"
end
