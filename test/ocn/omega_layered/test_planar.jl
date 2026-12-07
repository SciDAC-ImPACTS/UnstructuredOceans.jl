# Omega multilayer dynamics on planar meshes (Milestone 4) against real Omega
# e17561c output:
#   barotropic_channel/   Polaris ocean/planar/barotropic_channel/short inputs
#                         (40 cells x 3 layers, walls, columns of 2 and 3
#                         layers, constant EOS, PV, del2, surface stress), run
#                         for 1 h with SplitExplicitRK2 (Polaris' own setting),
#                         RungeKutta4 and Forward-Backward (dt 15 s each);
#                         `omega_record_<stepper>.nc` is Omega's record at 1 h
#   hpg_salinity/         Polaris ocean/column/horiz_press_grad/salinity_gradient
#                         forward_1km_finite_volume: one Forward-Backward step,
#                         TEOS-10, FiniteVolume pressure gradient with a partial
#                         bottom layer; Omega's NormalVelocityTend
# Inactive layers (Omega fill values) are not compared.
#
#   julia --project=<repo>/examples <repo>/test/ocn/omega_layered/test_planar.jl
using Test
using Dates
using NCDatasets
using UnstructuredOceans

const UOP = UnstructuredOceans
const PLANAR_DATA = @__DIR__

function planar_case_dir(case; edit=identity)
    tmp = mktempdir()
    src = joinpath(PLANAR_DATA, case)
    for f in readdir(src)
        startswith(f, "omega_record") && continue
        cp(joinpath(src, f), joinpath(tmp, f))
    end
    yml = joinpath(tmp, "omega.yml")
    write(yml, edit(read(yml, String)))
    return tmp
end

function run_planar(dir)
    cd(dir) do
        Setup, Diag, Tend, Prog = ocn_init("omega.yml")
        clock, simAlarm, outAlarm = ocn_init_alarms(Setup)
        dt = [Dates.value(Millisecond(Setup.timeManager.timeStep)) / 1000]
        integ = UOP.integrator_from_config(Setup.config, dt[1])
        physics = ocn_physics(Setup.config, Setup.mesh)
        @test haskey(physics, :layered)
        UOP.layered_init!(physics.layered, Prog, Setup.mesh, dt)
        ds = io_initialize(Setup, Prog; layered=physics.layered)
        ocn_run_loop(dt, Prog, Diag, Tend, Setup, integ, clock, simAlarm, outAlarm;
                     output_ds=ds, physics=physics, simTime=zeros(1), print_interval=10^6)
        io_finalize(ds)
        return physics.layered
    end
end

"max relative difference to Omega's record over the active entries"
function rel_vs_omega(ref, ds, v)
    a = Array(ref[v].var)
    b = Array(selectdim(Array(ds[v].var), ndims(ds[v]), 1))
    m = abs.(a) .< 1e30
    return maximum(abs.(a[m] .- b[m])) / maximum(abs.(a[m]))
end

const BTC_STEPPERS = (
    ("se", identity, 1e-14),
    ("rk4", s -> replace(s, "TimeStepper: SplitExplicitRK2" => "TimeStepper: RungeKutta4"), 1e-11),
    ("fb", s -> replace(s, "TimeStepper: SplitExplicitRK2" => "TimeStepper: Forward-Backward"), 1e-13))

@testset "Omega multilayer, planar: barotropic_channel vs Omega e17561c" begin
    one_hour(s) = replace(s, "StopCriterion: 0000_02:00:00.000" => "StopCriterion: 0000_01:00:00.000")
    for (name, edit, tol) in BTC_STEPPERS
        @testset "$name" begin
            dir = planar_case_dir("barotropic_channel"; edit=one_hour ∘ edit)
            L = run_planar(dir)
            @test UOP.layered_options(L).stepper === Symbol(name)
            ref = NCDataset(joinpath(PLANAR_DATA, "barotropic_channel", "omega_record_$name.nc"))
            ds = NCDataset(joinpath(dir, "output.nc"))
            @test ds["time"].var[1] == ref.attrib["time"]
            for v in ("NormalVelocity", "PseudoThickness", "Temperature", "Salinity")
                rel = rel_vs_omega(ref, ds, v)
                @info "barotropic_channel $name $v" max_rel_diff_vs_omega = rel
                @test rel <= tol
            end
            close(ds); close(ref)
        end
    end
end

@testset "Omega multilayer, planar: horiz_press_grad (Forward-Backward) vs Omega e17561c" begin
    dir = planar_case_dir("hpg_salinity")
    run_planar(dir)
    ref = NCDataset(joinpath(PLANAR_DATA, "hpg_salinity", "omega_record.nc"))
    ds = NCDataset(joinpath(dir, "output.nc"))
    for v in ("NormalVelocityTend", "PressureMid", "GeomZMid", "SpecVol")
        rel = rel_vs_omega(ref, ds, v)
        @info "hpg_salinity $v" max_rel_diff_vs_omega = rel
        @test rel <= 1e-14
    end
    # Omega writes its 0-based layer indices
    @test ds["MinLayerCell"].var[:, 1] == [0, 0]
    close(ds); close(ref)
end

@testset "Omega multilayer, planar: configuration" begin
    # merry_go_round-like RK4 configs (tracer transport only) keep the M2 path
    dir = planar_case_dir("barotropic_channel"; edit=s -> begin
        s = replace(s, "TimeStepper: SplitExplicitRK2" => "TimeStepper: RungeKutta4")
        for k in ("PressureGradTendencyEnable", "VelVertMixTendencyEnable",
                  "TracerVertMixTendencyEnable", "ThicknessVertAdvTendencyEnable",
                  "VelocityVertAdvTendencyEnable")
            s = replace(s, "$k: true" => "$k: false")
        end
        s
    end)
    cd(dir) do
        Config = UOP.config_read("omega.yml")
        @test !UOP.omega_layered_config(Config, 3)
        # ... and that path keeps refusing columns of different depths
        @test_throws ErrorException ocn_init("omega.yml")
    end
    # unported multilayer stepper and switches raise errors
    for edit in (s -> replace(s, "TimeStepper: SplitExplicitRK2" => "TimeStepper: RungeKutta2"),
                 s -> replace(replace(s, "TimeStepper: SplitExplicitRK2" => "TimeStepper: RungeKutta4"),
                              "SSHTendencyEnable: false" => "SSHTendencyEnable: true"),
                 s -> replace(s, "MeshScalingEnable: false" => "MeshScalingEnable: true"))
        dir = planar_case_dir("barotropic_channel"; edit=edit)
        cd(dir) do
            Setup, _, _, _ = ocn_init("omega.yml")
            @test UOP.omega_layered_config(Setup.config, Setup.mesh.VertMesh.nVertLevels)
            @test_throws ErrorException ocn_physics(Setup.config, Setup.mesh)
        end
    end
end
