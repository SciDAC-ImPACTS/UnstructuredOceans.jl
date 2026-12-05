# Omega multilayer split-explicit dynamics (src/forward/omega_layered.jl) against
# real Omega e17561c output, on the Polaris ocean/column inputs:
#   inertial/                Coriolis, implicit bottom drag, del4, FCT tracer
#                            advection, FiniteVolume pressure gradient, shear and
#                            convective mixing; 6 steps (Omega's first record, 1 h)
#   vmix_stable_restoring/   surface stress, surface salinity restoring, vertical
#                            advection, shear and convective mixing, no pressure
#                            gradient or Coriolis; 144 steps (first record, 1 day)
# `omega_record.nc` holds that record of Omega's output.nc. Also checks that
# unported Omega switches still raise errors.
#
#   julia --project=<repo>/examples <repo>/test/ocn/omega_layered/test_layered.jl
using Test
using Dates
using NCDatasets
using UnstructuredOceans

const UOL = UnstructuredOceans
const LAYERED_DATA = @__DIR__

function layered_case_dir(case; edit=identity)
    tmp = mktempdir()
    src = joinpath(LAYERED_DATA, case)
    for f in readdir(src)
        cp(joinpath(src, f), joinpath(tmp, f))
    end
    yml = joinpath(tmp, "omega.yml")
    write(yml, edit(read(yml, String)))
    return tmp
end

"Run the model in `dir` as the driver does (CPU); returns the output path."
function run_layered(dir)
    cd(dir) do
        Setup, Diag, Tend, Prog = ocn_init("omega.yml")
        clock, simAlarm, outAlarm = ocn_init_alarms(Setup)
        dt = [Dates.value(Millisecond(Setup.timeManager.timeStep)) / 1000]
        integ = UOL.integrator_from_config(Setup.config, dt[1])
        physics = ocn_physics(Setup.config, Setup.mesh)
        @test haskey(physics, :layered)
        UOL.layered_init!(physics.layered, Prog, Setup.mesh, dt)
        ds = io_initialize(Setup, Prog; layered=physics.layered)
        ocn_run_loop(dt, Prog, Diag, Tend, Setup, integ, clock, simAlarm, outAlarm;
                     output_ds=ds, physics=physics, simTime=zeros(1), print_interval=10^6)
        io_finalize(ds)
    end
    return joinpath(dir, "output.nc")
end

@testset "Omega multilayer dynamics vs Omega e17561c" begin
    for (case, tol) in (("inertial", 1e-12), ("vmix_stable_restoring", 1e-11))
        @testset "$case" begin
            out = run_layered(layered_case_dir(case))
            ref = NCDataset(joinpath(LAYERED_DATA, case, "omega_record.nc"))
            ds = NCDataset(out)
            # one record per output interval, no initial record (as Omega)
            @test ds["time"].var[1] == ref.attrib["time"]
            for v in ("NormalVelocity", "PseudoThickness", "Temperature", "Salinity",
                      "GeomZMid", "SpecVol")
                haskey(ref, v) || continue
                a = Array(ref[v].var)
                b = Array(selectdim(Array(ds[v].var), ndims(ds[v]), 1))
                rel = maximum(abs.(a .- b)) / maximum(abs.(a))
                @info "$case $v" max_rel_diff_vs_omega = rel
                @test rel < tol
            end
            close(ds); close(ref)
        end
    end
end

@testset "Omega multilayer: unported switches raise errors" begin
    edits = [
        "RayleighDamping" => s -> replace(s, r"RayleighDamping:\n    Enable: false" =>
                                              "RayleighDamping:\n    Enable: true"),
        "KPP" => s -> replace(s, r"KPP:\n      Enable: false" => "KPP:\n      Enable: true"),
        "tracer del4" => s -> replace(s, "EddyDiff4: 0.0" => "EddyDiff4: 1.0e9"),
        "SfcTracerForcing" => s -> replace(s, "SfcTracerForcingTendencyEnable: false" =>
                                              "SfcTracerForcingTendencyEnable: true"),
        "Frazil" => s -> replace(s, "FrazilTendencyEnable: false" => "FrazilTendencyEnable: true"),
        "PV without KE" => s -> replace(s, "KETendencyEnable: true" => "KETendencyEnable: false"),
    ]
    for (what, edit) in edits
        dir = layered_case_dir("inertial"; edit=edit)
        cd(dir) do
            Setup, Diag, Tend, Prog = ocn_init("omega.yml")
            @test_throws ErrorException ocn_physics(Setup.config, Setup.mesh)
        end
    end
end
