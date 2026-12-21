# Omega terms needed by the realistic_global tasks (Milestone 5), on the
# committed 16-cell, 100-layer Polaris ocean/column inputs:
#   - HorzMesh MeshScalingEnable (omega_mesh_scaling): the median cell width and
#     the per-edge del2/del4 factors, and the scaled del2/del4 terms (a uniform
#     factor c on the scaling is the same as c on the viscosity, bitwise);
#   - RayleighDamping: mapped into the implicit velocity mixing, errors when
#     Omega aborts, and the damping slows the flow;
#   - Omega time intervals without a day field ("01:00:00").
#
#   julia --project=<repo>/examples <repo>/test/ocn/omega_global/test_global_terms.jl
using Test
using Dates
using UnstructuredOceans

const UOG = UnstructuredOceans
const COLUMN = joinpath(@__DIR__, "..", "omega_layered", "inertial")

function column_dir(; edit=identity)
    tmp = mktempdir()
    for f in readdir(COLUMN)
        cp(joinpath(COLUMN, f), joinpath(tmp, f))
    end
    yml = joinpath(tmp, "omega.yml")
    write(yml, edit(read(yml, String)))
    return tmp
end

function setup(; edit=identity)
    cd(column_dir(; edit=edit)) do
        Setup, Diag, Tend, Prog = ocn_init("omega.yml")
        dt = [Dates.value(Millisecond(Setup.timeManager.timeStep)) / 1000]
        integ = UOG.integrator_from_config(Setup.config, dt[1])
        physics = ocn_physics(Setup.config, Setup.mesh)
        return Setup, Prog, Diag, Tend, physics.layered, integ, dt
    end
end

# a fixed horizontally varying part of the velocity, so that the horizontal
# mixing terms are not zero in the otherwise uniform column
function perturb!(Prog)
    nE = size(Prog.normalVelocity[end], 2)
    for lev in eachindex(Prog.normalVelocity)
        Prog.normalVelocity[lev] .+= 0.01 .* reshape(sin.(1.7 .* (1:nE)), 1, :)
    end
    return Prog
end

function run_steps!(L, Prog, Diag, Tend, mesh, dt, integ, n)
    perturb!(Prog)
    UOG.layered_init!(L, Prog, mesh, dt)
    for _ in 1:n
        UOG.layered_step!(L, dt, Prog, Diag, Tend, mesh, integ; simTime=zeros(1))
    end
    return Prog
end

const DEL2_ON = s -> replace(s, "VelDiffTendencyEnable: false" => "VelDiffTendencyEnable: true",
                                r"ViscDel2: [0-9.e+-]+" => "ViscDel2: 1.0e6")
const SCALING_ON = s -> replace(s, "MeshScalingEnable: false" => "MeshScalingEnable: true")

@testset "Omega mesh scaling" begin
    # a mesh with three cell areas: the median of 2 sqrt(A/π) and the per-edge
    # factor 2 sqrt((A0+A1)/2π) / median, cubed for del4
    HM = (PrimaryCells=(areaCell=[1.0, 4.0, 9.0, 16.0],),
          Edges=(cellsOnEdge=[1 2 3 1; 2 3 4 0],))
    s = UOG.omega_mesh_scaling(HM)
    w = 2 .* sqrt.([1.0, 4.0, 9.0, 16.0] ./ pi)
    med = 0.5 * (w[3] + w[2])                       # even count: mean of the middle two
    @test s.del2[1] == 2.0 * sqrt((1.0 + 4.0) / (2.0 * pi)) / med
    @test s.del4[2] == s.del2[2] * s.del2[2] * s.del2[2]
    @test s.del2[4] == 1.0 && s.del4[4] == 1.0      # boundary edge
    HM3 = (PrimaryCells=(areaCell=[1.0, 4.0, 9.0],), Edges=(cellsOnEdge=reshape([1, 2], 2, 1),))
    @test UOG.omega_mesh_scaling(HM3).del2[1] ==
          2.0 * sqrt(5.0 / (2.0 * pi)) / (2.0 * sqrt(4.0 / pi))   # odd count: the middle value

    # the column mesh: MeshScalingEnable builds the arrays, which are ~1 on the
    # uniform mesh
    Setup, Prog, Diag, Tend, L, integ, dt = setup(; edit=SCALING_ON ∘ DEL2_ON)
    @test L.a.meshScaling !== nothing
    @test maximum(abs.(L.a.meshScaling.del2 .- 1)) < 1e-12
    _, _, _, _, L0, _, _ = setup(; edit=DEL2_ON)
    @test L0.a.meshScaling === nothing

    # scaling c on every edge == viscosity times c (bitwise: (ν c) D vs (c ν) D)
    for (term, c) in ((:del2, 2.0), (:del4, 3.0))
        Sa, Pa, Da, Ta, La, ia, dta = setup(; edit=SCALING_ON ∘ DEL2_ON)
        La.a.meshScaling.del2 .= 1.0; La.a.meshScaling.del4 .= 1.0
        getfield(La.a.meshScaling, term) .= c
        run_steps!(La, Pa, Da, Ta, Sa.mesh, dta, ia, 2)
        Sb, Pb, Db, Tb, Lb, ib, dtb = setup(; edit=DEL2_ON)
        E = Sb.mesh.HorzMesh.Edges
        term === :del2 ? (E.momentumDel2[1] *= c) : (E.momentumDel4[1] *= c)
        run_steps!(Lb, Pb, Db, Tb, Sb.mesh, dtb, ib, 2)
        @test Pa.normalVelocity[end] == Pb.normalVelocity[end]
        @test Pa.tracers[end] == Pb.tracers[end]
        # and it does change the solution
        Sc, Pc, Dc, Tc, Lc, ic, dtc = setup(; edit=DEL2_ON)
        run_steps!(Lc, Pc, Dc, Tc, Sc.mesh, dtc, ic, 2)
        @test Pa.normalVelocity[end] != Pc.normalVelocity[end]
    end
end

const RAYLEIGH_ON = s -> replace(s, r"RayleighDamping:\n    Enable: false\n    DampingCoeff: [0-9.e+-]+" =>
                                     "RayleighDamping:\n    Enable: true\n    DampingCoeff: 1.0e-4")

@testset "Omega Rayleigh damping" begin
    Setup, Prog, Diag, Tend, L, integ, dt = setup(; edit=RAYLEIGH_ON)
    @test UOG.layered_options(L).rayleigh
    @test Array(L.a.dragParams)[2] == 1.0e-4
    run_steps!(L, Prog, Diag, Tend, Setup.mesh, dt, integ, 3)
    S0, P0, D0, T0, L0, i0, dt0 = setup()
    @test !UOG.layered_options(L0).rayleigh
    run_steps!(L0, P0, D0, T0, S0.mesh, dt0, i0, 3)
    # the linear drag reduces the kinetic energy of the inertial oscillation
    @test sum(abs2, Prog.normalVelocity[end]) < sum(abs2, P0.normalVelocity[end])
    # Omega aborts: Rayleigh damping without velocity vertical mixing, negative coefficient
    for bad in (s -> replace(RAYLEIGH_ON(s), "VelVertMixTendencyEnable: true" =>
                                              "VelVertMixTendencyEnable: false",
                             r"BottomDragTendency:\n      Enable: true" =>
                                 "BottomDragTendency:\n      Enable: false"),
                s -> replace(RAYLEIGH_ON(s), "DampingCoeff: 1.0e-4" => "DampingCoeff: -1.0e-4"))
        cd(column_dir(; edit=bad)) do
            Setup, _, _, _ = ocn_init("omega.yml")
            @test_throws ErrorException ocn_physics(Setup.config, Setup.mesh)
        end
    end
end

@testset "Omega time intervals without a day field" begin
    edit = s -> replace(s, "TimeStep: 0000_00:10:00.000" => "TimeStep: 00:10:00",
                           "StopCriterion: 0000_01:00:00.000" => "StopCriterion: 01:00:00",
                           "BtrTimeStep: 0000_00:00:30.000" => "BtrTimeStep: 00:00:30")
    cd(column_dir(; edit=edit)) do
        Setup, _, _, _ = ocn_init("omega.yml")
        clock = Setup.timeManager
        @test clock.timeStep == Second(600)
        @test clock.alarms["simulation_end"].ringTime == clock.startTime + Hour(1)
        ti = UOG.config_get(Setup.config.namelist, "time_integration")
        @test UOG.config_get(ti, "config_btr_dt_seconds") == 30.0
    end
end
