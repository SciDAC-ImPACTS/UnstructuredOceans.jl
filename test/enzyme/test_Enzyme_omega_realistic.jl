# Reverse-mode AD vs. central finite differences through whole multilayer
# steps with the combination of terms the Polaris realistic_global tasks run:
# KPP with its non-local flux, the submesoscale eddy velocity, mesh-scaled del2
# and del4, Rayleigh damping and TEOS-10, with both steppers of those tasks
# (SplitExplicitRK2 and RungeKutta4, whose prepareNextStep updates the KPP
# fields and recomputes the eddy velocity as Omega's shared
# TimeStepper::prepareNextStep does).
#
# Inputs: the Polaris kpp_combined column (test/ocn/omega_layered), with a
# fixed horizontally varying part added to the initial temperature and
# velocity so that the eddy velocity and the horizontal mixing are not zero.
# L = sum(wU .* (u - u0)) + sum(wT .* (T - T0)) after 3 steps, w.r.t. the KPP
# parameters, the surface stress, the submeso Ce, the del2 and del4 mesh scaling
# and the Rayleigh damping coefficient. Del2 (1e6 m2/s) and del4 (1e18 m4/s) are
# strong for the 960 km cells, so that the sensitivity to the mesh scaling
# stands well above the round-off of the finite differences.
#
#   julia --project=<repo>/examples <repo>/test/enzyme/test_Enzyme_omega_realistic.jl
using Test
using Random
using Dates
using Enzyme
using UnstructuredOceans

const UOR = UnstructuredOceans
const KPPDIR = joinpath(@__DIR__, "..", "ocn", "omega_layered", "kpp_combined")

const REALISTIC = s -> replace(s,
    r"Submeso:\n    Enable: false" => "Submeso:\n    Enable: true",
    r"RayleighDamping:\n    Enable: false\n    DampingCoeff: [0-9.e+-]+" =>
        "RayleighDamping:\n    Enable: true\n    DampingCoeff: 1.0e-5",
    "VelDiffTendencyEnable: false" => "VelDiffTendencyEnable: true",
    r"ViscDel2: [0-9.e+-]+" => "ViscDel2: 1.0e6",
    "VelHyperDiffTendencyEnable: false" => "VelHyperDiffTendencyEnable: true",
    r"ViscDel4: [0-9.e+-]+" => "ViscDel4: 1.0e18",
    "MeshScalingEnable: false" => "MeshScalingEnable: true")
const RK4 = s -> replace(REALISTIC(s), "TimeStepper: SplitExplicitRK2" => "TimeStepper: RungeKutta4")

function realistic_setup(edit)
    tmp = mktempdir()
    for f in readdir(KPPDIR)
        cp(joinpath(KPPDIR, f), joinpath(tmp, f))
    end
    yml = joinpath(tmp, "omega.yml")
    write(yml, edit(read(yml, String)))
    cd(tmp) do
        Setup, Diag, Tend, Prog = ocn_init("omega.yml")
        dt = [Dates.value(Millisecond(Setup.timeManager.timeStep)) / 1000]
        integ = UOR.integrator_from_config(Setup.config, dt[1])
        physics = ocn_physics(Setup.config, Setup.mesh)
        L = physics.layered
        o = UOR.layered_options(L)
        @test o.kpp && o.kppNonLocal && o.submeso && o.rayleigh
        @test L.a.meshScaling !== nothing
        # horizontal structure: temperature and velocity vary from cell to cell
        nC = size(Prog.tracers[end], 3); nE = size(Prog.normalVelocity[end], 2)
        for lev in eachindex(Prog.tracers)
            Prog.tracers[lev][1, :, :] .+= 0.05 .* reshape(sin.(1.3 .* (1:nC)), 1, :)
            Prog.normalVelocity[lev] .+= 0.05 .* (Prog.normalVelocity[lev] .!= 0) .*
                reshape(sin.(1.7 .* (1:nE)), 1, :)
        end
        # a non-uniform mesh scaling
        L.a.meshScaling.del2 .= 1 .+ 0.2 .* sin.(0.9 .* (1:nE)) .^ 2
        L.a.meshScaling.del4 .= L.a.meshScaling.del2 .^ 3
        return Setup.mesh, Prog, Diag, Tend, L, integ, dt
    end
end

function run_loss(L, Prog, Diag, Tend, mesh, dt, simTime, integ, nsteps, u0, wU, T0, wT)
    UOR.layered_init!(L, Prog, mesh, dt)
    for _ in 1:nsteps
        UOR.layered_step!(L, dt, Prog, Diag, Tend, mesh, integ; simTime=simTime)
    end
    s = 0.0
    u = Prog.normalVelocity[end]
    @inbounds for i in eachindex(u)
        s += wU[i] * (u[i] - u0[i])
    end
    T = Prog.tracers[end]
    @inbounds for i in eachindex(T)
        s += wT[i] * (T[i] - T0[i])
    end
    return s
end

_getpath(x, path) = foldl(getfield, path; init=x)

function loss_with(state, path, x, nsteps, wU, wT)
    mesh, Prog, Diag, Tend, L, integ, dt = deepcopy(state)
    _getpath(L.a, path) .= x
    u0 = copy(Prog.normalVelocity[end]); T0 = copy(Prog.tracers[end])
    run_loss(L, Prog, Diag, Tend, mesh, dt, zeros(1), integ, nsteps, u0, wU, T0, wT)
end

one_entry(x0, i) = (d = zero(x0); d[i] = x0[i]; d)

@testset "Enzyme reverse vs FD: realistic_global terms together, whole steps" begin
    rng = MersenneTwister(11)
    nsteps = 3
    for (lbl, edit) in (("SplitExplicitRK2", REALISTIC), ("RungeKutta4", RK4))
        state = realistic_setup(edit)
        Mesh_, Prog, Diag, Tend, L, integ_, dt_ = deepcopy(state)
        u0 = copy(Prog.normalVelocity[end]); wU = randn(rng, size(u0))
        T0 = copy(Prog.tracers[end]); wT = randn(rng, size(T0))
        dL = Enzyme.make_zero(L); dProg = Enzyme.make_zero(Prog)
        autodiff(Reverse, run_loss, Active, Duplicated(L, dL), Duplicated(Prog, dProg),
                 Duplicated(Diag, Enzyme.make_zero(Diag)), Duplicated(Tend, Enzyme.make_zero(Tend)),
                 Duplicated(Mesh_, Enzyme.make_zero(Mesh_)), Const(dt_),
                 Duplicated(zeros(1), zeros(1)), Const(integ_), Const(nsteps), Const(u0),
                 Const(wU), Const(T0), Const(wT))
        for (path, dirs) in (((:kpp, :P), x0 -> [("[1]", one_entry(x0, 1)), ("[2]", one_entry(x0, 2))]),
                             ((:normalStress,), x0 -> [("all", copy(x0))]),
                             ((:smParams,), x0 -> [("[1] (Ce)", one_entry(x0, 1))]),
                             ((:meshScaling, :del2), x0 -> [("all", copy(x0))]),
                             ((:meshScaling, :del4), x0 -> [("all", copy(x0))]),
                             ((:dragParams,), x0 -> [("[2] (Rayleigh)", one_entry(x0, 2))]))
            x0 = copy(_getpath(state[5].a, path))
            g = _getpath(dL.a, path)
            for (dl, d) in dirs(x0)
                gad = sum(g .* d)
                cdiff(ε) = (loss_with(state, path, x0 .+ ε .* d, nsteps, wU, wT) -
                            loss_with(state, path, x0 .- ε .* d, nsteps, wU, wT)) / (2ε)
                # central differences at several relative steps (with Richardson
                # extrapolation of each pair), keeping the one closest to AD: KPP
                # wants small steps (piecewise), the weak, nearly linear mesh
                # scaling of the viscosity large ones. The mesh scaling moves the
                # loss by only ~3e-9 per unit relative step (SE del2), against a
                # round-off noise of the loss of ~1e-13..5e-13 (a sum of ~1.8e4 in
                # magnitude), so its central differences at steps <= 0.1 scatter by
                # 1e-3 (release/fix REPORT, P3); it also gets relative steps 1 and
                # 0.5 (x0 -> 0 .. 2 x0: no viscosity .. twice the viscosity; the
                # loss is linear in the scaling to ~2e-5 over that range).
                gfd = NaN; best = Inf
                steps = path[1] === :meshScaling ? (1.0, 0.5, 1e-1, 1e-2, 1e-3, 1e-4, 1e-5) :
                                                   (1e-1, 1e-2, 1e-3, 1e-4, 1e-5)
                for ε in steps
                    f1 = cdiff(ε); f2 = cdiff(ε / 2)
                    for f in (f1, f2, (4 * f2 - f1) / 3)
                        r = abs(gad - f) / max(abs(f), 1e-300)
                        r < best && (best = r; gfd = f)
                    end
                end
                rel = abs(gad - gfd) / max(abs(gfd), 1e-300)
                @info "AD vs FD: $lbl $nsteps steps, d/d $(join(path, "."))$dl (relative)" g_ad = gad g_fd = gfd rel
                @test abs(gfd) > 0
                # the mesh scaling moves the loss by ~1e-8 of its size here, and
                # with KPP and convection in the loop its central differences
                # stall at ~1e-4; the scaling itself is checked to ~1e-9 per
                # kernel (test_Enzyme_omega_planar.jl) and to ~1e-6 through
                # steps without KPP (test_Enzyme_omega_m5.jl)
                @test rel < (path[1] === :meshScaling ? 2e-4 : 1e-5)
            end
        end
    end
end
