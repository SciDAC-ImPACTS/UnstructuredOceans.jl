# Reverse-mode AD vs. central finite differences for the Omega terms added for
# the realistic_global tasks (Milestone 5), through whole multilayer
# split-explicit steps on the 16-cell, 100-layer Polaris ocean/column mesh
# (test/ocn/omega_layered/inertial) with del2 and del4 on:
#   - Rayleigh damping (implicit, in the velocity vertical mixing): d/d DampingCoeff;
#   - HorzMesh mesh scaling of del2/del4: d/d MeshScalingDel2 and MeshScalingDel4
#     (a non-uniform scaling, perturbed as a whole).
# The initial velocity gets a small fixed random part so that the horizontal
# mixing terms are not zero. L = sum(wU .* (u - u0)) + sum(wT .* (T - T0)).
#
#   julia --project=<repo>/examples <repo>/test/enzyme/test_Enzyme_omega_m5.jl
using Test
using Random
using Dates
using Enzyme
using UnstructuredOceans

const UOM = UnstructuredOceans
const COL = joinpath(@__DIR__, "..", "ocn", "omega_layered", "inertial")

function m5_setup(edit)
    tmp = mktempdir()
    for f in readdir(COL)
        cp(joinpath(COL, f), joinpath(tmp, f))
    end
    yml = joinpath(tmp, "omega.yml")
    write(yml, edit(read(yml, String)))
    cd(tmp) do
        Setup, Diag, Tend, Prog = ocn_init("omega.yml")
        dt = [Dates.value(Millisecond(Setup.timeManager.timeStep)) / 1000]
        integ = UOM.integrator_from_config(Setup.config, dt[1])
        physics = ocn_physics(Setup.config, Setup.mesh)
        return Setup.mesh, Prog, Diag, Tend, physics.layered, integ, dt
    end
end

function m5_loss(L, Prog, Diag, Tend, mesh, dt, simTime, integ, nsteps, u0, wU, T0, wT)
    UOM.layered_init!(L, Prog, mesh, dt)
    for _ in 1:nsteps
        UOM.layered_step!(L, dt, Prog, Diag, Tend, mesh, integ; simTime=simTime)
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

function get_param(L, field)
    field === :scale2 && return L.a.meshScaling.del2
    field === :scale4 && return L.a.meshScaling.del4
    return getfield(L.a, field)
end

function m5_loss_with(state, field, x, nsteps, wU, wT)
    mesh, Prog, Diag, Tend, L, integ, dt = deepcopy(state)
    get_param(L, field) .= x
    u0 = copy(Prog.normalVelocity[end]); T0 = copy(Prog.tracers[end])
    m5_loss(L, Prog, Diag, Tend, mesh, dt, zeros(1), integ, nsteps, u0, wU, T0, wT)
end

const M5_EDIT = s -> replace(s,
    r"RayleighDamping:\n    Enable: false\n    DampingCoeff: [0-9.e+-]+" =>
        "RayleighDamping:\n    Enable: true\n    DampingCoeff: 1.0e-4",
    "VelDiffTendencyEnable: false" => "VelDiffTendencyEnable: true",
    r"ViscDel2: [0-9.e+-]+" => "ViscDel2: 1.0e6",
    # strong enough on the 960 km cells for the del4 sensitivity to be well
    # above the finite-difference round-off (ν4 dt / dc^4 ≈ 7e-4)
    r"ViscDel4: [0-9.e+-]+" => "ViscDel4: 1.0e18",
    "MeshScalingEnable: false" => "MeshScalingEnable: true")

@testset "Enzyme reverse vs FD: Omega M5 terms (whole multilayer steps)" begin
    rng = MersenneTwister(5)
    state = m5_setup(M5_EDIT)
    mesh0, Prog0, Diag0, Tend0, L0, integ, dt = state
    # a non-uniform mesh scaling and a horizontally varying initial velocity
    L0.a.meshScaling.del2 .= 1 .+ 0.2 .* rand(rng, length(L0.a.meshScaling.del2))
    L0.a.meshScaling.del4 .= L0.a.meshScaling.del2 .^ 3
    for lev in eachindex(Prog0.normalVelocity)
        Prog0.normalVelocity[lev] .+= 0.01 .* (Prog0.normalVelocity[end] .!= 0) .*
            reshape(randn(MersenneTwister(7), size(Prog0.normalVelocity[end], 2)), 1, :)
    end
    nsteps = 2
    Mesh_, Prog, Diag, Tend, L, integ_, dt_ = deepcopy(state)
    u0 = copy(Prog.normalVelocity[end]); wU = randn(rng, size(u0))
    T0 = copy(Prog.tracers[end]); wT = randn(rng, size(T0))
    dL = Enzyme.make_zero(L); dProg = Enzyme.make_zero(Prog)
    autodiff(Reverse, m5_loss, Active, Duplicated(L, dL), Duplicated(Prog, dProg),
             Duplicated(Diag, Enzyme.make_zero(Diag)), Duplicated(Tend, Enzyme.make_zero(Tend)),
             Duplicated(Mesh_, Enzyme.make_zero(Mesh_)), Const(dt_),
             Duplicated(zeros(1), zeros(1)), Const(integ_), Const(nsteps), Const(u0),
             Const(wU), Const(T0), Const(wT))
    for (field, lbl) in ((:dragParams, "RayleighDampingCoeff"), (:scale2, "MeshScalingDel2"),
                         (:scale4, "MeshScalingDel4"))
        x0 = copy(get_param(L0, field))
        g = get_param(dL, field)
        # the Rayleigh coefficient alone; the scalings as a whole (x0 -> (1+ε) x0)
        d = field === :dragParams ? (z = zero(x0); z[2] = x0[2]; z) : copy(x0)
        gad = sum(g .* d)
        ε = 1e-4
        gfd = (m5_loss_with(state, field, x0 .+ ε .* d, nsteps, wU, wT) -
               m5_loss_with(state, field, x0 .- ε .* d, nsteps, wU, wT)) / (2ε)
        rel = abs(gad - gfd) / max(abs(gfd), 1e-300)
        @info "AD vs FD: d/d $lbl (relative)" g_ad = gad g_fd = gfd rel
        @test abs(gfd) > 0
        @test rel < 1e-5
    end
end
