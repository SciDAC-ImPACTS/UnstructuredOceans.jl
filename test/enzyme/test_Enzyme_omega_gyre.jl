# Reverse-mode AD vs. central finite differences for a single-layer
# SplitExplicitRK2 Omega configuration on the multilayer (OmegaLayered) path:
# the Polaris barotropic_gyre (munk/free-slip, 100 km; test/enzyme/polaris_sw/
# gyre_100km) without the Julia-only `ShallowWaterSplitExplicit` key, i.e. the
# path the driver takes for it since the parity2 change (Omega's barotropic
# subcycle in pressure units, FiniteVolume pressure gradient plus barotropic
# anomaly gradient, surface stress / MeanPseudoThickEdge). Also checks the key
# selects the shallow-water stepper.
#
# Whole steps: L = sum(wU .* (u - u0)) + sum(wH .* (h - h0)) w.r.t. the surface
# stress (as a whole) and the initial pseudo-thickness (a random direction).
#
#   julia --project=<testenv> test/enzyme/test_Enzyme_omega_gyre.jl
using Test
using Random
using Dates
using Enzyme
using UnstructuredOceans

const UOG = UnstructuredOceans
const GDATA = joinpath(@__DIR__, "polaris_sw", "gyre_100km")

function gyre_dir(; sw=false)
    tmp = mktempdir()
    for f in readdir(GDATA)
        cp(joinpath(GDATA, f), joinpath(tmp, f))
    end
    yml = joinpath(tmp, "omega.yml")
    s = read(yml, String)
    sw || (s = replace(s, "ShallowWaterSplitExplicit: true" => "ShallowWaterSplitExplicit: false"))
    write(yml, s)
    return tmp
end

function gsetup(; sw=false)
    cd(gyre_dir(; sw=sw)) do
        Setup, Diag, Tend, Prog = ocn_init("omega.yml")
        dt = [Dates.value(Millisecond(Setup.timeManager.timeStep)) / 1000]
        integ = UOG.integrator_from_config(Setup.config, dt[1])
        physics = ocn_physics(Setup.config, Setup.mesh)
        return Setup.mesh, Prog, Diag, Tend, get(physics, :layered, nothing), integ, dt
    end
end

function grun_loss(L, Prog, Diag, Tend, mesh, dt, simTime, integ, nsteps, u0, wU, h0, wH)
    UOG.layered_init!(L, Prog, mesh, dt)
    for _ in 1:nsteps
        UOG.layered_step!(L, dt, Prog, Diag, Tend, mesh, integ; simTime=simTime)
    end
    s = 0.0
    u = Prog.normalVelocity[end]
    @inbounds for i in eachindex(u)
        s += wU[i] * (u[i] - u0[i])
    end
    h = Prog.layerThickness[end]
    @inbounds for i in eachindex(h)
        s += wH[i] * (h[i] - h0[i])
    end
    return s
end

function gloss_with(state, which, x, nsteps, u0, wU, h0, wH)
    mesh, Prog, Diag, Tend, L, integ, dt = deepcopy(state)
    if which === :normalStress
        L.a.normalStress .= x
    else
        foreach(h -> h .= x, Prog.layerThickness)
    end
    grun_loss(L, Prog, Diag, Tend, mesh, dt, zeros(1), integ, nsteps, u0, wU, h0, wH)
end

rng = MersenneTwister(23)

@testset "Omega single-layer SplitExplicitRK2 (barotropic_gyre) on the layered path" begin
    # the Julia-only key keeps the shallow-water stepper; without it, OmegaLayered
    @test gsetup(; sw=true)[5] === nothing
    state = gsetup()
    L0 = state[5]
    @test L0 !== nothing
    @test UOG.layered_options(L0).stepper === :se
    @test state[1].VertMesh.nVertLevels == 1

    nsteps = 2
    Mesh_, Prog, Diag, Tend, L, integ_, dt_ = deepcopy(state)
    u0 = copy(Prog.normalVelocity[end]); wU = randn(rng, size(u0))
    h0 = copy(Prog.layerThickness[end]); wH = randn(rng, size(h0)) ./ length(h0)
    dL = Enzyme.make_zero(L); dProg = Enzyme.make_zero(Prog)
    dDiag = Enzyme.make_zero(Diag); dTend = Enzyme.make_zero(Tend)
    autodiff(Reverse, grun_loss, Active, Duplicated(L, dL), Duplicated(Prog, dProg),
             Duplicated(Diag, dDiag), Duplicated(Tend, dTend),
             Duplicated(Mesh_, Enzyme.make_zero(Mesh_)), Const(dt_),
             Duplicated(zeros(1), zeros(1)), Const(integ_), Const(nsteps), Const(u0),
             Const(wU), Const(h0), Const(wH))

    # surface stress as a whole, relative step 1e-2: the loss holds h - h0 with
    # h ~ 5000 m, so smaller steps are round-off limited (FD at 1e-4: 2e-6 from
    # AD, at 1e-5: 2e-5; at 1e-2 and 1e-3: 8e-9 and 9e-8, i.e. no truncation)
    x0 = copy(state[5].a.normalStress)
    gad = sum(dL.a.normalStress .* x0)
    ε = 1e-2
    gfd = (gloss_with(state, :normalStress, x0 .+ ε .* x0, nsteps, u0, wU, h0, wH) -
           gloss_with(state, :normalStress, x0 .- ε .* x0, nsteps, u0, wU, h0, wH)) / (2ε)
    rel = abs(gad - gfd) / max(abs(gfd), 1e-300)
    @info "AD vs FD: gyre $nsteps SE steps, d/d normalStress (relative)" g_ad = gad g_fd = gfd rel
    @test abs(gfd) > 0
    @test rel < 1e-6

    # initial pseudo-thickness, random direction of 1 cm amplitude; the adjoint
    # of h at every time level is summed (all levels hold the initial state)
    d = 0.01 .* randn(rng, size(h0))
    gh = sum(sum(dh .* d) for dh in dProg.layerThickness)
    εh = 1.0
    gfdh = (gloss_with(state, :h, h0 .+ εh .* d, nsteps, u0, wU, h0, wH) -
            gloss_with(state, :h, h0 .- εh .* d, nsteps, u0, wU, h0, wH)) / (2εh)
    relh = abs(gh - gfdh) / max(abs(gfdh), 1e-300)
    @info "AD vs FD: gyre $nsteps SE steps, d/d initial h (relative)" g_ad = gh g_fd = gfdh rel = relh
    @test abs(gfdh) > 0
    @test relh < 1e-6
end
