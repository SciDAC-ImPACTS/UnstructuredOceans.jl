# Reverse-mode AD vs. central finite differences through several steps of the
# split-explicit RK2 stepper (Omega SplitExplicitRK2: baroclinic Coriolis
# iteration, predictor-corrector barotropic subcycling, transport correction).
#
# loss = Σ ssh² after `nsteps` steps; gradient w.r.t. the initial layer thickness
# of one cell, and w.r.t. the initial barotropic velocity of one edge. Runs on
# the CPU on the doubly periodic test mesh.
#
#   cd <work dir>; julia --project=<repo>/examples <repo>/test/enzyme/test_Enzyme_split_explicit.jl
using Test
using UnstructuredOceans
using Enzyme
using LinearAlgebra
import Downloads

const UO = UnstructuredOceans
const NV = UO.NormalVelocity

mesh_url = "https://gist.github.com/mwarusz/f8caf260398dbe140d2102ec46a41268/raw/e3c29afbadc835797604369114321d93fd69886d/PlanarPeriodic48x48.nc"
mesh_fn  = "UnstructuredOceansMesh.nc"
isfile(mesh_fn) || Downloads.download(mesh_url, mesh_fn)

function build_mesh(; ν2=0.0, wind=false)
    hm = read_horz_mesh(mesh_fn; momentumDel2=ν2)
    hm.PrimaryCells.fᶜ .= 1.0; hm.Edges.fᵉ .= 1.0; hm.DualCells.fᵛ .= 1.0
    vm = VerticalMesh(hm; nVertLevels=1)
    E = hm.Edges
    τ = wind ? 1e-4 .* sin.(2π .* E.yᵉ) .* cos.(E.angleEdge) : zeros(E.nEdges)
    return Mesh(hm, vm, Constants(), ForcingVars(τ))
end

function initial_state(mesh)
    nC = mesh.HorzMesh.PrimaryCells.nCells
    x, y = mesh.HorzMesh.PrimaryCells.xᶜ, mesh.HorzMesh.PrimaryCells.yᶜ
    h  = reshape(1.0 .+ 1e-2 .* sin.(2π .* x) .* cos.(2π .* y), 1, nC)
    ue = mesh.HorzMesh.Edges
    u  = reshape(1e-2 .* cos.(2π .* ue.yᵉ) .* cos.(ue.angleEdge), 1, ue.nEdges)
    Prog = UO.PrognosticVars(vec(h) .- 1.0, u, h, 2)
    UO.split_explicit_init!(Prog, mesh)
    return Prog
end

function run_loss(Prog, Diag, Tend, Mesh, dt, simTime, integrator, physics, nsteps)
    for _ in 1:nsteps
        ocn_timestep(dt, Prog, Diag, Tend, Mesh, integrator; physics..., simTime=simTime)
    end
    return sum(abs2, Prog.ssh[end])
end

function loss_at(mesh, integrator, physics, nsteps, dt; h0=nothing, ubtr0=nothing)
    Prog = initial_state(mesh)
    if h0 !== nothing
        Prog.layerThickness[end] .= h0; Prog.layerThickness[end-1] .= h0
    end
    if ubtr0 !== nothing
        Prog.normalBarotropicVelocity[end] .= ubtr0; Prog.normalBarotropicVelocity[end-1] .= ubtr0
    end
    Diag = UO.DiagnosticVars(mesh); Tend = UO.TendencyVars(mesh)
    run_loss(Prog, Diag, Tend, mesh, dt, zeros(1), integrator, physics, nsteps)
end

cases = [
    ("vectorInvariantSplit + SplitExplicitRK2{2,4,2}", UO.SplitExplicitRK2{2,4,2},
     (coriolis=NV.vectorInvariantSplit, forcings=(), thicknessForcings=(), mixing=(NV.Del2,)),
     (;)),
    ("linearCoriolis + wind + del2 + SplitExplicitRK2{2,3,1}", UO.SplitExplicitRK2{2,3,1},
     (coriolis=NV.linearCoriolis, forcings=(NV.WindForcing,), thicknessForcings=(),
      mixing=(NV.Del2,)),
     (ν2=1e-4, wind=true)),
]

@testset "Enzyme reverse vs FD: SplitExplicitRK2" begin
    nsteps, dt = 4, 1e-3
    for (name, integ, physics, opts) in cases
        mesh = build_mesh(; opts...)
        Prog = initial_state(mesh)
        h0 = copy(Prog.layerThickness[end]); ub0 = copy(Prog.normalBarotropicVelocity[end])
        Diag = UO.DiagnosticVars(mesh); Tend = UO.TendencyVars(mesh)
        dProg = Enzyme.make_zero(Prog); dDiag = Enzyme.make_zero(Diag)
        dTend = Enzyme.make_zero(Tend)
        simTime = zeros(1); dsimTime = zeros(1)
        mesh0 = deepcopy(mesh)
        t = @elapsed autodiff(Reverse, run_loss, Active,
                 Duplicated(Prog, dProg), Duplicated(Diag, dDiag), Duplicated(Tend, dTend),
                 Duplicated(mesh, Enzyme.make_zero(mesh)), Const([dt]),
                 Duplicated(simTime, dsimTime),
                 Const(integ), Const(physics), Const(nsteps))
        @info "$name: reverse pass (incl. compile) $(round(t, digits=1)) s"
        # the reverse pass must not write into the (inactive, aliased-shadow) mesh;
        # it used to add dL/dν into momentumDel2, corrupting the FD runs below
        @test mesh.HorzMesh.Edges.momentumDel2 == mesh0.HorzMesh.Edges.momentumDel2
        @test mesh.Constants.gravity == mesh0.Constants.gravity
        @test mesh.Forcing.windStressEdge == mesh0.Forcing.windStressEdge
        # both time levels alias the initial state (advance_time_levels! copies
        # [end] into [end-1] first)
        g_h = dProg.layerThickness[end] .+ dProg.layerThickness[end-1]
        g_u = dProg.normalBarotropicVelocity[end] .+ dProg.normalBarotropicVelocity[end-1]

        ε = 1e-6
        j = argmax(abs.(vec(g_h)))
        hp = copy(h0); hp[1, j] += ε
        hm = copy(h0); hm[1, j] -= ε
        fd_h = (loss_at(mesh, integ, physics, nsteps, [dt]; h0=hp) -
                loss_at(mesh, integ, physics, nsteps, [dt]; h0=hm)) / (2ε)
        rel_h = abs(g_h[1, j] - fd_h) / abs(fd_h)

        i = argmax(abs.(g_u))
        up = copy(ub0); up[i] += ε
        um = copy(ub0); um[i] -= ε
        fd_u = (loss_at(mesh, integ, physics, nsteps, [dt]; ubtr0=up) -
                loss_at(mesh, integ, physics, nsteps, [dt]; ubtr0=um)) / (2ε)
        rel_u = abs(g_u[i] - fd_u) / abs(fd_u)

        println("$name\n  d/dh[$j]:    AD=$(g_h[1, j])  FD=$fd_h  rel=$rel_h" *
                "\n  d/du_btr[$i]: AD=$(g_u[i])  FD=$fd_u  rel=$rel_u")
        @test rel_h < 1e-5
        @test rel_u < 1e-5
    end
end
