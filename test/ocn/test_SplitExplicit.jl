# Correctness of the split-explicit RK2 stepper (Omega SplitExplicitRK2) on one
# layer of the doubly periodic test mesh:
#   1. the barotropic/baroclinic split is consistent (u_btr = u, u_bcl = 0),
#   2. mass is conserved to round-off,
#   3. the solution agrees with RK4 and UnsplitRK2 at small dt and converges to
#      them as dt -> 0 (nonlinear vector-invariant shallow water, smooth IC).
#
# Note: Omega's SplitExplicitRK2 is first-order accurate in dt for the fast
# barotropic mode: the barotropic subcycle runs over [tⁿ, tⁿ + 2Δt] and its
# uniform average (centred at tⁿ⁺¹) supplies both u_btr^{n+1} and the transport
# used for the full-step thickness update. The test therefore checks first-order
# convergence. Gravity is reduced (g = 0.1) so the gravity waves are resolved by
# the baroclinic step the way they are in an ocean run, and agreement at small dt
# is at the 1e-2 level.
#
#   cd <work dir>; julia --project=<repo>/examples <repo>/test/ocn/test_SplitExplicit.jl
using Test
using UnstructuredOceans
using LinearAlgebra
import Downloads

const UO = UnstructuredOceans
const NV = UO.NormalVelocity

mesh_url = "https://gist.github.com/mwarusz/f8caf260398dbe140d2102ec46a41268/raw/e3c29afbadc835797604369114321d93fd69886d/PlanarPeriodic48x48.nc"
mesh_fn  = "UnstructuredOceansMesh.nc"
isfile(mesh_fn) || Downloads.download(mesh_url, mesh_fn)

function build_mesh(; f=1.0, g=0.1)
    hm = read_horz_mesh(mesh_fn; momentumDel2=0.0)
    hm.PrimaryCells.fᶜ .= f; hm.Edges.fᵉ .= f; hm.DualCells.fᵛ .= f
    vm = VerticalMesh(hm; nVertLevels=1)
    return Mesh(hm, vm, Constants(; gravity=g), ForcingVars(zeros(hm.Edges.nEdges)))
end

function initial_state(mesh)
    nC = mesh.HorzMesh.PrimaryCells.nCells
    x, y = mesh.HorzMesh.PrimaryCells.xᶜ, mesh.HorzMesh.PrimaryCells.yᶜ
    h  = reshape(1.0 .+ 1e-2 .* sin.(2π .* x) .* cos.(2π .* y), 1, nC)
    E  = mesh.HorzMesh.Edges
    u  = reshape(1e-2 .* cos.(2π .* E.yᵉ) .* cos.(E.angleEdge), 1, E.nEdges)
    Prog = UO.PrognosticVars(vec(h) .- 1.0, u, h, 2)
    UO.split_explicit_init!(Prog, mesh)
    return Prog
end

function run(mesh, integrator, physics, dt, T)
    Prog = initial_state(mesh)
    Diag = UO.DiagnosticVars(mesh); Tend = UO.TendencyVars(mesh)
    nsteps = round(Int, T / dt)
    @assert nsteps * dt ≈ T
    for _ in 1:nsteps
        ocn_timestep([dt], Prog, Diag, Tend, mesh, integrator; physics..., simTime=zeros(1))
    end
    return Prog
end

phys_split = (coriolis=NV.vectorInvariantSplit, forcings=(), thicknessForcings=(), mixing=(NV.Del2,))
phys_full  = (coriolis=NV.vectorInvariant,      forcings=(), thicknessForcings=(), mixing=(NV.Del2,))
relerr(a, b) = norm(a .- b) / norm(b)

@testset "SplitExplicitRK2" begin
    mesh = build_mesh()
    area = mesh.HorzMesh.PrimaryCells.areaCell
    T = 0.4   # gravity-wave crossing time of the unit domain is ~3
    @testset "parse / subcycle count" begin
        @test parse_integrator("SplitExplicitRK2"; n_btr_subcycles=20) ==
              UO.SplitExplicitRK2{2,20,2}
        @test UO.split_explicit_subcycles(250.0, 12.5) == 20
        @test UO.split_explicit_subcycles(250.0, 12.0) == 21
        @test_throws ArgumentError UO.split_explicit_subcycles(10.0, 10.0)
        @test UO.omega_interval_seconds("0000_00:00:12.5") == 12.5
        @test UO.omega_interval_seconds("0001_01:02:03") == 86400 + 3723
    end

    @testset "isotropic cell-to-edge interpolation (Omega SfcStress)" begin
        hm = mesh.HorzMesh
        nC = hm.PrimaryCells.nCells
        @test all(≈(1.0), UO.MPASMesh.interp_cell_to_edge_isotropic(hm, ones(nC)))
        φ = collect(1.0:nC)
        out = UO.MPASMesh.interp_cell_to_edge_isotropic(hm, φ)
        e = 17; acc = 0.0; a = 0.0
        for j in 1:2, l in 1:hm.DualCells.vertexDegree
            v = hm.Edges.verticesOnEdge[j, e]
            acc += hm.DualCells.kiteAreasOnVertex[l, v] * φ[hm.DualCells.cellsOnVertex[l, v]]
            a   += hm.DualCells.kiteAreasOnVertex[l, v]
        end
        @test out[e] ≈ acc / a
    end

    # reference: RK4 at a small step
    ref = run(mesh, RungeKutta4, phys_full, 5e-4, T)
    href, uref = ref.layerThickness[end], ref.normalVelocity[end]
    m0 = sum(vec(initial_state(mesh).layerThickness[end]) .* area)

    dts = (8e-3, 4e-3, 2e-3)
    errs_h = Float64[]; errs_u = Float64[]
    SE = UO.SplitExplicitRK2{2, 10, 2}
    for dt in dts
        P = run(mesh, SE, phys_split, dt, T)
        h, u = P.layerThickness[end], P.normalVelocity[end]
        # one layer: total velocity is the barotropic velocity
        @test maximum(abs, vec(u) .- P.normalBarotropicVelocity[end]) < 1e-14
        # mass conservation
        @test abs(sum(vec(h) .* area) - m0) / m0 < 1e-13
        # compare the perturbation (h - 1) and the velocity with RK4
        eh = relerr(vec(h) .- 1.0, vec(href) .- 1.0); eu = relerr(u, uref)
        push!(errs_h, eh); push!(errs_u, eu)
        println("SplitExplicitRK2{2,10,2} vs RK4: dt=$dt  rel err h'=$eh  u=$eu")
    end
    # close agreement at the smallest step, and first-order convergence with dt
    @test errs_h[end] < 1e-2
    @test errs_u[end] < 1e-2
    for i in 2:length(dts)
        @test errs_h[i-1] / errs_h[i] > 1.7
        @test errs_u[i-1] / errs_u[i] > 1.7
    end

    # agreement with the unsplit RK2 (same Coriolis splitting) at small dt
    dt = dts[end]
    P_se = run(mesh, SE, phys_split, dt, T)
    P_un = run(mesh, UnsplitRK2{2}, phys_split, dt, T)
    eh = relerr(vec(P_se.layerThickness[end]) .- 1.0, vec(P_un.layerThickness[end]) .- 1.0)
    eu = relerr(P_se.normalVelocity[end], P_un.normalVelocity[end])
    println("SplitExplicitRK2 vs UnsplitRK2: dt=$dt  rel err h'=$eh  u=$eu")
    @test eh < 1e-2
    @test eu < 1e-2

    # the number of barotropic subcycles barely matters once they resolve the waves
    P_20 = run(mesh, UO.SplitExplicitRK2{2, 20, 2}, phys_split, dt, T)
    e_sub = relerr(vec(P_20.layerThickness[end]) .- 1.0, vec(P_se.layerThickness[end]) .- 1.0)
    println("SplitExplicitRK2 NBtr=20 vs NBtr=10: rel diff h'=$e_sub")
    @test e_sub < 1e-3
end
