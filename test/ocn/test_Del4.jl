# Biharmonic (del4) viscosity vs. the analytic operator on a doubly periodic mesh.
#
# For a velocity field made of one Fourier mode, u = A cos(k·x) with constant A,
# the vector Laplacian is Δu = -|k|² u, so the del4 tendency is
#     ∂u/∂t = -ν₄ Δ²u = -ν₄ |k|⁴ u      (DivFactor = 1).
# The discrete operator (Omega VelocityDel2AuxVars + VelocityHyperDiffOnEdge) is
# compared in the energy norm  <a, u>_A = Σ_e a_e u_e (dc·dv/2)_e : pointwise, the
# TRiSK vorticity on a hex mesh carries grid-scale noise that each further
# derivative amplifies (Omega has the same discretization), but the projection
# onto u -- the operator's energy dissipation -- converges to the analytic value.
using Test
using UnstructuredOceans
using UnPack
using LinearAlgebra
using NCDatasets
import Downloads
import KernelAbstractions as KA

const NV = UnstructuredOceans.NormalVelocity

mesh_url = "https://gist.github.com/mwarusz/f8caf260398dbe140d2102ec46a41268/raw/e3c29afbadc835797604369114321d93fd69886d/PlanarPeriodic48x48.nc"
mesh_fn  = "UnstructuredOceansMesh.nc"
isfile(mesh_fn) || Downloads.download(mesh_url, mesh_fn)

@testset "Del4 viscosity vs analytic" begin
    backend = KA.CPU()
    ν4 = 1.0e9
    HorzMesh = read_horz_mesh(mesh_fn; backend=backend, momentumDel4=ν4, del4DivFactor=1.0)
    VertMesh = VerticalMesh(HorzMesh; nVertLevels=1, backend=backend)
    Mesh_ = Mesh(HorzMesh, VertMesh)
    @unpack Edges, PrimaryCells, DualCells = HorzMesh
    nEdges = Edges.nEdges

    Lx, Ly = NCDataset(mesh_fn) do ds
        Float64(ds.attrib["x_period"]), Float64(ds.attrib["y_period"])
    end
    kx, ky = 2π / Lx, 4π / Ly
    k4 = (kx^2 + ky^2)^2
    Ax, Ay = 1.0, 0.5
    θ  = kx .* Edges.xᵉ .+ ky .* Edges.yᵉ
    un = (Ax .* cos.(Edges.angleEdge) .+ Ay .* sin.(Edges.angleEdge)) .* cos.(θ)

    Diag = UnstructuredOceans.DiagnosticVars(Mesh_; backend=backend)
    Tend = UnstructuredOceans.TendencyVars(Mesh_; backend=backend)
    u = reshape(copy(un), 1, nEdges)
    DivergenceOnCell!(Diag.velocityDivCell, u, similar(u), Mesh_)
    CurlOnVertex!(Diag.relativeVorticity, u, Mesh_)
    Tend.tendNormalVelocity .= 0
    nCells = PrimaryCells.nCells
    Prog = UnstructuredOceans.PrognosticVars(zeros(nCells), zeros(1, nEdges), ones(1, nCells), 1)
    NV.horizontal_momentum_mixing_tendency!(Tend, Prog, Diag, Mesh_, NV.Del4)

    Ae   = 0.5 .* Edges.dcEdge .* Edges.dvEdge
    proj(a) = sum(a .* un .* Ae)

    # vector Laplacian (intermediate): Δu = -|k|² u
    lapRatio = proj(vec(Diag.del2Edge)) / proj(-(kx^2 + ky^2) .* un)
    # del4 tendency: -ν₄ |k|⁴ u
    num = vec(Tend.tendNormalVelocity)
    d4Ratio = proj(num) / proj(-ν4 * k4 .* un)
    @info "del4 vs analytic (energy norm)" lapRatio d4Ratio
    @test abs(lapRatio - 1) < 0.01
    @test abs(d4Ratio - 1) < 0.15
    @test proj(num) < 0          # dissipative
end
