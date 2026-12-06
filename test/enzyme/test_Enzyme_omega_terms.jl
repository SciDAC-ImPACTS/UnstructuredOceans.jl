# Reverse-mode AD vs. central finite differences through whole time steps for the
# physics ported from Omega in milestone 1: the nonlinear vector-invariant terms
# (full PV and split-Coriolis forms), del4 viscosity, the manufactured-solution
# forcing (momentum and thickness) and the Forward-Backward / UnsplitRK2 steppers.
#
# loss = Σ ssh² after `nsteps` steps; gradient w.r.t. the initial layer thickness
# of one cell. Runs on the CPU on the doubly periodic test mesh.
#
#   julia --project=examples test/enzyme/test_Enzyme_omega_terms.jl
using Test
using UnstructuredOceans
using Enzyme
using LinearAlgebra
using NCDatasets
import Downloads
import KernelAbstractions as KA

const UO = UnstructuredOceans
const NV = UO.NormalVelocity
const LT = UO.LayerThickness

mesh_url = "https://gist.github.com/mwarusz/f8caf260398dbe140d2102ec46a41268/raw/e3c29afbadc835797604369114321d93fd69886d/PlanarPeriodic48x48.nc"
mesh_fn  = "UnstructuredOceansMesh.nc"
isfile(mesh_fn) || Downloads.download(mesh_url, mesh_fn)

function build_mesh(; ν2=0.0, ν4=0.0)
    hm = read_horz_mesh(mesh_fn; momentumDel2=ν2, momentumDel4=ν4)
    hm.PrimaryCells.fᶜ .= 1.0; hm.Edges.fᵉ .= 1.0; hm.DualCells.fᵛ .= 1.0
    vm = VerticalMesh(hm; nVertLevels=1)
    Lx, Ly = NCDataset(mesh_fn) do ds
        Float64(ds.attrib["x_period"]), Float64(ds.attrib["y_period"])
    end
    ms = UO.MPASMesh.manufactured_params(; H0=1.0, amplitude=1e-2, wavelength_x=Lx,
                                         wavelength_y=Ly, gravity=9.80665,
                                         visc_del2=ν2, visc_del4=ν4)
    forcing = ForcingVars(zeros(hm.Edges.nEdges), ms)
    return Mesh(hm, vm, Constants(), forcing)
end

function initial_state(mesh)
    nC = mesh.HorzMesh.PrimaryCells.nCells
    nE = mesh.HorzMesh.Edges.nEdges
    x, y = mesh.HorzMesh.PrimaryCells.xᶜ, mesh.HorzMesh.PrimaryCells.yᶜ
    h  = reshape(1.0 .+ 1e-2 .* sin.(2π .* x) .* cos.(2π .* y), 1, nC)
    ue = mesh.HorzMesh.Edges
    u  = reshape(1e-2 .* cos.(2π .* ue.yᵉ) .* cos.(ue.angleEdge), 1, nE)
    ssh = vec(h) .- 1.0
    return UO.PrognosticVars(ssh, u, h, 2)
end

function run_loss(Prog, Diag, Tend, Mesh, dt, simTime, integrator, physics, nsteps)
    for _ in 1:nsteps
        ocn_timestep(dt, Prog, Diag, Tend, Mesh, integrator; physics..., simTime=simTime)
    end
    return sum(abs2, Prog.ssh[end])
end

function loss_at(h0, mesh, integrator, physics, nsteps, dt)
    Prog = initial_state(mesh)
    Prog.layerThickness[end] .= h0; Prog.layerThickness[end-1] .= h0
    Diag = UO.DiagnosticVars(mesh); Tend = UO.TendencyVars(mesh)
    run_loss(Prog, Diag, Tend, mesh, dt, zeros(1), integrator, physics, nsteps)
end

cases = [
    ("vectorInvariant + RK4", RungeKutta4,
     (coriolis=NV.vectorInvariant, forcings=(), thicknessForcings=(), mixing=(NV.Del2,)), (;)),
    ("vectorInvariantSplit + UnsplitRK2", UnsplitRK2{2},
     (coriolis=NV.vectorInvariantSplit, forcings=(), thicknessForcings=(), mixing=(NV.Del2,)), (;)),
    ("del2 + del4 + Forward-Backward", ForwardBackward,
     (coriolis=NV.vectorInvariant, forcings=(), thicknessForcings=(), mixing=(NV.Del2, NV.Del4)),
     (ν2=1e-4, ν4=1e-9)),
    ("manufactured forcing + UnsplitRK2", UnsplitRK2{2},
     (coriolis=NV.vectorInvariantSplit, forcings=(NV.ManufacturedSolutionForcing,),
      thicknessForcings=(LT.ManufacturedThicknessForcing,), mixing=(NV.Del2,)), (;)),
]

@testset "Enzyme reverse vs FD: Omega M1 terms" begin
    nsteps, dt = 4, 1e-3
    for (name, integ, physics, visc) in cases
        mesh = build_mesh(; visc...)
        Prog = initial_state(mesh)
        h0 = copy(Prog.layerThickness[end])
        Diag = UO.DiagnosticVars(mesh); Tend = UO.TendencyVars(mesh)
        dProg = Enzyme.make_zero(Prog); dDiag = Enzyme.make_zero(Diag)
        dTend = Enzyme.make_zero(Tend)
        simTime = zeros(1); dsimTime = zeros(1)
        autodiff(Reverse, run_loss, Active,
                 Duplicated(Prog, dProg), Duplicated(Diag, dDiag), Duplicated(Tend, dTend),
                 Duplicated(mesh, Enzyme.make_zero(mesh)), Const([dt]), Duplicated(simTime, dsimTime),
                 Const(integ), Const(physics), Const(nsteps))
        # adjoint of the initial thickness: both time levels alias the initial
        # state (advance_time_levels! copies [end] into [end-1] first)
        g_ad = dProg.layerThickness[end] .+ dProg.layerThickness[end-1]

        j = argmax(abs.(vec(g_ad)))
        ε = 1e-6
        hp = copy(h0); hp[1, j] += ε
        hm = copy(h0); hm[1, j] -= ε
        g_fd = (loss_at(hp, mesh, integ, physics, nsteps, [dt]) -
                loss_at(hm, mesh, integ, physics, nsteps, [dt])) / (2ε)
        rel = abs(g_ad[1, j] - g_fd) / abs(g_fd)
        @info name g_ad = g_ad[1, j] g_fd rel
        @test rel < 1e-5
    end
end
