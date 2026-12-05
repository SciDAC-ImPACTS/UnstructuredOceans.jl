# Reverse-mode AD vs. central finite differences through RK4 steps with the
# tracer transport ported in milestone 2: horizontal advection (unlimited order
# 2/3/4 and flux-corrected), vertical advection (unlimited and flux-corrected),
# the thickness-off ("merry-go-round") configuration, and the prescribed
# analytic velocity.
#
# loss = Σ tracer² (+ Σ ssh²) after `nsteps` steps; gradient w.r.t. the initial
# tracer of one cell and the initial thickness of one cell. CPU, periodic mesh.
#
#   cd <work dir>; julia --project=<repo>/examples <repo>/test/enzyme/test_Enzyme_tracers.jl
using Test
using UnstructuredOceans
using Enzyme
using LinearAlgebra
using NCDatasets
import Downloads

const UO = UnstructuredOceans
const NV = UO.NormalVelocity
const TT = UO.TracerTendency

mesh_url = "https://gist.github.com/mwarusz/f8caf260398dbe140d2102ec46a41268/raw/e3c29afbadc835797604369114321d93fd69886d/PlanarPeriodic48x48.nc"
mesh_fn  = "UnstructuredOceansMesh.nc"
isfile(mesh_fn) || Downloads.download(mesh_url, mesh_fn)
const Lx, Ly = NCDataset(mesh_fn) do ds
    Float64(ds.attrib["x_period"]), Float64(ds.attrib["y_period"])
end

function build_mesh(; nV=1, order=3)
    hm = read_horz_mesh(mesh_fn)
    vm = VerticalMesh(hm; nVertLevels=nV)
    E = hm.Edges
    tv = TransportVars(hm, vm; order=order, coef3rd=0.25,
                       latEdge=0.8 .* sin.(2π .* E.yᵉ ./ Ly), lonEdge=2π .* E.xᵉ ./ Lx,
                       sphereRadius=12 * 86400 / 2π)   # O(1) prescribed speeds
    return Mesh(hm, vm, Constants(), ForcingVars(hm.Edges.nEdges), tv)
end

# layer-dependent, divergent velocity so the vertical transport velocity is nonzero
function initial_state(mesh)
    E = mesh.HorzMesh.Edges; C = mesh.HorzMesh.PrimaryCells
    nV = mesh.VertMesh.nVertLevels
    u = zeros(nV, E.nEdges)
    for k in 1:nV
        ue = 1.0 .+ 0.3 .* (k - (nV + 1) / 2) .* sin.(2π .* E.xᵉ ./ Lx)
        u[k, :] .= ue .* cos.(E.angleEdge) .+ 0.4 .* sin.(E.angleEdge)
    end
    h = ones(nV, C.nCells)
    tr = zeros(2, nV, C.nCells)
    for k in 1:nV
        tr[1, k, :] .= 1.0 .+ 0.5 .* sin.(2π .* C.xᶜ ./ Lx) .* cos.(2π .* C.yᶜ ./ Ly) .+ 0.1k
        # a front, plus a deterministic O(1e-3) jitter so neighbouring cells never
        # tie: with exact ties the FCT min/max bounds are not differentiable
        tr[2, k, :] .= Float64.(C.xᶜ .> 0.5Lx) .+ 0.05 .* cos.(2π .* C.yᶜ ./ Ly) .+
                       1e-3 .* sin.(12.9898 .* (1:C.nCells) .+ 78.233k)
    end
    return UO.PrognosticVars(vec(sum(h; dims=1)) .- nV, u, h, 2, tr)
end

function run_loss(Prog, Diag, Tend, Mesh, dt, simTime, physics, nsteps)
    for _ in 1:nsteps
        ocn_timestep(dt, Prog, Diag, Tend, Mesh, RungeKutta4; physics..., simTime=simTime)
    end
    return sum(abs2, Prog.tracers[end]) + sum(abs2, Prog.ssh[end])
end

function loss_at(mesh, physics, nsteps, dt; tr0=nothing, h0=nothing)
    Prog = initial_state(mesh)
    tr0 === nothing || (Prog.tracers[end] .= tr0; Prog.tracers[end-1] .= tr0)
    h0 === nothing || (Prog.layerThickness[end] .= h0; Prog.layerThickness[end-1] .= h0)
    Diag = UO.DiagnosticVars(mesh); Tend = UO.TendencyVars(mesh; nTracers=2)
    run_loss(Prog, Diag, Tend, mesh, dt, [1000.0], physics, nsteps)
end

base = (coriolis=NV.noCoriolis, forcings=(), thicknessForcings=(), mixing=(),
        pressureGradient=NV.noPressureGradient)
cases = [
    ("horizontal order 2", 1, 2, (; base..., tracerHorzAdv=TT.StdHorzTracerAdv)),
    ("horizontal order 3", 1, 3, (; base..., tracerHorzAdv=TT.StdHorzTracerAdv)),
    ("horizontal order 4", 1, 4, (; base..., tracerHorzAdv=TT.StdHorzTracerAdv)),
    ("horizontal FCT order 3", 1, 3, (; base..., tracerHorzAdv=TT.FCTHorzTracerAdv)),
    ("FCT + prescribed NonDivergent", 1, 3,
     (; base..., tracerHorzAdv=TT.FCTHorzTracerAdv, prescribeVelocity=PrescribeNonDivergent)),
    ("FCT + prescribed Divergent", 1, 3,
     (; base..., tracerHorzAdv=TT.FCTHorzTracerAdv, prescribeVelocity=PrescribeDivergent)),
    ("MGR-like: h fixed, order 2 + vertical order 4", 4, 2,
     (; base..., thicknessFlux=Val(false), tracerHorzAdv=TT.StdHorzTracerAdv,
      tracerVertAdv=TT.StdVertTracerAdv{4})),
    ("vertical order 3, h evolving", 5, 3,
     (; base..., tracerHorzAdv=TT.StdHorzTracerAdv, tracerVertAdv=TT.StdVertTracerAdv{3})),
    ("MGR-like limiter: FCT horizontal + FCT vertical order 3", 5, 3,
     (; base..., thicknessFlux=Val(false), tracerHorzAdv=TT.FCTHorzTracerAdv,
      tracerVertAdv=TT.FCTVertTracerAdv{3})),
]

@testset "Enzyme reverse vs FD: tracer transport" begin
    nsteps, dt = 3, 2e-3
    for (name, nV, order, physics) in cases
        mesh = build_mesh(; nV=nV, order=order)
        mesh0 = deepcopy(mesh)
        Prog = initial_state(mesh)
        tr0 = copy(Prog.tracers[end]); h0 = copy(Prog.layerThickness[end])
        Diag = UO.DiagnosticVars(mesh); Tend = UO.TendencyVars(mesh; nTracers=2)
        dProg = Enzyme.make_zero(Prog); dDiag = Enzyme.make_zero(Diag)
        dTend = Enzyme.make_zero(Tend)
        simTime = [1000.0]; dsimTime = zeros(1)
        t = @elapsed autodiff(Reverse, run_loss, Active,
                              Duplicated(Prog, dProg), Duplicated(Diag, dDiag),
                              Duplicated(Tend, dTend), Duplicated(mesh, Enzyme.make_zero(mesh)),
                              Const([dt]), Duplicated(simTime, dsimTime),
                              Const(physics), Const(nsteps))
        # the reverse pass must leave the (inactive) mesh untouched
        @test all(getfield(mesh.Transport, f) == getfield(mesh0.Transport, f)
                  for f in fieldnames(typeof(mesh.Transport)))
        @test mesh.HorzMesh.Edges.dvEdge == mesh0.HorzMesh.Edges.dvEdge

        # both time levels alias the initial state
        g_tr = dProg.tracers[end] .+ dProg.tracers[end-1]
        g_h = dProg.layerThickness[end] .+ dProg.layerThickness[end-1]
        ε = 1e-6
        j = argmax(abs.(g_tr))
        tp = copy(tr0); tp[j] += ε; tm = copy(tr0); tm[j] -= ε
        fd_tr = (loss_at(mesh, physics, nsteps, [dt]; tr0=tp) -
                 loss_at(mesh, physics, nsteps, [dt]; tr0=tm)) / (2ε)
        rel_tr = abs(g_tr[j] - fd_tr) / abs(fd_tr)
        # The FCT limiter is piecewise smooth (min/max bounds, clamped scale
        # factors). Should the probe sit on a switching point, the central
        # difference averages the two one-sided slopes while AD returns one of
        # them; accept AD if it matches a one-sided difference there.
        L0 = loss_at(mesh, physics, nsteps, [dt]; tr0=tr0)
        fwd = (loss_at(mesh, physics, nsteps, [dt]; tr0=tp) - L0) / ε
        bwd = (L0 - loss_at(mesh, physics, nsteps, [dt]; tr0=tm)) / ε
        rel_1s = min(abs(g_tr[j] - fwd) / abs(fwd), abs(g_tr[j] - bwd) / abs(bwd))
        i = argmax(abs.(g_h))
        hp = copy(h0); hp[i] += ε; hm = copy(h0); hm[i] -= ε
        fd_h = (loss_at(mesh, physics, nsteps, [dt]; h0=hp) -
                loss_at(mesh, physics, nsteps, [dt]; h0=hm)) / (2ε)
        rel_h = abs(g_h[i] - fd_h) / abs(fd_h)
        println("$name (reverse incl. compile $(round(t, digits=1)) s)\n" *
                "  d/dtracer$(Tuple(j)): AD=$(g_tr[j])  FD=$fd_tr  rel=$rel_tr" *
                "  (one-sided FD $fwd / $bwd, best rel=$rel_1s)\n" *
                "  d/dh$(Tuple(i)):      AD=$(g_h[i])  FD=$fd_h  rel=$rel_h")
        @test rel_tr < 1e-5 || rel_1s < 1e-4
        # and at a cell of the smooth tracer, away from such kinks
        jj = argmax(abs.(g_tr[1, :, :]))
        j1 = CartesianIndex(1, Tuple(jj)...)
        tp1 = copy(tr0); tp1[j1] += ε; tm1 = copy(tr0); tm1[j1] -= ε
        fd1 = (loss_at(mesh, physics, nsteps, [dt]; tr0=tp1) -
               loss_at(mesh, physics, nsteps, [dt]; tr0=tm1)) / (2ε)
        rel1 = abs(g_tr[j1] - fd1) / abs(fd1)
        println("  d/dtracer$(Tuple(j1)) (smooth tracer): AD=$(g_tr[j1])  FD=$fd1  rel=$rel1")
        @test rel1 < 1e-5
        @test rel_h < 1e-5
    end
end
