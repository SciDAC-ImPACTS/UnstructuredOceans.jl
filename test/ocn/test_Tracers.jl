# Correctness tests for the tracer transport ported from Omega (milestone 2):
# advection coefficients, constant preservation, conservation, FCT monotonicity,
# spatial order of the horizontal flux operator, vertical flux order, and the
# prescribed velocities. CPU, doubly periodic 48x48 test mesh.
#
#   cd <work dir>; julia --project=<repo>/examples <repo>/test/ocn/test_Tracers.jl
using Test
using UnstructuredOceans
using NCDatasets
using LinearAlgebra
import Downloads
import KernelAbstractions as KA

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
    tv = TransportVars(hm, vm; order=order, coef3rd=0.25)
    return Mesh(hm, vm, Constants(), ForcingVars(hm.Edges.nEdges), tv)
end

# velocity: uniform (u0, v0) plus an optional divergent part, constant in time
function state(mesh, tr; u0=1.0, v0=0.5, div=0.0, h0=1.0)
    E = mesh.HorzMesh.Edges; C = mesh.HorzMesh.PrimaryCells
    nV = mesh.VertMesh.nVertLevels
    ue = u0 .+ div .* sin.(2π .* E.xᵉ ./ Lx)
    u = repeat(reshape(ue .* cos.(E.angleEdge) .+ v0 .* sin.(E.angleEdge), 1, :), nV, 1)
    h = fill(h0, nV, C.nCells)
    return UO.PrognosticVars(vec(sum(h; dims=1)) .- nV, u, h, 2, tr)
end

noflow = (coriolis=NV.noCoriolis, forcings=(), thicknessForcings=(), mixing=(),
          pressureGradient=NV.noPressureGradient)

function run!(Prog, mesh, nsteps, dt; physics...)
    Diag = UO.DiagnosticVars(mesh)
    Tend = UO.TendencyVars(mesh; nTracers=size(Prog.tracers[end], 1))
    for _ in 1:nsteps
        ocn_timestep([dt], Prog, Diag, Tend, mesh, RungeKutta4; physics..., simTime=zeros(1))
    end
    return Prog
end

@testset "tracer transport" begin
    @testset "advection coefficients (order $order)" for order in (3, 4)
        mesh = build_mesh(; order=order)
        T = mesh.Transport; E = mesh.HorzMesh.Edges
        # Σ coefs = dvEdge (2nd-order weights sum to 1, the d² weights to 0) and
        # Σ coefs3rd = 0: a constant is advected exactly
        s1 = vec(sum(T.advCoefs; dims=1)); s3 = vec(sum(T.advCoefs3rd; dims=1))
        @test maximum(abs.(s1 .- E.dvEdge) ./ E.dvEdge) < 1e-10
        @test maximum(abs.(s3) ./ E.dvEdge) < 1e-10
        @test all(T.nAdvCellsForEdge .== 10)           # hexagons: 2 + 4 + 4
        @test all(T.advMaskHighOrder .== 1.0)          # periodic: no boundary
    end

    @testset "constant preserved, mass conserved ($name)" for (name, order, horz) in
            (("order2", 2, TT.StdHorzTracerAdv), ("order3", 3, TT.StdHorzTracerAdv),
             ("order4", 4, TT.StdHorzTracerAdv), ("order3 FCT", 3, TT.FCTHorzTracerAdv))
        mesh = build_mesh(; order=order)
        C = mesh.HorzMesh.PrimaryCells
        tr = zeros(2, 1, C.nCells)
        tr[1, 1, :] .= 3.7
        tr[2, 1, :] .= 1.0 .+ 0.5 .* sin.(2π .* C.xᶜ ./ Lx) .* cos.(2π .* C.yᶜ ./ Ly)
        Prog = state(mesh, tr; div=0.2)
        mass0 = sum(C.areaCell .* Prog.layerThickness[end][1, :] .* tr[2, 1, :])
        run!(Prog, mesh, 20, 0.002; noflow..., tracerHorzAdv=horz)
        h = Prog.layerThickness[end]
        @test maximum(abs.(h .- 1.0)) > 1e-4          # thickness really evolved
        @test maximum(abs.(Prog.tracers[end][1, 1, :] .- 3.7)) < 1e-12
        mass = sum(C.areaCell .* h[1, :] .* Prog.tracers[end][2, 1, :])
        @test abs(mass - mass0) / mass0 < 1e-13
    end

    @testset "FCT keeps a step monotone" begin
        mesh = build_mesh(; order=3)
        C = mesh.HorzMesh.PrimaryCells
        step = Float64.((C.xᶜ .> 0.25Lx) .& (C.xᶜ .< 0.6Lx))
        res = Dict{Symbol,Tuple{Float64,Float64}}()
        for (k, horz) in ((:std, TT.StdHorzTracerAdv), (:fct, TT.FCTHorzTracerAdv))
            tr = reshape(copy(step), 1, 1, :)
            Prog = run!(state(mesh, tr), mesh, 30, 0.004; noflow..., tracerHorzAdv=horz)
            t = Prog.tracers[end][1, 1, :]
            res[k] = (minimum(t), maximum(t))
        end
        @info "step advection: unlimited min/max = $(res[:std]), FCT min/max = $(res[:fct])"
        @test res[:std][1] < -1e-3 || res[:std][2] > 1 + 1e-3      # unlimited over/undershoots
        @test res[:fct][1] > -1e-12 && res[:fct][2] < 1 + 1e-12
    end

    @testset "spatial order of the horizontal flux divergence" begin
        # tendency of φ = sin(k·x) under uniform flow, h = 1: exact -u·∇φ. The error
        # scales like (kΔx)^p, so doubling the wavenumber multiplies it by 2^p.
        rates = Dict{Int,Float64}()
        for order in (2, 3, 4)
            mesh = build_mesh(; order=order)
            C = mesh.HorzMesh.PrimaryCells
            errs = Float64[]
            for m in (1, 2, 4)
                kx, ky = 2π * m / Lx, 2π * m / Ly
                φ = sin.(kx .* C.xᶜ .+ ky .* C.yᶜ)
                u0, v0 = 1.0, 0.5
                exact = -(u0 * kx + v0 * ky) .* cos.(kx .* C.xᶜ .+ ky .* C.yᶜ)
                Prog = state(mesh, reshape(φ, 1, 1, :); u0=u0, v0=v0)
                Diag = UO.DiagnosticVars(mesh); Tend = UO.TendencyVars(mesh; nTracers=1)
                UO.diagnostic_compute!(mesh, Diag, Prog)
                TT.compute_tracer_tendency!(Tend, Prog, Diag, mesh, [1.0];
                                            horizontal=TT.StdHorzTracerAdv)
                push!(errs, norm(Tend.tendTracers[1, 1, :] .- exact) / norm(exact))
            end
            rates[order] = log2(errs[3] / errs[2])
            @info "order $order: rel. errors $(errs), rate (m=2→4) $(rates[order])"
        end
        @test rates[2] > 1.8
        @test rates[3] > 2.7
        @test rates[4] > 3.6
    end

    @testset "vertical flux order $O" for O in (2, 3, 4)
        # single column, uniform w and h: tendency -> -w h dφ/dz as nV grows
        errs = Float64[]
        for nV in (32, 64, 128)
            H = 1.0; dz = H / nV
            z = [-(k - 0.5) * dz for k in 1:nV]               # layer k mid-depth
            φ = reshape(sin.(2π .* z), 1, nV, 1)
            h = fill(dz, nV, 1)
            w = fill(0.3, nV + 1, 1); w[1] = 0; w[end] = 0
            flx = zeros(1, nV + 1, 1); lo = similar(flx); tend = zeros(1, nV, 1)
            TT.vert_flux!(KA.CPU(), 64)(flx, lo, φ, h, w, [0.25], Val(1), Val(nV), Val(O),
                                        Val(false), ndrange=(1, nV + 1))
            TT.vert_std_tend!(KA.CPU(), 64)(tend, flx, Val(1), Val(nV), ndrange=1)
            # d(hφ)/dt = -(w φ)_top + (w φ)_bot = -dz w dφ/dz with z up (w>0 up)
            exact = [-dz * 0.3 * 2π * cos(2π * z[k]) for k in 1:nV]
            inner = 4:nV-3                                  # away from 2nd-order rows
            push!(errs, maximum(abs.(tend[1, inner, 1] .- exact[inner])) / dz)
        end
        rate = log2(errs[2] / errs[3])
        @info "vertical order $O: errors $errs, rate $rate"
        @test rate > O - 0.3
    end

    @testset "prescribed velocities" begin
        mesh = build_mesh()
        E = mesh.HorzMesh.Edges
        T = mesh.Transport
        T.latEdge .= range(-1.2, 1.2; length=E.nEdges)
        T.lonEdge .= range(0, 2π; length=E.nEdges)
        u = zeros(1, E.nEdges)
        UO.prescribe_velocity!(u, mesh, [3600.0], [600.0], Val(2.0), PrescribeNonDivergent)
        τ = 12 * 86400.0; t = 3600.0 + 1200.0; R = T.sphereRadius[1]
        lat, lonp = T.latEdge, T.lonEdge .- 2π * t / τ
        uu = (1 / τ) .* (10 .* sin.(lonp) .^ 2 .* sin.(2 .* lat) .* cos(π * t / τ) .+ 2π .* cos.(lat))
        vv = (10 / τ) .* sin.(2 .* lonp) .* cos.(lat) .* cos(π * t / τ)
        @test u[1, :] ≈ R .* (uu .* cos.(E.angleEdge) .+ vv .* sin.(E.angleEdge))
        u2 = copy(u)
        UO.prescribe_velocity!(u2, mesh, [3600.0], [600.0], Val(2.0), PrescribeInit)
        @test u2 == u
    end
end
