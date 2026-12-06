# Whole-model reverse-mode AD vs central finite differences on a real
# Polaris-generated input: ocean/planar/manufactured_solution, 200 km, RK4,
# manufactured-solution forcing (momentum + thickness) on.
#
# loss = Σ ssh[end]² after NSTEPS steps of dt = 300 s; gradient w.r.t. the
# initial layer thickness. Three AD paths are run and each compared with FD:
#   1. plain reverse mode over the whole step loop (one Enzyme tape);
#   2. Revolve-checkpointed reverse mode with a script-local model struct
#      (MSModel + Checkpointing.jl @ad_checkpoint), one step at a time;
#   3. the package's own `ocn_run_loop_checkpointed!` (Checkpointing ext) on an
#      `OceanModel` built with `simTime` and `physics` keywords.
# The model must carry `physics` and `simTime`; simTime must be part of the
# checkpointed state so recomputed steps see the right forcing time. Paths 2
# and 3 should agree to round-off.
#
# Initial ssh is an independent input of the first RK stage (pressure gradient
# reads Prog.ssh[end]), so two gradients are checked:
#   "h"    : perturb layerThickness only           (AD: d h)
#   "h+ssh": perturb layerThickness and ssh together (consistent ssh = Σh - H;
#            AD: d h + d ssh)
#
# Run from a directory holding omega.yml + mesh.nc/init.nc/vert_coord.nc:
#   julia --project=examples test/enzyme/test_Enzyme_polaris_ms.jl [omega.yml]
# Env: MS_NSTEPS (default 48), MS_NSNAPS (default 6), MS_SKIP_CHECKPOINT=1.
using Test
using Printf
using Dates
using Enzyme
using Checkpointing
using UnstructuredOceans
import KernelAbstractions as KA

const UO = UnstructuredOceans

const CONFIG  = length(ARGS) >= 1 ? ARGS[1] : "omega.yml"
const NSTEPS  = parse(Int, get(ENV, "MS_NSTEPS", "48"))
const NSNAPS  = parse(Int, get(ENV, "MS_NSNAPS", "6"))
const DO_CHKP = get(ENV, "MS_SKIP_CHECKPOINT", "0") != "1"
const RTOL    = 1e-5

@info "threads" Threads.nthreads()

# ---------------------------------------------------------------- model setup
t0 = time()
Setup, Diag0, Tend0, Prog0 = ocn_init(CONFIG; backend = KA.CPU())
Mesh    = Setup.mesh
physics = ocn_physics(Setup.config, Mesh)
ti_str  = UO.config_get(UO.config_get(Setup.config.namelist, "time_integration"),
                        "config_time_integrator")
integrator = parse_integrator(ti_str)
dtval = Float64(Dates.value(Dates.Second(Setup.timeManager.timeStep)))
nCells = Mesh.HorzMesh.PrimaryCells.nCells
nLev   = Mesh.VertMesh.nVertLevels
@info "setup" CONFIG integrator physics dtval NSTEPS nCells nLev nEdges=Mesh.HorzMesh.Edges.nEdges init_s=time()-t0
@test integrator === RungeKutta4
@test any(f -> f === UO.NormalVelocity.ManufacturedSolutionForcing, physics.forcings)
@test any(f -> f === UO.LayerThickness.ManufacturedThicknessForcing, physics.thicknessForcings)

fresh_prog() = deepcopy(Prog0)

# Guard: AD must not modify the primal mesh or the initial state. (An inactive
# Mesh's `make_zero` may return the primal itself, and d_model.Mesh aliases it.)
const MESH_REF = deepcopy(Mesh)
const PROG_REF = deepcopy(Prog0)
function struct_diffs!(out, a, b, path)
    if a isa AbstractArray{<:Number}
        d = isempty(a) ? 0.0 : Float64(maximum(abs.(a .- b)))
        d > 0 && push!(out, (path, d, Float64(maximum(abs, b; init = 0.0))))
    elseif a isa AbstractArray
        for i in eachindex(a); struct_diffs!(out, a[i], b[i], "$path[$i]"); end
    elseif a isa Number
        a != b && push!(out, (path, Float64(abs(a - b)), Float64(abs(b))))
    elseif isstructtype(typeof(a)) && !(a isa Union{String,Symbol,Function,Type,Module})
        for f in fieldnames(typeof(a))
            isdefined(a, f) && struct_diffs!(out, getfield(a, f), getfield(b, f), "$path.$f")
        end
    end
    return out
end
restore_mesh!() = copyto!(Mesh.HorzMesh.Edges.momentumDel2, MESH_REF.HorzMesh.Edges.momentumDel2)
function check_state_intact(label; expect_intact = false)
    dm = struct_diffs!(Any[], Mesh, MESH_REF, "Mesh")
    dp = struct_diffs!(Any[], Prog0, PROG_REF, "Prog0")
    Lnow = loss_pert(1, 0.0, false)   # with the mesh as left by AD
    @printf("[state check after %s] primal loss now %.15e (orig %.15e); mesh fields changed: %d; Prog0 fields changed: %d\n",
            label, Lnow, L0, length(dm), length(dp))
    for (pth, d, ref) in vcat(dm, dp)
        @printf("    %-55s max|Δ| = %.3e  (max|ref| = %.3e)\n", pth, d, ref)
    end
    @test isempty(dp)
    expect_intact && @test isempty(dm)
    restore_mesh!()     # so later AD calls and FD runs use the original mesh
    return nothing
end
fresh_diag() = UO.DiagnosticVars(Mesh; backend = KA.CPU())
fresh_tend() = UO.TendencyVars(Mesh; backend = KA.CPU())

# ------------------------------------------------------ plain loop / FD primal
function run_plain(Prog, Diag, Tend, Mesh, dt, simTime, integ, physics, nsteps)
    for _ in 1:nsteps
        ocn_timestep(dt, Prog, Diag, Tend, Mesh, integ; physics..., simTime = simTime)
    end
    return sum(abs2, Prog.ssh[end])
end

# perturb initial h[1,j] (and optionally ssh[j]) by ε and return the loss
function loss_pert(j, ε, with_ssh::Bool; mesh = Mesh, ph = physics)
    P = fresh_prog()
    for lvl in eachindex(P.layerThickness)
        P.layerThickness[lvl][1, j] += ε
        with_ssh && (P.ssh[lvl][j] += ε)
    end
    run_plain(P, fresh_diag(), fresh_tend(), mesh, [dtval], zeros(1), integrator,
              ph, NSTEPS)
end

L0 = loss_pert(1, 0.0, false)
# run-to-run reproducibility of the primal (threaded KA CPU kernels)
Lrep = [loss_pert(1, 0.0, false) for _ in 1:4]
@printf("primal repeat losses: %s  max rel spread %.3e\n", string(Lrep),
        (maximum(Lrep) - minimum(Lrep)) / abs(L0))
P_end = fresh_prog(); run_plain(P_end, fresh_diag(), fresh_tend(), Mesh, [dtval], zeros(1),
                                integrator, physics, NSTEPS)
@info "primal" loss = L0 max_ssh0 = maximum(abs, Prog0.ssh[end]) max_ssh_end = maximum(abs, P_end.ssh[end]) h_mean = sum(Prog0.layerThickness[end]) / nCells

# ------------------------------------------------------------ AD: plain loop
function ad_plain()
    P = fresh_prog(); D = fresh_diag(); T = fresh_tend()
    dP = Enzyme.make_zero(P); dD = Enzyme.make_zero(D); dT = Enzyme.make_zero(T)
    simTime = zeros(1); dsimTime = zeros(1)
    _, L = autodiff(ReverseWithPrimal, run_plain, Active,
                    Duplicated(P, dP), Duplicated(D, dD), Duplicated(T, dT),
                    Duplicated(Mesh, Enzyme.make_zero(Mesh)), Const([dtval]),
                    Duplicated(simTime, dsimTime),
                    Const(integrator), Const(physics), Const(NSTEPS))
    gh   = vec(sum(dP.layerThickness))          # Σ over time levels, 1 layer
    gssh = vec(sum(dP.ssh))
    return L, gh, gssh
end

# ------------------------------------------------- AD: Revolve checkpointing
mutable struct MSModel{TS, PH, P, D, T, M, V}
    Prog::P
    Diag::D
    Tend::T
    Mesh::M
    dt::V
    simTime::V
    physics::PH
end
MSModel(::Type{TS}, Prog, Diag, Tend, Mesh, dt, simTime, physics) where {TS} =
    MSModel{TS, typeof(physics), typeof(Prog), typeof(Diag), typeof(Tend),
            typeof(Mesh), typeof(dt)}(Prog, Diag, Tend, Mesh, dt, simTime, physics)

function ms_step!(m::MSModel{TS}) where {TS}
    ocn_timestep(m.dt, m.Prog, m.Diag, m.Tend, m.Mesh, TS; m.physics..., simTime = m.simTime)
    return nothing
end

function ms_loss(model::MSModel, sumbuf, scheme, nsteps::Int)
    @ad_checkpoint scheme for i = 1:nsteps
        ms_step!(model)
    end
    n = length(model.Prog.ssh[end])
    UO.sum_array(KA.CPU(), 1)(sumbuf, model.Prog.ssh[end], n, ndrange = 1)
    return nothing
end

function ad_checkpointed()
    P = fresh_prog(); D = fresh_diag(); T = fresh_tend()
    model   = MSModel(integrator, P, D, T, Mesh, [dtval], zeros(1), physics)
    d_model = MSModel(integrator, Enzyme.make_zero(P), Enzyme.make_zero(D),
                      Enzyme.make_zero(T), Mesh, zeros(1), zeros(1), physics)
    sumbuf = zeros(1); d_sumbuf = ones(1)
    autodiff(Reverse, ms_loss, Const, Duplicated(model, d_model),
             Duplicated(sumbuf, d_sumbuf), Const(Revolve(NSNAPS; verbose = 0)),
             Const(NSTEPS))
    gh   = vec(sum(d_model.Prog.layerThickness))
    gssh = vec(sum(d_model.Prog.ssh))
    return sumbuf[1], gh, gssh
end

# -------------------------- AD: package ocn_run_loop_checkpointed! (OceanModel)
# explicit_visc = true passes viscDel2 (a copy of the mesh's momentumDel2) as the
# models' `viscDel2` field with its own zero shadow, so the viscosity adjoint lands
# in that shadow instead of the (aliased) primal mesh array.
# νval (with explicit_visc) sets a uniform ν₂ in the explicit pair; `mesh` lets
# the auto path run on a modified mesh copy. Returns (L, gh, gssh, d_model).
function ad_pkg_checkpointed(; explicit_visc = false, mesh = Mesh, νval = nothing)
    P = fresh_prog(); D = fresh_diag(); T = fresh_tend()
    ν  = νval === nothing ? copy(mesh.HorzMesh.Edges.momentumDel2) :
                            fill(Float64(νval), mesh.HorzMesh.Edges.nEdges)
    νp  = explicit_visc ? ν : nothing
    dνp = explicit_visc ? zero(ν) : nothing
    model   = OceanModel(integrator, P, D, T, mesh, [dtval];
                         viscDel2 = νp, simTime = zeros(1), physics = physics)
    d_model = OceanModel(integrator, Enzyme.make_zero(P), Enzyme.make_zero(D),
                         Enzyme.make_zero(T), mesh, zeros(1);
                         viscDel2 = dνp, simTime = zeros(1), physics = physics)
    L = ocn_run_loop_checkpointed!(model, d_model, NSTEPS;
                                   mode = Enzyme.Reverse, nsnaps = NSNAPS, verbose = 0)
    gh   = vec(sum(d_model.Prog.layerThickness))
    gssh = vec(sum(d_model.Prog.ssh))
    return L, gh, gssh, d_model
end

# ------------------------------------------------------------------- compare
hscale = sum(Prog0.layerThickness[end]) / nCells
epsilons = (1e-6 * hscale, 1e-5 * hscale)   # ~1e-3 m and ~1e-2 m

function compare(label, gh, gssh; mesh = Mesh, ph = physics)
    results = Dict{String,Any}()
    for (kind, g, with_ssh) in (("h", gh, false), ("h+ssh", gh .+ gssh, true))
        top = partialsortperm(abs.(g), 1:3; rev = true)
        @printf("\n[%s] gradient w.r.t. initial %s   (max|g| = %.6e, ||g||₂ = %.6e)\n",
                label, kind, maximum(abs, g), sqrt(sum(abs2, g)))
        @printf("  %6s %22s %22s %22s %10s %10s %10s\n", "cell", "AD", "FD(ε1)", "FD(ε2)",
                "rel(ε1)", "rel(ε2)", "FDε1vsε2")
        for j in top
            fds = map(ε -> (loss_pert(j, ε, with_ssh; mesh, ph) -
                            loss_pert(j, -ε, with_ssh; mesh, ph)) / (2ε), epsilons)
            rels = map(fd -> abs(g[j] - fd) / abs(fd), fds)
            fdstab = abs(fds[1] - fds[2]) / abs(fds[1])
            @printf("  %6d %22.14e %22.14e %22.14e %10.2e %10.2e %10.2e\n", j, g[j],
                    fds[1], fds[2], rels[1], rels[2], fdstab)
            @test min(rels...) < RTOL
            results["$kind/$j"] = (ad = g[j], fd = fds, rel = rels)
        end
    end
    return results
end

@printf("ε1 = %.3e m, ε2 = %.3e m (mean h = %.3f m), NSTEPS = %d, dt = %.0f s\n",
        epsilons..., hscale, NSTEPS, dtval)

@testset "Polaris manufactured_solution 200km: AD vs FD" begin
    # plain (non-checkpointed) loop
    t = time(); Lp, ghp, gsshp = ad_plain(); tp1 = time() - t
    check_state_intact("plain AD #1")
    t = time(); Lp, ghp, gsshp = ad_plain(); tp2 = time() - t; restore_mesh!()
    @printf("\nplain AD: loss = %.15e (primal %.15e)  first call %.1f s, second call %.2f s\n",
            Lp, L0, tp1, tp2)
    @test isapprox(Lp, L0; rtol = 1e-9)
    compare("plain", ghp, gsshp)

    ghc = nothing; gsshc = nothing
    if DO_CHKP
        try
            t = time(); Lc, ghc, gsshc = ad_checkpointed(); tc1 = time() - t
            check_state_intact("MSModel checkpointed #1")
            t = time(); Lc, ghc, gsshc = ad_checkpointed(); tc2 = time() - t; restore_mesh!()
            @printf("\ncheckpointed AD (Revolve, nsnaps=%d): loss = %.15e  first call %.1f s, second call %.2f s\n",
                    NSNAPS, Lc, tc1, tc2)
            @printf("  max |g_chkp - g_plain| / max|g_plain|: h %.3e, ssh %.3e\n",
                    maximum(abs, ghc .- ghp) / maximum(abs, ghp),
                    maximum(abs, gsshc .- gsshp) / max(maximum(abs, gsshp), eps()))
            @test isapprox(Lc, L0; rtol = 1e-9)
            @test isapprox(ghc, ghp; rtol = 1e-8)
            compare("checkpointed", ghc, gsshc)
        catch err
            @error "checkpointed AD failed" exception = (err, catch_backtrace())
            @test false
        end
        try
            # (1) no caller workaround: physics exactly as returned by ocn_physics
            t = time(); Lk, ghk, gsshk, _ = ad_pkg_checkpointed(); tk1 = time() - t
            check_state_intact("pkg checkpointed #1 (no workaround)"; expect_intact = true)
            t = time(); Lk, ghk, gsshk, _ = ad_pkg_checkpointed(); tk2 = time() - t
            check_state_intact("pkg checkpointed #2 (no workaround)"; expect_intact = true)
            gscale = maximum(abs, ghp)
            @test maximum(abs, ghk .- ghp) / gscale < 1e-12
            @test maximum(abs, gsshk .- gsshp) / gscale < 1e-12
            @printf("\npackage ocn_run_loop_checkpointed! (Revolve, nsnaps=%d): loss = %.15e  first call %.1f s, second call %.2f s\n",
                    NSNAPS, Lk, tk1, tk2)
            @printf("  max |g_pkg - g_plain| / max|g_plain|: h %.3e, ssh %.3e\n",
                    maximum(abs, ghk .- ghp) / maximum(abs, ghp),
                    maximum(abs, gsshk .- gsshp) / max(maximum(abs, gsshp), eps()))
            if ghc !== nothing
                dh   = maximum(abs, ghk .- ghc) / maximum(abs, ghc)
                dssh = maximum(abs, gsshk .- gsshc) / max(maximum(abs, gsshc), eps())
                @printf("  max |g_pkg - g_MSModel| / max|g_MSModel|: h %.3e, ssh %.3e\n", dh, dssh)
                @test dh < 1e-8
                @test dssh < 1e-8
            end
            @test isapprox(Lk, L0; rtol = 1e-9)
            compare("pkg-checkpointed", ghk, gsshk)
        catch err
            @error "package ocn_run_loop_checkpointed! failed" exception = (err, catch_backtrace())
            @test false
        end
        try
            t = time(); Lv, ghv, gsshv, _ = ad_pkg_checkpointed(explicit_visc = true); tv1 = time() - t
            check_state_intact("pkg checkpointed, explicit viscDel2 shadow"; expect_intact = true)
            @printf("\npackage ocn_run_loop_checkpointed! + explicit viscDel2 shadow: loss = %.15e  call %.1f s\n", Lv, tv1)
            @printf("  max |g_viscfix - g_plain| / max|g_plain|: h %.3e, ssh %.3e\n",
                    maximum(abs, ghv .- ghp) / maximum(abs, ghp),
                    maximum(abs, gsshv .- gsshp) / max(maximum(abs, gsshp), eps()))
            @test isapprox(Lv, L0; rtol = 1e-12)
            compare("pkg-checkpointed+viscDel2", ghv, gsshv)
        catch err
            @error "explicit-viscDel2 variant failed" exception = (err, catch_backtrace())
            @test false
        end

        # (2) nonzero ν₂ = NU2
        NU2 = 1e3
        nE  = Mesh.HorzMesh.Edges.nEdges
        # (2a) auto path: mesh copy with momentumDel2 = NU2, physics from ocn_physics
        gha = nothing
        try
            Mν = deepcopy(Mesh); Mν.HorzMesh.Edges.momentumDel2 .= NU2
            La0 = loss_pert(1, 0.0, false; mesh = Mν)
            t = time(); La, gha, gssha, _ = ad_pkg_checkpointed(mesh = Mν); ta = time() - t
            νdev = maximum(abs, Mν.HorzMesh.Edges.momentumDel2 .- NU2)
            @printf("\n[ν₂=%.0e, auto path on mesh copy] loss = %.15e (primal %.15e, ΔL vs ν₂=0: %.6e)  call %.1f s\n",
                    NU2, La, La0, La0 - L0, ta)
            @printf("  mesh-copy momentumDel2 max|Δ| after AD = %.3e\n", νdev)
            @test νdev == 0
            check_state_intact("ν₂ auto path"; expect_intact = true)
            @test isapprox(La, La0; rtol = 1e-12)
            compare("pkg ν₂=1e3 auto", gha, gssha; mesh = Mν)
        catch err
            @error "ν₂ auto-path case failed" exception = (err, catch_backtrace())
            @test false
        end
        # (2b) explicit pair: model viscDel2 = fill(NU2), shadow zeros
        try
            phν = (; physics..., viscDel2 = fill(NU2, nE))
            Lb0 = loss_pert(1, 0.0, false; ph = phν)
            t = time(); Lb, ghb, gsshb, dmb = ad_pkg_checkpointed(explicit_visc = true, νval = NU2); tb = time() - t
            @printf("\n[ν₂=%.0e, explicit viscDel2 pair] loss = %.15e (primal %.15e)  call %.1f s\n",
                    NU2, Lb, Lb0, tb)
            check_state_intact("ν₂ explicit pair"; expect_intact = true)
            @test isapprox(Lb, Lb0; rtol = 1e-12)
            if gha !== nothing
                d = maximum(abs, ghb .- gha) / maximum(abs, gha)
                @printf("  max |g_explicit - g_auto| / max|g|: h %.3e\n", d)
                @test d < 1e-12
            end
            compare("pkg ν₂=1e3 explicit", ghb, gsshb; ph = phν)
            # dL/dν₂ for a uniform ν₂ scaling: Σ shadow vs central FD
            dν = dmb.viscDel2
            ad_nu = sum(dν)
            loss_nu(v) = loss_pert(1, 0.0, false; ph = (; physics..., viscDel2 = fill(v, nE)))
            @printf("  viscDel2 shadow: Σ = %.14e, max|·| = %.3e, nonzero edges %d / %d\n",
                    ad_nu, maximum(abs, dν), count(!iszero, dν), nE)
            for δ in (1e-3 * NU2, 1e-2 * NU2)
                fd_nu = (loss_nu(NU2 + δ) - loss_nu(NU2 - δ)) / (2δ)
                rel = abs(ad_nu - fd_nu) / abs(fd_nu)
                @printf("  dL/dν₂ (uniform): AD %.14e  FD(δ=%.1e) %.14e  rel %.2e\n", ad_nu, δ, fd_nu, rel)
                @test rel < RTOL
            end
        catch err
            @error "ν₂ explicit-pair case failed" exception = (err, catch_backtrace())
            @test false
        end
    end
end
