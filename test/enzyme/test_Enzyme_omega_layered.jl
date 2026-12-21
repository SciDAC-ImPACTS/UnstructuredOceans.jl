# Reverse-mode AD vs. central finite differences for Omega's multilayer
# split-explicit dynamics (src/forward/omega_layered.jl), on the 16-cell,
# 100-layer Polaris ocean/column mesh (test/ocn/omega_layered/inertial).
#
# 1. Every new kernel on its own: L = sum(w .* output) w.r.t. one input array.
# 2. Whole steps (layered_init! + layered_step!), all column physics on
#    (Coriolis, implicit bottom drag, del4, FCT tracer advection, FiniteVolume
#    pressure gradient, vertical advection, shear and convective mixing), and the
#    surface-stress / restoring case: L = sum(wU .* (u - u0)) + sum(wT .* (T - T0))
#    after a few steps, w.r.t. the bottom-drag coefficient, the background
#    viscosity, the linear-EOS dT coefficient, the shear base value, the surface
#    stress and the restoring target (relative perturbations that keep the column
#    horizontally uniform, so no limiter switches between the FD samples).
#
#   julia --project=<repo>/examples <repo>/test/enzyme/test_Enzyme_omega_layered.jl
using Test
using Random
using Dates
using Enzyme
using UnstructuredOceans
import KernelAbstractions as KA

const UOL = UnstructuredOceans
const DATA = joinpath(@__DIR__, "..", "ocn", "omega_layered")

function case_dir(case; edit=identity)
    tmp = mktempdir()
    for f in readdir(joinpath(DATA, case))
        cp(joinpath(DATA, case, f), joinpath(tmp, f))
    end
    yml = joinpath(tmp, "omega.yml")
    write(yml, edit(read(yml, String)))
    return tmp
end

function setup_case(case; edit=identity)
    dir = case_dir(case; edit=edit)
    cd(dir) do
        Setup, Diag, Tend, Prog = ocn_init("omega.yml")
        dt = [Dates.value(Millisecond(Setup.timeManager.timeStep)) / 1000]
        integ = UOL.integrator_from_config(Setup.config, dt[1])
        physics = ocn_physics(Setup.config, Setup.mesh)
        return Setup.mesh, Prog, Diag, Tend, physics.layered, integ, dt
    end
end

function wsum(w, a)
    s = 0.0
    @inbounds for i in eachindex(a)
        s += w[i] * a[i]
    end
    return s
end

"AD gradient `g` of `f` at `x` vs central FD at the `nidx` largest entries of |g|."
function fd_check(name, f, x, g; nidx=3, rel=1e-6, tol=1e-6)
    idx = partialsortperm(vec(abs.(g)), 1:min(nidx, length(g)); rev=true)
    worst = 0.0
    for i in idx
        ε = rel * max(abs(x[i]), 1e-3)
        xp = copy(x); xp[i] += ε
        xm = copy(x); xm[i] -= ε
        gfd = (f(xp) - f(xm)) / (2ε)
        worst = max(worst, abs(g[i] - gfd) / max(abs(gfd), 1e-300))
    end
    @info "AD vs FD: $name" max_rel_err = worst
    @test maximum(abs, g) > 0
    @test worst < tol
    return worst
end

function adfd(name, L, x; kw...)
    dx = zero(x)
    autodiff(Reverse, Const(L), Active, Duplicated(x, dx))
    fd_check(name, L, x, dx; kw...)
end

rng = MersenneTwister(7)

mesh0, Prog0, Diag0, Tend0, L0, integ, dt = setup_case("inertial")
const HM = mesh0.HorzMesh
const E = HM.Edges
const C = HM.PrimaryCells
const N = mesh0.VertMesh.nVertLevels
const nE = E.nEdges
const nC = C.nCells
const a0 = L0.a
const VN = Val(N)
const VME = Val(size(C.edgesOnCell, 1))
const VMEE = Val(size(E.edgesOnEdge, 2))
const be = KA.CPU()

@testset "Enzyme reverse vs FD: Omega multilayer kernels" begin
    u = 0.1 .* randn(rng, N, nE)
    h = 3.9 .+ 0.1 .* rand(rng, N, nC)
    fE = E.fᵉ
    @testset "Coriolis acceleration" begin
        base = 1e-6 .* randn(rng, N, nE); w = randn(rng, N, nE)
        adfd("ol_coriolis! wrt u", x -> begin
            out = zeros(N, nE)
            UOL.ol_coriolis!(be, UOL.column_wg(N))(out, base, x, fE, E.nEdgesOnEdge, E.edgesOnEdge,
                                     E.weightsOnEdge, a0.minLEB, a0.maxLET, VN, VMEE, ndrange=(N, nE))
            wsum(w, out)
        end, u; rel=1e-2)   # linear in u: a large step keeps FD free of cancellation
    end
    @testset "baroclinic update with barotropic forcing" begin
        it = 1e-5 .* randn(rng, N, nE); ub = 0.01 .* randn(rng, N, nE)
        w = randn(rng, N, nE); wf = randn(rng, nE)
        f(x, m) = begin
            out = zeros(N, nE); fo = zeros(nE)
            UOL.ol_bcl_update!(be, 64)(out, fo, ub, x, m, a0.minLEB, a0.maxLET, dt, VN, ndrange=nE)
            wsum(w, out) + 1e3 * wsum(wf, fo)
        end
        me = 3.9 .+ 0.1 .* rand(rng, N, nE)
        adfd("ol_bcl_update! wrt tendency", x -> f(x, me), it)
        adfd("ol_bcl_update! wrt edge thickness", x -> f(it, x), me)
    end
    @testset "barotropic subcycle" begin
        uc = 0.1 .* randn(rng, nE); p = 1e3 .* randn(rng, nC); pb = 1e3 .* randn(rng, nC)
        F = 1e-5 .* randn(rng, nE); dm = 1e-3 .+ 1e-6 .* rand(rng, nC)
        bt = 390.0 .+ rand(rng, nE); pr = 1e3 .* randn(rng, nC)
        w = randn(rng, nE); wc = randn(rng, nC)
        vel(x, G) = begin
            out = zeros(nE)
            UOL.ol_btr_velocity!(be, 64)(out, uc, x, p, pb, F, fE, E.nEdgesOnEdge, E.edgesOnEdge,
                                         E.weightsOnEdge, E.cellsOnEdge, E.dcEdge, dm, a0.minLEB,
                                         a0.maxLET, dt, Val(G), Val(20), VMEE, ndrange=nE)
            wsum(w, out)
        end
        adfd("ol_btr_velocity! predictor wrt u", x -> vel(x, 0.0), uc)
        adfd("ol_btr_velocity! corrector wrt u", x -> vel(x, UOL.SE_GAMMA2), uc)
        prs(x, pred) = begin
            out = zeros(nC)
            UOL.ol_btr_pressure!(be, 64)(out, p, pb, pr, uc, x, bt, C.nEdgesOnCell, C.edgesOnCell,
                                         C.edgeSignOnCell, E.dvEdge, C.areaCell, E.cellsOnEdge,
                                         a0.minLEB, a0.maxLET, dt, Val(UOL.SE_GAMMA1),
                                         Val(UOL.SE_GAMMA2), Val(20), VME, Val(pred), ndrange=nC)
            wsum(wc, out)
        end
        adfd("ol_btr_pressure! predictor wrt u", x -> prs(x, true), uc)
        adfd("ol_btr_pressure! corrector wrt u", x -> prs(x, false), uc)
        acc(x) = begin
            un = copy(uc); fl = zeros(nE)
            UOL.ol_btr_accumulate!(be, 64)(un, fl, uc, x, p, pb, pr, bt, E.cellsOnEdge,
                                           a0.minLEB, a0.maxLET, ndrange=nE)
            wsum(w, un) + wsum(w, fl)
        end
        adfd("ol_btr_accumulate! wrt corrector velocity", acc, uc)
    end
    @testset "transport velocity and velocity split" begin
        ub = 0.1 .* randn(rng, nE); fl = 1e6 .* randn(rng, nE); w = randn(rng, N, nE)
        tv(x) = begin
            out = zeros(N, nE); add = zeros(N, nE)
            UOL.ol_transport_velocity!(be, 64)(out, add, ub, x, fl, h, E.cellsOnEdge, a0.minLEB,
                                               a0.maxLET, VN, ndrange=nE)
            wsum(w, out) + wsum(w, add)
        end
        adfd("ol_transport_velocity! wrt baroclinic velocity", tv, u)
        sp(x) = begin
            out = zeros(nE)
            UOL.ol_velocity_split!(be, 64)(out, u, x, E.cellsOnEdge, a0.minLEB, a0.maxLET, VN,
                                           ndrange=nE)
            wsum(view(w, 1, :), out)
        end
        adfd("ol_velocity_split! wrt thickness", sp, h)
    end
    @testset "vertical pseudo-velocity and vertical advection" begin
        fh = 3.9 .+ 0.1 .* rand(rng, N, nE); tg = 3.9 .+ 0.1 .* rand(rng, N, nC)
        w1 = randn(rng, N + 1, nC)
        wv(x) = begin
            out = zeros(N + 1, nC)
            UOL.ol_vert_pseudo_velocity!(be, out, x, fh, h, tg, C.nEdgesOnCell, C.edgesOnCell,
                                         C.edgeSignOnCell, E.dvEdge, C.areaCell, a0.maxLET,
                                         a0.minLC, a0.maxLC, dt, Val(1.0), VN, VME)
            wsum(w1, out)
        end
        adfd("ol_vert_pseudo_velocity! wrt velocity", wv, u; rel=1e-2)   # linear in u
        ww = 1e-4 .* randn(rng, N + 1, nC); wt = randn(rng, N, nC)
        th(x) = begin
            out = zeros(N, nC)
            UOL.ol_thickness_tendency!(be, UOL.column_wg(N))(out, fh, u, x, C.nEdgesOnCell, C.edgesOnCell,
                                               C.edgeSignOnCell, E.dvEdge, C.areaCell, a0.minLEB,
                                               a0.maxLET, a0.minLC, a0.maxLC, VN, VME, Val(true),
                                               Val(true), ndrange=(N, nC))
            wsum(wt, out)
        end
        adfd("ol_thickness_tendency! wrt vertical velocity", th, ww)
        we = randn(rng, N, nE)
        va(x) = begin
            out = zeros(N, nE)
            UOL.ol_velocity_vadv!(be, UOL.column_wg(N))(out, x, fh, ww, E.cellsOnEdge, a0.minLEB, a0.maxLET, VN,
                                          ndrange=(N, nE))
            wsum(we, out)
        end
        adfd("ol_velocity_vadv! wrt velocity", va, u)
        pv(x) = begin
            out = zeros(N, nC)
            UOL.ol_prov_thickness!(be, UOL.column_wg(N))(out, h, fh, x, C.nEdgesOnCell, C.edgesOnCell,
                                           C.edgeSignOnCell, E.dvEdge, C.areaCell, a0.minLEB,
                                           a0.maxLET, a0.minLC, a0.maxLC, dt, VN, VME, ndrange=(N, nC))
            wsum(wt, out)
        end
        adfd("ol_prov_thickness! wrt transport velocity", pv, u; rel=1e-2)   # linear in u
    end
    @testset "surface stress, restoring, kinetic energy" begin
        st = 0.1 .* randn(rng, nE); me = 3.9 .+ 0.1 .* rand(rng, N, nE); we = randn(rng, N, nE)
        ss(x) = begin
            out = zeros(N, nE)
            UOL.ol_sfc_stress!(be, 64)(out, x, me, a0.minLEB, a0.maxLET, ndrange=nE)
            wsum(we, out)
        end
        adfd("ol_sfc_stress! wrt surface stress", ss, st)
        tr = 10 .+ rand(rng, 2, N, nC); cl = 10 .+ rand(rng, 2, nC); wtr = randn(rng, 2, N, nC)
        rs(x) = begin
            out = zeros(2, N, nC)
            UOL.ol_restoring!(be, 64)(out, x, cl, [1.585e-5], a0.minLC, Val((2,)), ndrange=nC)
            wsum(wtr, out)
        end
        adfd("ol_restoring! wrt tracers", rs, tr)
        wk = randn(rng, N, nC)
        ke(x) = begin
            out = zeros(N, nC)
            UOL.ol_ke_cell!(be, UOL.column_wg(N))(out, x, C.nEdgesOnCell, C.edgesOnCell, E.dvEdge, E.dcEdge,
                                    C.areaCell, a0.minLC, a0.maxLC, a0.minLEB, a0.maxLET, VN, VME,
                                    ndrange=(N, nC))
            wsum(wk, out)
        end
        adfd("ol_ke_cell! wrt velocity", ke, u)
    end
    @testset "thickness and tracer updates" begin
        tr = 10 .+ rand(rng, 2, N, nC); tt = 1e-4 .* randn(rng, 2, N, nC)
        ht = 1e-6 .* randn(rng, N, nC); hn = h .+ 1e-3 .* rand(rng, N, nC)
        wtr = randn(rng, 2, N, nC)
        for final in (true, false)
            up(x) = begin
                out = zeros(2, N, nC)
                UOL.ol_update_tracers!(be, UOL.column_wg(N))(out, tr, h, hn, x, ht, dt, a0.minLC, a0.maxLC,
                                               Val(final), Val(2), VN, ndrange=(N, nC))
                wsum(wtr, out)
            end
            adfd("ol_update_tracers! (final=$final) wrt tracer tendency", up, tt)
        end
        wt = randn(rng, N, nC)
        uh(x) = begin
            out = zeros(N, nC)
            UOL.ol_update_thickness!(be, UOL.column_wg(N))(out, h, x, dt, a0.minLC, a0.maxLC, Val(0.5), VN,
                                             ndrange=(N, nC))
            wsum(wt, out)
        end
        adfd("ol_update_thickness! wrt tendency", uh, ht)
        wb = randn(rng, nC)
        rp(x) = begin
            out = zeros(nC)
            UOL.ol_btr_pressure_reset!(be, 64)(out, x, a0.botDepth, ndrange=nC)
            wsum(wb, out)
        end
        adfd("ol_btr_pressure_reset! wrt column thickness", rp, 390 .+ rand(rng, nC))
    end
end

# ---------------------------------------------------------------------------
# whole steps
# ---------------------------------------------------------------------------
# L = sum(wU .* (u - u0)) + sum(wT .* (tracers - tracers0)): linear in the
# change of the state, with no large constant part, so that central differences
# keep their digits
function run_loss(L, Prog, Diag, Tend, mesh, dt, simTime, integ, nsteps, u0, wU, T0, wT)
    UOL.layered_init!(L, Prog, mesh, dt)
    for _ in 1:nsteps
        UOL.layered_step!(L, dt, Prog, Diag, Tend, mesh, integ; simTime=simTime)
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

"loss with parameter array `field` of `L.a` (or `:eos`) replaced by `x`"
function loss_with(state, field, x, nsteps, wU, wT)
    mesh, Prog, Diag, Tend, L, integ, dt = deepcopy(state)
    target = field === :eos ? L.eos.coeffs : getfield(L.a, field)
    target .= x
    u0 = copy(Prog.normalVelocity[end]); T0 = copy(Prog.tracers[end])
    run_loss(L, Prog, Diag, Tend, mesh, dt, zeros(1), integ, nsteps, u0, wU, T0, wT)
end

@testset "Enzyme reverse vs FD: Omega multilayer whole steps" begin
    for (case, nsteps, fields) in (
            ("inertial", 2, (:dragParams, :vmixParams)),
            # dRho/dT in the case without a pressure gradient: in the
            # horizontally uniform column the pressure gradient is round-off,
            # whose finite differences are noise
            ("vmix_stable_restoring", 3, (:normalStress, :climo, :vmixParams, :eos)))
        state = case == "inertial" ? (mesh0, Prog0, Diag0, Tend0, L0, integ, dt) :
                                     setup_case(case)
        Mesh_, Prog, Diag, Tend, L, integ_, dt_ = deepcopy(state)
        u0 = copy(Prog.normalVelocity[end]); wU = randn(rng, size(u0))
        T0 = copy(Prog.tracers[end]); wT = randn(rng, size(T0))
        dL = Enzyme.make_zero(L); dProg = Enzyme.make_zero(Prog)
        dDiag = Enzyme.make_zero(Diag); dTend = Enzyme.make_zero(Tend)
        autodiff(Reverse, run_loss, Active, Duplicated(L, dL), Duplicated(Prog, dProg),
                 Duplicated(Diag, dDiag), Duplicated(Tend, dTend),
                 Duplicated(Mesh_, Enzyme.make_zero(Mesh_)), Const(dt_),
                 Duplicated(zeros(1), zeros(1)), Const(integ_), Const(nsteps), Const(u0),
                 Const(wU), Const(T0), Const(wT))
        for field in fields
            x0 = copy(field === :eos ? state[5].eos.coeffs : getfield(state[5].a, field))
            g = field === :eos ? dL.eos.coeffs : getfield(dL.a, field)
            # the surface stress and the restoring target are perturbed as a whole
            # (x0 -> (1+ε) x0) so that the column stays horizontally uniform: a
            # one-edge perturbation would create vertical velocities whose sign
            # flips across the FD samples (the upwind/FCT kink at w = 0)
            dirs = field in (:normalStress, :climo) ? [("all", copy(x0))] :
                   [("[$i]", (d = zero(x0); d[i] = max(abs(x0[i]), 1e-8); d))
                    for i in (field === :dragParams ? [1] :
                              field === :vmixParams ? (g[5] != 0 ? [2, 5] : [2]) : [1])]
            for (lbl, d) in dirs
                gad = sum(g .* d)
                # dRho/dT changes the loss only weakly (through N^2 and the
                # specific volume): a larger step lifts the FD above round-off
                ε = field === :eos ? 1e-2 : 1e-4
                gfd = (loss_with(state, field, x0 .+ ε .* d, nsteps, wU, wT) -
                       loss_with(state, field, x0 .- ε .* d, nsteps, wU, wT)) / (2ε)
                rel = abs(gad - gfd) / max(abs(gfd), 1e-300)
                @info "AD vs FD: $case $nsteps steps, d/d $field$lbl (relative)" g_ad = gad g_fd = gfd rel
                @test abs(gfd) > 0
                @test rel < 1e-5
            end
        end
    end
end
