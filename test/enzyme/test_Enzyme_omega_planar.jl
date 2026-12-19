# Reverse-mode AD vs. central finite differences for the Milestone 4 additions
# to Omega's multilayer dynamics (forward/omega_layered_{horz,vert,hadv,unsplit}.jl),
# on the Polaris barotropic_channel mesh (test/ocn/omega_layered/barotropic_channel:
# 40 cells x 3 layers, walls, columns of 2 and 3 layers).
#
# 1. Every new kernel on its own: L = sum(w .* output) w.r.t. one input array.
# 2. The horizontal tracer advection (standard and FCT) on the active layers.
# 3. Whole RungeKutta4 and ForwardBackward steps (with implicit bottom drag):
#    L = sum(wU .* (u - u0)) + sum(wT .* (T - T0)) w.r.t. the background
#    vertical viscosity and the surface stress.
#
#   julia --project=<repo>/examples <repo>/test/enzyme/test_Enzyme_omega_planar.jl
using Test
using Random
using Dates
using Enzyme
using UnstructuredOceans
import KernelAbstractions as KA

const UOP = UnstructuredOceans
const PDATA = joinpath(@__DIR__, "..", "ocn", "omega_layered")

function pcase_dir(case; edit=identity)
    tmp = mktempdir()
    for f in readdir(joinpath(PDATA, case))
        startswith(f, "omega_record") && continue
        cp(joinpath(PDATA, case, f), joinpath(tmp, f))
    end
    yml = joinpath(tmp, "omega.yml")
    write(yml, edit(read(yml, String)))
    return tmp
end

function psetup(case; edit=identity)
    dir = pcase_dir(case; edit=edit)
    cd(dir) do
        Setup, Diag, Tend, Prog = ocn_init("omega.yml")
        dt = [Dates.value(Millisecond(Setup.timeManager.timeStep)) / 1000]
        integ = UOP.integrator_from_config(Setup.config, dt[1])
        physics = ocn_physics(Setup.config, Setup.mesh)
        return Setup.mesh, Prog, Diag, Tend, physics.layered, integ, dt
    end
end

function pwsum(w, a)
    s = 0.0
    @inbounds for i in eachindex(a)
        s += w[i] * a[i]
    end
    return s
end

"AD gradient `g` of `f` at `x` vs central FD at the `nidx` largest entries of |g|."
function pfd_check(name, f, x, g; nidx=3, rel=1e-6, tol=1e-6)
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

function padfd(name, L, x; runtime_activity=false, kw...)
    dx = zero(x)
    mode = runtime_activity ? set_runtime_activity(Reverse) : Reverse
    autodiff(mode, Const(L), Active, Duplicated(x, dx))
    pfd_check(name, L, x, dx; kw...)
end

rng = MersenneTwister(11)

# implicit bottom drag on, so the whole-step tests see it
const DRAG_ON = s -> replace(s, "BottomDragTendency:\n      Enable: false" =>
                                 "BottomDragTendency:\n      Enable: true",
                             "BottomDragCoeff: 100.0" => "BottomDragCoeff: 1.0e-3")
const PSTATE = psetup("barotropic_channel"; edit=DRAG_ON)
const pm = PSTATE[1]; const pTend = PSTATE[4]; const pL = PSTATE[5]; const pdt = PSTATE[7]
const PH = pm.HorzMesh
const PE = PH.Edges
const PC = PH.PrimaryCells
const PD = PH.DualCells
const PN = pm.VertMesh.nVertLevels
const pnE = PE.nEdges
const pnC = PC.nCells
const pnV = PD.nVertices
const pa = pL.a
const pH = pa.horz
const PVN = Val(PN)
const PVME = Val(size(PC.edgesOnCell, 1))
const PVMEE = Val(size(PE.edgesOnEdge, 2))
const PVVD = Val(PD.vertexDegree)
const pbe = KA.CPU()

# a state that is zero outside the active layers, as in the model
function masked_edge(x)
    y = copy(x)
    for e in 1:pnE, k in 1:PN
        (k >= pa.minLEB[e] && k <= pa.maxLET[e]) || (y[k, e] = 0.0)
    end
    y
end
function masked_cell(x)
    y = copy(x)
    for c in 1:pnC, k in 1:PN
        (k >= pa.minLC[c] && k <= pa.maxLC[c]) || (y[k, c] = 0.0)
    end
    y
end

@testset "Enzyme reverse vs FD: Omega planar kernels" begin
    u = masked_edge(0.1 .* randn(rng, PN, pnE))
    h = masked_cell(30.0 .+ 5.0 .* rand(rng, PN, pnC))
    @testset "vorticity and its normalized forms" begin
        wv = randn(rng, PN, pnV); wn = randn(rng, PN, pnV); wp = randn(rng, PN, pnV)
        fV = PD.fᵛ .+ 1e-4
        vv(uu, hh) = begin
            o1 = zeros(PN, pnV); o2 = zeros(PN, pnV); o3 = zeros(PN, pnV)
            UOP.olh_vort_vertex!(pbe, UOP.column_wg(PN))(o1, o2, o3, hh, uu, PD.cellsOnVertex, PD.edgesOnVertex,
                                          PD.edgeSignOnVertex, PD.kiteAreasOnVertex,
                                          PD.areaTriangle, PE.dcEdge, fV, pa.minLC,
                                          pa.maxLC, pa.minLET, pa.maxLEB, pH.minLVT, pH.maxLVB,
                                          PVN, PVVD, ndrange=(PN, pnV))
            pwsum(wv, o1) + 1e2 * pwsum(wn, o2) + 1e6 * pwsum(wp, o3)
        end
        padfd("olh_vort_vertex! wrt velocity", x -> vv(x, h), u; rel=1e-2)
        padfd("olh_vort_vertex! wrt thickness", x -> vv(u, x), h)
        nr = randn(rng, PN, pnV); np = randn(rng, PN, pnV); we = randn(rng, PN, pnE)
        ve(x) = begin
            a = zeros(PN, pnE); b = zeros(PN, pnE)
            UOP.olh_vort_edge!(pbe, UOP.column_wg(PN))(a, b, x, np, PE.verticesOnEdge, pa.minLET, pa.maxLEB,
                                        PVN, ndrange=(PN, pnE))
            pwsum(we, a) + pwsum(we, b)
        end
        padfd("olh_vort_edge! wrt vertex vorticity", ve, nr; rel=1e-2)
    end
    @testset "divergence and vector Laplacian" begin
        wc = randn(rng, PN, pnC)
        dv(x) = begin
            out = zeros(PN, pnC)
            UOP.olh_vel_div_cell!(pbe, UOP.column_wg(PN))(out, x, PC.nEdgesOnCell, PC.edgesOnCell,
                                           PC.edgeSignOnCell, PE.dvEdge, PC.areaCell, pa.minLC,
                                           pa.maxLC, PVN, PVME, ndrange=(PN, pnC))
            pwsum(wc, out)
        end
        padfd("olh_vel_div_cell! wrt velocity", dv, u; rel=1e-2)
        div = 1e-5 .* randn(rng, PN, pnC); rv = 1e-5 .* randn(rng, PN, pnV)
        we = randn(rng, PN, pnE)
        de(d, r) = begin
            out = zeros(PN, pnE)
            UOP.olh_del2_edge!(pbe, UOP.column_wg(PN))(out, d, r, PE.cellsOnEdge, PE.verticesOnEdge, PE.dcEdge,
                                        PE.dvEdge, pa.minLEB, pa.maxLET, PVN, ndrange=(PN, pnE))
            pwsum(we, out)
        end
        padfd("olh_del2_edge! wrt divergence", x -> de(x, rv), div; rel=1e-2)
        padfd("olh_del2_edge! wrt vorticity", x -> de(div, x), rv; rel=1e-2)
        d2 = masked_edge(1e-9 .* randn(rng, PN, pnE)); wv = randn(rng, PN, pnV)
        dc(x) = begin
            out = zeros(PN, pnC)
            UOP.olh_del2_cell!(pbe, UOP.column_wg(PN))(out, x, PC.nEdgesOnCell, PC.edgesOnCell,
                                        PC.edgeSignOnCell, PE.dvEdge, PC.areaCell, pa.minLEB,
                                        pa.maxLET, pa.minLC, pa.maxLC, PVN, PVME, ndrange=(PN, pnC))
            pwsum(wc, out)
        end
        padfd("olh_del2_cell! wrt Del2Edge", dc, d2; rel=1e-2)
        dvx(x) = begin
            out = zeros(PN, pnV)
            UOP.olh_del2_vertex!(pbe, UOP.column_wg(PN))(out, x, PD.edgesOnVertex, PD.edgeSignOnVertex,
                                          PD.areaTriangle, PE.dcEdge, pa.minLET, pa.maxLEB,
                                          pH.minLVT, pH.maxLVB, PVN, PVVD, ndrange=(PN, pnV))
            pwsum(wv, out)
        end
        padfd("olh_del2_vertex! wrt Del2Edge", dvx, d2; rel=1e-2)
    end
    @testset "PV flux, KE gradient, del2, del4" begin
        nre = 1e-6 .* randn(rng, PN, pnE); npe = 1e-6 .* randn(rng, PN, pnE)
        fh = masked_edge(30.0 .+ rand(rng, PN, pnE)); we = randn(rng, PN, pnE)
        for withF in (true, false)
            pv(x, f) = begin
                out = zeros(PN, pnE)
                UOP.olh_pv_flux!(pbe, UOP.column_wg(PN))(out, nre, npe, f, x, PE.nEdgesOnEdge, PE.edgesOnEdge,
                                          PE.weightsOnEdge, pa.minLEB, pa.maxLET, PVN, PVMEE,
                                          Val(withF), ndrange=(PN, pnE))
                pwsum(we, out)
            end
            padfd("olh_pv_flux! (WithF=$withF) wrt velocity", x -> pv(x, fh), u; rel=1e-2)
            padfd("olh_pv_flux! (WithF=$withF) wrt flux thickness", x -> pv(u, x), fh)
        end
        ke = 1e-3 .* rand(rng, PN, pnC)
        kg(x) = begin
            out = zeros(PN, pnE)
            UOP.olh_ke_grad!(pbe, UOP.column_wg(PN))(out, x, PE.cellsOnEdge, PE.dcEdge, pa.minLEB, pa.maxLET,
                                      PVN, ndrange=(PN, pnE))
            pwsum(we, out)
        end
        padfd("olh_ke_grad! wrt KE", kg, ke; rel=1e-2)
        div = 1e-5 .* randn(rng, PN, pnC); rv = 1e-5 .* randn(rng, PN, pnV)
        # (s: the per-edge HorzMesh mesh scaling, `nothing` when off)
        vd(x, d, s=nothing) = begin
            out = zeros(PN, pnE)
            UOP.olh_vel_diff!(pbe, UOP.column_wg(PN))(out, d, rv, PE.cellsOnEdge, PE.verticesOnEdge, PE.dcEdge,
                                       PE.dvEdge, x, s, pa.minLEB, pa.maxLET, PVN, ndrange=(PN, pnE))
            pwsum(we, out)
        end
        padfd("olh_vel_diff! wrt viscosity", x -> vd(x, div), [10.0])
        padfd("olh_vel_diff! wrt divergence", x -> vd([10.0], x), div; rel=1e-2)
        scale = 1 .+ 0.2 .* rand(rng, pnE)
        padfd("olh_vel_diff! wrt mesh scaling", x -> vd([10.0], div, x), scale)
        d2d = 1e-12 .* randn(rng, PN, pnC); d2v = 1e-12 .* randn(rng, PN, pnV)
        hd(x, d, s=nothing) = begin
            out = zeros(PN, pnE)
            UOP.olh_vel_hyperdiff!(pbe, UOP.column_wg(PN))(out, d, d2v, PE.cellsOnEdge, PE.verticesOnEdge,
                                            PE.dcEdge, PE.dvEdge, x, s, pa.minLEB, pa.maxLET,
                                            PVN, ndrange=(PN, pnE))
            pwsum(we, out)
        end
        padfd("olh_vel_hyperdiff! wrt [ViscDel4, DivFactor]", x -> hd(x, d2d), [1.2e11, 1.0])
        padfd("olh_vel_hyperdiff! wrt Del2DivCell", x -> hd([1.2e11, 1.0], x), d2d; rel=1e-2)
        padfd("olh_vel_hyperdiff! wrt mesh scaling", x -> hd([1.2e11, 1.0], d2d, x), scale .^ 3)
    end
    @testset "vertical tracer advection on the active layers" begin
        tr = 10 .+ rand(rng, 2, PN, pnC); ww = 1e-5 .* randn(rng, PN + 1, pnC)
        wt = randn(rng, 2, PN, pnC); c3 = [0.25]
        for O in (2, 3)
            vs(x) = begin
                fl = zeros(2, PN + 1, pnC); lo = zeros(2, PN + 1, pnC); out = zeros(2, PN, pnC)
                UOP.olv_vert_flux!(pbe, UOP.column_wg(PN + 1))(fl, lo, x, h, ww, c3, pa.minLC, pa.maxLC, Val(2),
                                            PVN, Val(O), Val(false), ndrange=(PN + 1, pnC))
                UOP.olv_vert_std_tend!(pbe, UOP.column_wg(PN))(out, fl, pa.minLC, pa.maxLC, Val(2), PVN,
                                                ndrange=(PN, pnC))
                pwsum(wt, out)
            end
            padfd("olv_vert_flux! + olv_vert_std_tend! (order $O) wrt tracers", vs, tr)
        end
        vf(x) = begin
            fl = zeros(2, PN + 1, pnC); lo = zeros(2, PN + 1, pnC); out = zeros(2, PN, pnC)
            fi = zeros(2, PN, pnC); fo = zeros(2, PN, pnC); wk = zeros(2, PN, pnC)
            UOP.olv_vert_flux!(pbe, UOP.column_wg(PN + 1))(fl, lo, tr, h, x, c3, pa.minLC, pa.maxLC, Val(2), PVN,
                                        Val(3), Val(true), ndrange=(PN + 1, pnC))
            UOP.olv_vert_fct_tend!(pbe, 64)(out, fi, fo, wk, tr, h, x, fl, lo, pdt, pa.minLC,
                                            pa.maxLC, Val(2), PVN, ndrange=pnC)
            pwsum(wt, out)
        end
        # the limiter switches at the kinks of min/max: keep the FD step small
        padfd("olv_vert_flux! + olv_vert_fct_tend! wrt vertical velocity", vf, ww; rel=1e-6,
              tol=1e-4)
    end
    @testset "horizontal tracer advection on the active layers" begin
        tr = 10 .+ rand(rng, 2, PN, pnC); wt = randn(rng, 2, PN, pnC)
        F = masked_edge(30.0 .* 0.1 .* randn(rng, PN, pnE))
        TV = pm.Transport
        VMA = Val(size(TV.advCellsForEdge, 1))
        hs(x) = begin
            ho = zeros(2, PN, pnE); out = zeros(2, PN, pnC)
            UOP.olt_std_flux_edge!(pbe, UOP.column_wg(PN))(ho, x, F, PE.cellsOnEdge, PE.dvEdge,
                                            TV.nAdvCellsForEdge, TV.advCellsForEdge, TV.advCoefs,
                                            TV.advCoefs3rd, TV.advMaskHighOrder, TV.coef3rd,
                                            pa.minLEB, pa.maxLET, Val(2), PVN, VMA, ndrange=(PN, pnE))
            UOP.olt_std_flux_div!(pbe, UOP.column_wg(PN))(out, ho, PC.nEdgesOnCell, PC.edgesOnCell,
                                           PC.edgeSignOnCell, PC.areaCell, pa.minLEB, pa.maxLET,
                                           pa.minLC, pa.maxLC, Val(2), PVN, PVME, ndrange=(PN, pnC))
            pwsum(wt, out)
        end
        padfd("olt_std_flux_edge! + olt_std_flux_div! wrt tracers", hs, tr; rel=1e-2)
        hf(x) = begin
            hp = zeros(PN, pnC); hpi = zeros(PN, pnC); tmn = zeros(2, PN, pnC); tmx = zeros(2, PN, pnC)
            hi = zeros(2, PN, pnE); lo = zeros(2, PN, pnE); wk = zeros(2, PN, pnC)
            fi = zeros(2, PN, pnC); fo = zeros(2, PN, pnC); out = zeros(2, PN, pnC)
            UOP.olt_hprov!(pbe, UOP.column_wg(PN))(hp, hpi, h, F, PC.nEdgesOnCell, PC.edgesOnCell,
                                    PC.edgeSignOnCell, PE.dvEdge, PC.areaCell, pdt, pa.minLC,
                                    pa.maxLC, PVN, PVME, ndrange=(PN, pnC))
            UOP.olt_minmax!(pbe, UOP.column_wg(PN))(tmn, tmx, x, PC.nEdgesOnCell, PC.cellsOnCell, pa.minLC,
                                     pa.maxLC, Val(2), PVN, PVME, ndrange=(PN, pnC))
            UOP.olt_fct_edge_flux!(pbe, UOP.column_wg(PN))(hi, lo, x, F, PE.cellsOnEdge, PE.dvEdge,
                                            TV.nAdvCellsForEdge, TV.advCellsForEdge, TV.advCoefs,
                                            TV.advCoefs3rd, TV.advMaskHighOrder, TV.coef3rd,
                                            pa.minLEB, pa.maxLET, pa.minLC, pa.maxLC, Val(2), PVN,
                                            VMA, ndrange=(PN, pnE))
            UOP.olt_fct_in_out!(pbe, UOP.column_wg(PN))(wk, fi, fo, x, h, hpi, lo, hi, tmn, tmx,
                                         PC.nEdgesOnCell, PC.edgesOnCell, PC.edgeSignOnCell,
                                         PC.areaCell, pdt, pa.minLEB, pa.maxLET, pa.minLC,
                                         pa.maxLC, Val(2), PVN, PVME, ndrange=(PN, pnC))
            UOP.olt_fct_rescale!(pbe, UOP.column_wg(PN))(hi, fi, fo, PE.cellsOnEdge, pa.minLEB, pa.maxLET,
                                          Val(2), PVN, ndrange=(PN, pnE))
            UOP.olt_fct_accumulate!(pbe, UOP.column_wg(PN))(out, wk, hi, PC.nEdgesOnCell, PC.edgesOnCell,
                                             PC.edgeSignOnCell, PC.areaCell, pa.minLEB, pa.maxLET,
                                             pa.minLC, pa.maxLC, Val(2), PVN, PVME, ndrange=(PN, pnC))
            pwsum(wt, out)
        end
        # the limiter switches at the kinks of min/max: keep the FD step small
        padfd("olt_* FCT horizontal advection wrt tracers", hf, tr; rel=1e-7, tol=1e-5)
    end
    @testset "unsplit update kernels" begin
        t = masked_edge(1e-6 .* randn(rng, PN, pnE)); we = randn(rng, PN, pnE)
        uv(x) = begin
            out = zeros(PN, pnE)
            UOP.olu_update_velocity!(pbe, UOP.column_wg(PN))(out, u, x, pdt, pa.minLEB, pa.maxLET, Val(1 / 6),
                                              PVN, ndrange=(PN, pnE))
            pwsum(we, out)
        end
        padfd("olu_update_velocity! wrt tendency", uv, t; rel=1e-2)
        ac(x) = begin
            out = copy(u)
            UOP.olu_accumulate!(pbe, UOP.column_wg(PN))(out, x, pdt, pa.minLEB, pa.maxLET, Val(1 / 3), PVN,
                                         ndrange=(PN, pnE))
            pwsum(we, out)
        end
        padfd("olu_accumulate! wrt tendency", ac, t; rel=1e-2)
        tr = 10 .+ rand(rng, 2, PN, pnC); tt = 1e-4 .* randn(rng, 2, PN, pnC)
        h1 = masked_cell(h .+ 1e-3 .* rand(rng, PN, pnC)); wt = randn(rng, 2, PN, pnC)
        tw(x) = begin
            acc = zeros(2, PN, pnC)
            UOP.olu_weight_tracers!(pbe, UOP.column_wg(PN))(acc, x, h, pa.minLC, pa.maxLC, Val(2), PVN,
                                             ndrange=(PN, pnC))
            UOP.olu_accumulate_tracers!(pbe, UOP.column_wg(PN))(acc, tt, pdt, pa.minLC, pa.maxLC, Val(1 / 6),
                                                 Val(2), PVN, ndrange=(PN, pnC))
            UOP.olu_finalize_tracers!(pbe, UOP.column_wg(PN))(acc, h1, pa.minLC, pa.maxLC, Val(2), PVN,
                                               ndrange=(PN, pnC))
            pwsum(wt, acc)
        end
        padfd("olu_weight/accumulate/finalize_tracers! wrt tracers", tw, tr)
        tu(x) = begin
            out = zeros(2, PN, pnC)
            UOP.olu_update_tracers!(pbe, UOP.column_wg(PN))(out, tr, h, x, tt, pdt, pa.minLC, pa.maxLC,
                                             Val(0.5), Val(2), PVN, ndrange=(PN, pnC))
            pwsum(wt, out)
        end
        padfd("olu_update_tracers! wrt new thickness", tu, h1)
    end
end

# ---------------------------------------------------------------------------
# whole steps
# ---------------------------------------------------------------------------
function prun_loss(L, Prog, Diag, Tend, mesh, dt, simTime, integ, nsteps, u0, wU, T0, wT)
    UOP.layered_init!(L, Prog, mesh, dt)
    for _ in 1:nsteps
        UOP.layered_step!(L, dt, Prog, Diag, Tend, mesh, integ; simTime=simTime)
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

function ploss_with(state, field, x, nsteps, wU, wT)
    mesh, Prog, Diag, Tend, L, integ, dt = deepcopy(state)
    getfield(L.a, field) .= x
    u0 = copy(Prog.normalVelocity[end]); T0 = copy(Prog.tracers[end])
    prun_loss(L, Prog, Diag, Tend, mesh, dt, zeros(1), integ, nsteps, u0, wU, T0, wT)
end

@testset "Enzyme reverse vs FD: Omega multilayer RK4 / Forward-Backward steps" begin
    for (stepper, yml) in (("RK4", "RungeKutta4"), ("Forward-Backward", "Forward-Backward"))
        state = psetup("barotropic_channel"; edit=s -> DRAG_ON(replace(s,
            "TimeStepper: SplitExplicitRK2" => "TimeStepper: $yml")))
        @test UOP.layered_options(state[5]).stepper === (stepper == "RK4" ? :rk4 : :fb)
        nsteps = 3
        Mesh_, Prog, Diag, Tend, L, integ_, dt_ = deepcopy(state)
        u0 = copy(Prog.normalVelocity[end]); wU = randn(rng, size(u0))
        T0 = copy(Prog.tracers[end]); wT = randn(rng, size(T0))
        dL = Enzyme.make_zero(L); dProg = Enzyme.make_zero(Prog)
        dDiag = Enzyme.make_zero(Diag); dTend = Enzyme.make_zero(Tend)
        autodiff(Reverse, prun_loss, Active, Duplicated(L, dL), Duplicated(Prog, dProg),
                 Duplicated(Diag, dDiag), Duplicated(Tend, dTend),
                 Duplicated(Mesh_, Enzyme.make_zero(Mesh_)), Const(dt_),
                 Duplicated(zeros(1), zeros(1)), Const(integ_), Const(nsteps), Const(u0),
                 Const(wU), Const(T0), Const(wT))
        for field in (:vmixParams, :normalStress)
            x0 = copy(getfield(state[5].a, field))
            g = getfield(dL.a, field)
            # background viscosity (vmixParams[2]); the surface stress as a whole
            d = field === :vmixParams ? (z = zero(x0); z[2] = x0[2]; z) : copy(x0)
            gad = sum(g .* d)
            ε = 1e-4
            gfd = (ploss_with(state, field, x0 .+ ε .* d, nsteps, wU, wT) -
                   ploss_with(state, field, x0 .- ε .* d, nsteps, wU, wT)) / (2ε)
            rel = abs(gad - gfd) / max(abs(gfd), 1e-300)
            @info "AD vs FD: $stepper $nsteps steps, d/d $field (relative)" g_ad = gad g_fd = gfd rel
            @test abs(gfd) > 0
            # the viscosity changes the loss only weakly (central differences
            # keep ~5 digits), the surface stress strongly
            @test rel < (field === :vmixParams ? 1e-5 : 1e-6)
        end
    end
end
