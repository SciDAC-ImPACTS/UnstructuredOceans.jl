# The optional derivative rules of the FCT limiters (yaml `Advection: FCTDerivative`,
# TracerTendency.fct_limit / fct_bound / fct_pos / fct_neg / fct_rescaled): Band (factor
# held constant within tol*|T| of a limiter kink, exact derivative beyond 2 tol*|T|) and
# Frozen (no factor carries a derivative), both with the bound-tie and flux-sign rules.
# Stock is the default and is not changed.
#
# On the Polaris barotropic_channel mesh (test/ocn/omega_layered/barotropic_channel:
# 40 cells x 3 layers), CPU, for the multilayer kernels (olt_* horizontal, olv_*
# vertical) and the Milestone 2 kernels (TracerTendency fct_* / vert_fct_tend!):
# 1. yaml parsing;
# 2. values: every output of the FCT chain is bitwise the stock one, for a generic
#    state and for a state with kinks (local extrema with pure outflow, uniform blocks);
# 3. AD vs central FD at a generic state (no factor near a kink): Band = the exact
#    derivative (= stock AD);
# 4. Frozen: AD vs central FD of the map with the limiter factors held at their
#    base values;
# 5. at a kinked state, a 1e-13 perturbation of the state changes the Band and Frozen
#    gradients by < 1e-5 relative (the stock gradient jumps by up to O(1) here);
# 6. (twin tree) the 2-D split vertical kernels of the GPU path (olv_vert_fct_bounds! +
#    olv_vert_fct_apply!) run the chains above too and agree with olv_vert_fct_tend!.
#
#   julia --project=<repo>/examples <repo>/test/enzyme/test_Enzyme_fct_deriv.jl
using Test
using Random
using Dates
using Enzyme
using UnstructuredOceans
import KernelAbstractions as KA

const UOF = UnstructuredOceans
const FTT = UOF.TracerTendency
const FDATA = joinpath(@__DIR__, "..", "ocn", "omega_layered", "barotropic_channel")

function fsetup(; edit=identity)
    tmp = mktempdir()
    for f in readdir(FDATA)
        startswith(f, "omega_record") && continue
        cp(joinpath(FDATA, f), joinpath(tmp, f))
    end
    yml = joinpath(tmp, "omega.yml")
    write(yml, edit(read(yml, String)))
    cd(tmp) do
        Setup, Diag, Tend, Prog = ocn_init("omega.yml")
        dt = [Dates.value(Millisecond(Setup.timeManager.timeStep)) / 1000]
        physics = ocn_physics(Setup.config, Setup.mesh)
        return Setup.mesh, physics.layered, dt
    end
end

const FM, FL, FDT = fsetup()
const FH = FM.HorzMesh; const FE = FH.Edges; const FC = FH.PrimaryCells
const FN = FM.VertMesh.nVertLevels; const fnE = FE.nEdges; const fnC = FC.nCells
const fa = FL.a; const FTV = FM.Transport
const FVN = Val(FN); const FVME = Val(size(FC.edgesOnCell, 1)); const FVMA = Val(size(FTV.advCellsForEdge, 1))
const fbe = KA.CPU()
# test time steps with limiter increments of O(0.1) of the tracer differences (the channel's own
# dt gives CFL ~1e-5: increments of the order of tol*|T|, where Band differs from the exact
# derivative by design); set below from the transports
const DTH = [0.0]; const DTV = [0.0]
const STOCK = Val(nothing)
const BAND = Val((:band, 1.0e-9))
const FROZEN = Val((:frozen, 1.0e-9))

fmask_edge(x) = (y = copy(x); for e in 1:fnE, k in 1:FN
                     (fa.minLEB[e] <= k <= fa.maxLET[e]) || (y[k, e] = 0.0) end; y)
fmask_cell(x) = (y = copy(x); for c in 1:fnC, k in 1:FN
                     (fa.minLC[c] <= k <= fa.maxLC[c]) || (y[k, c] = 0.0) end; y)
fmask_tr(x) = (y = copy(x); for c in 1:fnC, k in 1:FN
                   (fa.minLC[c] <= k <= fa.maxLC[c]) || (y[:, k, c] .= 0.0) end; y)
fwsum(w, a) = (s = 0.0; @inbounds(for i in eachindex(a); s += w[i] * a[i]; end); s)

# ---------------------------------------------------------------- the chains
# tree B (2-D GPU layered kernels: one work-item per (layer, column)) or tree A (1-D)
const TREEB = isdefined(UOF, :column_wg)
_kh(k) = TREEB ? k(fbe, UOF.column_wg(FN)) : k(fbe, 64)
_nh(n) = TREEB ? (FN, n) : n
_kv(k) = TREEB ? k(fbe, UOF.column_wg(FN + 1)) : k(fbe, 64)
_nv(n) = TREEB ? (FN + 1, n) : n
# multilayer horizontal FCT (layered_tracer_hadv!): L = sum(wt .* tendency);
# fix = (fi, fo): limiter factors overwritten with fixed values (the frozen-limiter map);
# keep: a Vector that receives every intermediate array
function lh(x, F, h, wt, fd; fix=nothing, keep=nothing)
    hp = zeros(FN, fnC); hpi = zeros(FN, fnC); tmn = zeros(2, FN, fnC); tmx = zeros(2, FN, fnC)
    hi = zeros(2, FN, fnE); lo = zeros(2, FN, fnE); wk = zeros(2, FN, fnC)
    fi = zeros(2, FN, fnC); fo = zeros(2, FN, fnC); out = zeros(2, FN, fnC)
    _kh(UOF.olt_hprov!)(hp, hpi, h, F, FC.nEdgesOnCell, FC.edgesOnCell, FC.edgeSignOnCell,
                            FE.dvEdge, FC.areaCell, DTH, fa.minLC, fa.maxLC, FVN, FVME, ndrange=_nh(fnC))
    _kh(UOF.olt_minmax!)(tmn, tmx, x, FC.nEdgesOnCell, FC.cellsOnCell, fa.minLC, fa.maxLC,
                             Val(2), FVN, FVME, fd, ndrange=_nh(fnC))
    _kh(UOF.olt_fct_edge_flux!)(hi, lo, x, F, FE.cellsOnEdge, FE.dvEdge, FTV.nAdvCellsForEdge,
                                    FTV.advCellsForEdge, FTV.advCoefs, FTV.advCoefs3rd,
                                    FTV.advMaskHighOrder, FTV.coef3rd, fa.minLEB, fa.maxLET,
                                    fa.minLC, fa.maxLC, Val(2), FVN, FVMA, ndrange=_nh(fnE))
    _kh(UOF.olt_fct_in_out!)(wk, fi, fo, x, h, hpi, lo, hi, tmn, tmx, FC.nEdgesOnCell,
                                 FC.edgesOnCell, FC.edgeSignOnCell, FC.areaCell, DTH, fa.minLEB,
                                 fa.maxLET, fa.minLC, fa.maxLC, Val(2), FVN, FVME, fd, ndrange=_nh(fnC))
    if fix !== nothing
        fi .= fix[1]; fo .= fix[2]
    end
    keep === nothing || append!(keep, (copy(tmn), copy(tmx), copy(fi), copy(fo), copy(wk)))
    _kh(UOF.olt_fct_rescale!)(hi, fi, fo, FE.cellsOnEdge, fa.minLEB, fa.maxLET, Val(2), FVN,
                                  lo, fd, ndrange=_nh(fnE))
    _kh(UOF.olt_fct_accumulate!)(out, wk, hi, FC.nEdgesOnCell, FC.edgesOnCell,
                                     FC.edgeSignOnCell, FC.areaCell, fa.minLEB, fa.maxLET, fa.minLC,
                                     fa.maxLC, Val(2), FVN, FVME, ndrange=_nh(fnC))
    keep === nothing || append!(keep, (copy(hi), copy(out)))
    return fwsum(wt, out)
end

# multilayer vertical FCT (olv_vert_flux! + olv_vert_fct_tend!)
function lv(x, w, h, wt, fd; keep=nothing)
    fl = zeros(2, FN + 1, fnC); lo = zeros(2, FN + 1, fnC); out = zeros(2, FN, fnC)
    fi = zeros(2, FN, fnC); fo = zeros(2, FN, fnC); wk = zeros(2, FN, fnC)
    _kv(UOF.olv_vert_flux!)(fl, lo, x, h, w, [0.25], fa.minLC, fa.maxLC, Val(2), FVN, Val(3),
                            Val(true), ndrange=_nv(fnC))
    UOF.olv_vert_fct_tend!(fbe, 64)(out, fi, fo, wk, x, h, w, fl, lo, DTV, fa.minLC, fa.maxLC,
                                    Val(2), FVN, fd, ndrange=fnC)
    keep === nothing || append!(keep, (copy(fi), copy(fo), copy(wk), copy(out)))
    return fwsum(wt, out)
end

# multilayer vertical FCT, 2-D split kernels of the GPU path (olv_vert_flux! +
# olv_vert_fct_bounds! + olv_vert_fct_apply!; adperf). Present in the twin tree only.
const SPLIT = isdefined(UOF, :olv_vert_fct_bounds!)
function lvs(x, w, h, wt, fd; keep=nothing)
    fl = zeros(2, FN + 1, fnC); lo = zeros(2, FN + 1, fnC); out = zeros(2, FN, fnC)
    fi = zeros(2, FN, fnC); fo = zeros(2, FN, fnC); wk = zeros(2, FN, fnC)
    _kv(UOF.olv_vert_flux!)(fl, lo, x, h, w, [0.25], fa.minLC, fa.maxLC, Val(2), FVN, Val(3),
                            Val(true), ndrange=_nv(fnC))
    UOF.olv_vert_fct_bounds!(fbe, UOF.column_wg(FN))(fi, fo, wk, x, h, w, fl, lo, DTV, fa.minLC,
                                                     fa.maxLC, Val(2), FVN, fd, ndrange=(FN, fnC))
    lox = fd isa Val{nothing} ? () : (lo,)   # as layered_tracer_tendency!
    UOF.olv_vert_fct_apply!(fbe, UOF.column_wg(FN))(out, fi, fo, wk, fl, fa.minLC, fa.maxLC,
                                                    Val(2), FVN, fd, lox...; ndrange=(FN, fnC))
    keep === nothing || append!(keep, (copy(fi), copy(fo), copy(wk), copy(out)))
    return fwsum(wt, out)
end

# Milestone 2 horizontal FCT (TracerTendency, full-depth columns) on the same mesh
function mh(x, F, h, wt, fd; fix=nothing, keep=nothing)
    hp = zeros(FN, fnC); hpi = zeros(FN, fnC); tmn = zeros(2, FN, fnC); tmx = zeros(2, FN, fnC)
    hi = zeros(2, FN, fnE); lo = zeros(2, FN, fnE); wk = zeros(2, FN, fnC)
    fi = zeros(2, FN, fnC); fo = zeros(2, FN, fnC); out = zeros(2, FN, fnC)
    FTT.tracer_hprov!(fbe, 64)(hp, hpi, h, F, FC.nEdgesOnCell, FC.edgesOnCell, FC.edgeSignOnCell,
                               FE.dvEdge, FC.areaCell, DTH, FVN, FVME, ndrange=(fnC, FN))
    FTT.fct_minmax!(fbe, 64)(tmn, tmx, x, FC.nEdgesOnCell, FC.cellsOnCell, Val(2), FVME, fd,
                             ndrange=(fnC, FN))
    FTT.fct_edge_flux!(fbe, 64)(hi, lo, x, F, FE.cellsOnEdge, FE.boundaryEdge, FE.dvEdge,
                                FTV.nAdvCellsForEdge, FTV.advCellsForEdge, FTV.advCoefs,
                                FTV.advCoefs3rd, FTV.advMaskHighOrder, FTV.coef3rd, Val(2), FVMA,
                                ndrange=(fnE, FN))
    FTT.fct_flux_in_out!(fbe, 64)(wk, fi, fo, x, h, hpi, lo, hi, tmn, tmx, FC.nEdgesOnCell,
                                  FC.edgesOnCell, FC.edgeSignOnCell, FC.areaCell, FE.boundaryEdge,
                                  DTH, Val(2), FVME, fd, ndrange=(fnC, FN))
    if fix !== nothing
        fi .= fix[1]; fo .= fix[2]
    end
    keep === nothing || append!(keep, (copy(tmn), copy(tmx), copy(fi), copy(fo), copy(wk)))
    FTT.fct_rescale!(fbe, 64)(hi, fi, fo, FE.cellsOnEdge, FE.boundaryEdge, Val(2), FVN, lo, fd,
                              ndrange=(fnE, FN))
    FTT.fct_accumulate!(fbe, 64)(out, wk, hi, FC.nEdgesOnCell, FC.edgesOnCell, FC.edgeSignOnCell,
                                 FC.areaCell, FE.boundaryEdge, Val(2), FVME, ndrange=(fnC, FN))
    keep === nothing || append!(keep, (copy(hi), copy(out)))
    return fwsum(wt, out)
end

# Milestone 2 vertical FCT (vert_flux! + vert_fct_tend!)
function mv(x, w, h, wt, fd; keep=nothing)
    fl = zeros(2, FN + 1, fnC); lo = zeros(2, FN + 1, fnC); out = zeros(2, FN, fnC)
    fi = zeros(2, FN, fnC); fo = zeros(2, FN, fnC); wk = zeros(2, FN, fnC)
    FTT.vert_flux!(fbe, 64)(fl, lo, x, h, w, [0.25], Val(2), FVN, Val(3), Val(true),
                            ndrange=(fnC, FN + 1))
    FTT.vert_fct_tend!(fbe, 64)(out, fi, fo, wk, x, h, w, fl, lo, DTV, Val(2), FVN, fd, ndrange=fnC)
    keep === nothing || append!(keep, (copy(fi), copy(fo), copy(wk), copy(out)))
    return fwsum(wt, out)
end

function fgrad(f, x)
    dx = zero(x)
    autodiff(Reverse, Const(f), Active, Duplicated(x, dx))
    return dx
end
"central FD of `f` at `x` along the `n` largest entries of |g|; worst relative error"
function ffd(f, x, g; n=4, rel=1e-7)
    worst = 0.0
    for i in partialsortperm(vec(abs.(g)), 1:n; rev=true)
        ε = rel * max(abs(x[i]), 1e-3)
        xp = copy(x); xp[i] += ε; xm = copy(x); xm[i] -= ε
        gfd = (f(xp) - f(xm)) / (2ε)
        worst = max(worst, abs(g[i] - gfd) / max(abs(gfd), 1e-300))
    end
    return worst
end
maxrel(a, b) = maximum(abs.(a .- b)) / max(maximum(abs.(a)), 1e-300)
bitwise(a, b) = all(x -> x[1] === x[2], zip(a, b))
outputs(f, args...) = (k = Any[]; v = f(args...; keep=k); (v, k))

# ---------------------------------------------------------------- states
rng = MersenneTwister(2026)
const hL = fmask_cell(30.0 .+ 5.0 .* rand(rng, FN, fnC))    # multilayer (masked)
const hM = 30.0 .+ 5.0 .* rand(rng, FN, fnC)                # M2 (full depth)
const wtr = randn(rng, 2, FN, fnC)
# generic: random tracers and transport
const trGu = cat(10 .+ rand(rng, 1, FN, fnC), 35 .+ 0.1 .* rand(rng, 1, FN, fnC); dims=1)
const trG = fmask_tr(trGu)
const FG = fmask_edge(3.0 .* randn(rng, FN, fnE))
const wG = 1e-5 .* randn(rng, FN + 1, fnC)
# kinked: tracer = 10 + phi and transport down the gradient of phi (F ~ phi(c1) - phi(c2), w
# likewise), so every local maximum of the tracer has pure outflow and tUp = tmax up to
# round-off (the limiter factor Q / D at Q ~ 0); plus a block of cells with uniform tracers
const phi = rand(rng, FN, fnC)
const trKu = let t = zeros(2, FN, fnC)
    for c in 1:fnC, k in 1:FN
        t[1, k, c] = 10 + phi[k, c]; t[2, k, c] = 35 + 0.1 * phi[k, c]
    end
    for c in 1:8, k in 1:FN    # uniform block
        t[1, k, c] = 12.0; t[2, k, c] = 35.0
    end
    t
end
const trK = fmask_tr(trKu)
const trK0u = let t = zeros(2, FN, fnC)
    for c in 1:fnC, k in 1:FN
        t[1, k, c] = 10 + phi[k, c]; t[2, k, c] = 35 + 0.1 * phi[k, c]
    end
    t
end
const trK0 = fmask_tr(trK0u)
const FK = fmask_edge([begin
        c1 = FE.cellsOnEdge[1, e]; c2 = FE.cellsOnEdge[2, e]
        (c1 == 0 || c2 == 0) ? 0.0 : 30.0 * (phi[k, c1] - phi[k, c2])
    end for k in 1:FN, e in 1:fnE])
const wK = [k == 1 || k == FN + 1 ? 0.0 : 1e-3 * (phi[k - 1, c] - phi[min(k, FN), c]) for k in 1:FN+1, c in 1:fnC]

DTH[1] = 0.2 * minimum(FE.dcEdge) / (maximum(abs, vcat(vec(FG), vec(FK))) / 25.0)
DTV[1] = 0.2 * 25.0 / maximum(abs, vcat(vec(wG), vec(wK)))
@info "test time steps (CFL ~ 0.2)" DTH[1] DTV[1] FDT[1]
const CHAINS = (("multilayer horizontal", (x, fd; kw...) -> lh(x, FG, hL, wtr, fd; kw...),
                 (x, fd; kw...) -> lh(x, FK, hL, wtr, fd; kw...), trG, trK, trK0),
                ("multilayer vertical", (x, fd; kw...) -> lv(x, wG, hL, wtr, fd; kw...),
                 (x, fd; kw...) -> lv(x, wK, hL, wtr, fd; kw...), trG, trK, trK0),
                ("M2 horizontal", (x, fd; kw...) -> mh(x, FG, hM, wtr, fd; kw...),
                 (x, fd; kw...) -> mh(x, FK, hM, wtr, fd; kw...), trGu, trKu, trK0u),
                ("M2 vertical", (x, fd; kw...) -> mv(x, wG, hM, wtr, fd; kw...),
                 (x, fd; kw...) -> mv(x, wK, hM, wtr, fd; kw...), trGu, trKu, trK0u),
                (SPLIT ? (("multilayer vertical 2-D split",
                           (x, fd; kw...) -> lvs(x, wG, hL, wtr, fd; kw...),
                           (x, fd; kw...) -> lvs(x, wK, hL, wtr, fd; kw...), trG, trK, trK0),) :
                 ())...)

@testset "FCT derivative option (Advection.FCTDerivative)" begin
    @testset "yaml parsing" begin
        @test FTT.fct_deriv_option(Dict{Any, Any}()) === nothing
        @test FTT.fct_deriv_option(Dict{Any, Any}("FCTDerivative" => "Stock")) === nothing
        @test FTT.fct_deriv_option(Dict{Any, Any}("FCTDerivative" => "Band")) === (:band, 1.0e-9)
        @test FTT.fct_deriv_option(Dict{Any, Any}("FCTDerivative" => "frozen",
                                                  "FCTDerivativeTol" => 1.0e-8)) === (:frozen, 1.0e-8)
        @test_throws ErrorException FTT.fct_deriv_option(Dict{Any, Any}("FCTDerivative" => "Smooth"))
        @test_throws ErrorException FTT.fct_deriv_option(Dict{Any, Any}("FCTDerivative" => "Band",
                                                                         "FCTDerivativeTol" => 0.0))
        @test !haskey(UOF.layered_options(FL), :fctDeriv)
        _, Lb, _ = fsetup(edit=s -> replace(s, "  Advection:\n" =>
                                               "  Advection:\n    FCTDerivative: Band\n    FCTDerivativeTol: 1.0e-8\n"))
        @test UOF.layered_options(Lb).fctDeriv === (:band, 1.0e-8)
    end
    @testset "values bitwise: $name" for (name, fG, fK, xG, xK, xK0) in CHAINS
        for (st, f, x) in (("generic", fG, xG), ("kinked", fK, xK))
            v0, k0 = outputs(f, x, STOCK)
            for fd in (BAND, FROZEN)
                v, k = outputs(f, x, fd)
                @test v === v0
                @test all(bitwise.(k, k0))
            end
        end
    end
    @testset "AD vs FD at a generic state (Band = exact derivative): $name" for (name, fG, fK, xG, xK, xK0) in CHAINS
        gS = fgrad(x -> fG(x, STOCK), xG)
        gB = fgrad(x -> fG(x, BAND), xG)
        err = ffd(x -> fG(x, STOCK), xG, gB)
        @info "Band AD vs FD, $name" err maxrel(gS, gB)
        @test maximum(abs, gB) > 0
        @test err < 1e-5
        @test maxrel(gS, gB) < 1e-10
    end
    @testset "Frozen: AD vs FD of the frozen-limiter map: $name" for (name, fG, fK, xG, xK, xK0) in CHAINS[[1, 3]]
        for (st, f, x) in (("generic", fG, xG), ("kinked", fK, xK0))
            k = Any[]; f(x, STOCK; keep=k)
            fix = (k[3], k[4])
            gF = fgrad(y -> f(y, FROZEN), x)
            err = ffd(y -> f(y, STOCK; fix=fix), x, gF)
            @info "Frozen AD vs FD (factors fixed), $name, $st" err
            @test maximum(abs, gF) > 0
            @test err < 1e-5
        end
    end
    if SPLIT
        @testset "2-D split vertical kernels vs olv_vert_fct_tend!" begin
            # same operations, but the split bounds pass writes explicit fma (GPU contraction),
            # so on the CPU the two agree to round-off, not bitwise
            for fd in (STOCK, BAND, FROZEN)
                v1 = lv(trG, wG, hL, wtr, fd); v2 = lvs(trG, wG, hL, wtr, fd)
                @test abs(v1 - v2) <= 1e-12 * abs(v1)
                g1 = fgrad(x -> lv(x, wG, hL, wtr, fd), trG)
                g2 = fgrad(x -> lvs(x, wG, hL, wtr, fd), trG)
                @info "split vs column vertical FCT gradient" fd maxrel(g1, g2)
                @test maxrel(g1, g2) < 1e-8
            end
        end
    end
    @testset "round-off robustness at the kinked state: $name" for (name, fG, fK, xG, xK, xK0) in CHAINS
        # a perturbation of the size of the CPU-GPU trajectory differences
        δ = 1e-13 .* randn(MersenneTwister(5), size(xK)...)
        xK === trK && (δ = fmask_tr(δ))
        res = Dict()
        for (tag, fd) in (("stock", STOCK), ("band", BAND), ("frozen", FROZEN))
            res[tag] = maxrel(fgrad(y -> fK(y, fd), xK), fgrad(y -> fK(y, fd), xK .+ δ))
        end
        @info "gradient change under a 1e-13 perturbation, $name" res["stock"] res["band"] res["frozen"]
        # residual: in quiescent cells the forward value of a factor is itself a round-off ratio
        # (s = round-off / FCT_EPS <= ~1e-4), and it multiplies the antidiffusive flux's derivative
        @test res["band"] < 1e-5
        @test res["frozen"] < 1e-5
    end
end
