# Reverse-mode AD vs. central finite differences for the Milestone 4 column
# physics (src/ocn/OmegaSfcForcing.jl, src/ocn/OmegaKPP.jl and the hooks in
# src/forward/omega_layered_column.jl), on the Polaris ocean/column inputs in
# test/ocn/omega_layered:
#
# 1. Every new kernel on its own: L = sum(w .* output) w.r.t. one input array
#    (surface thickness and tracer forcing, penetrating shortwave, KPP non-local
#    tendency, the KPP merge into the vertical-mixing coefficients).
# 2. KPP (kpp_update!) as a whole on the kpp_combined column: diffusivity,
#    viscosity, non-local flux and OSBL depth w.r.t. temperature, velocity and
#    the surface fluxes. KPP is differentiated piecewise (see OmegaKPP); the
#    perturbations keep the crossing layer and the OSBL index fixed.
# 3. Whole steps (layered_init! + layered_step!) of the kpp_combined
#    (SimpleShapes, MatchBoth) and shortwave columns: L = sum(wU .* (u - u0))
#    + sum(wT .* (T - T0)) w.r.t. the surface fluxes, the surface stress, the
#    background diffusivities, the KPP parameters, the shortwave extinction
#    coefficients and band parameters.
#
#   julia --project=<repo>/examples <repo>/test/enzyme/test_Enzyme_omega_column.jl
using Test
using Random
using Dates
using Enzyme
using UnstructuredOceans
import KernelAbstractions as KA

const UOL = UnstructuredOceans
const OSF = UOL.OmegaSfcForcing
const KPP = UOL.OmegaKPP
const SM = UOL.OmegaSubmeso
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

"AD directional derivative of `f` at `x` along `d` vs central FD."
function adfd_dir(name, f, x, d; ε=1e-6, tol=1e-6)
    dx = zero(x)
    autodiff(Reverse, Const(f), Active, Duplicated(x, dx))
    gad = sum(dx .* d)
    gfd = (f(x .+ ε .* d) - f(x .- ε .* d)) / (2ε)
    rel = abs(gad - gfd) / max(abs(gfd), 1e-300)
    @info "AD vs FD: $name" g_ad = gad g_fd = gfd rel
    @test abs(gfd) > 0
    @test rel < tol
    return rel
end

rng = MersenneTwister(11)

mesh0, Prog0, Diag0, Tend0, L0, integ0, dt0 = setup_case("inertial")
const HM = mesh0.HorzMesh
const E = HM.Edges
const C = HM.PrimaryCells
const N = mesh0.VertMesh.nVertLevels
const nE = E.nEdges
const nC = C.nCells
const a0 = L0.a
const VN = Val(N)
const be = KA.CPU()

@testset "Enzyme reverse vs FD: Omega column forcing kernels" begin
    # fluxes of the thermo/kpp tasks' magnitudes (W m-2 and kg m-2 s-1)
    F = zeros(OSF.NSFLUX, nC)
    F[1:6, :] .= 1e-5 .* (1 .+ rand(rng, 6, nC))
    F[3, :] .*= -1                                       # evaporation
    F[7:12, :] .= 100 .* (rand(rng, 6, nC) .- 0.5)
    F[12, :] .= 200 .+ rand(rng, nC)                     # shortwave
    F[13, :] .= 1e-7 .* (1 .+ rand(rng, nC))
    tr = zeros(2, N, nC); tr[1, :, :] .= 10 .+ rand(rng, N, nC); tr[2, :, :] .= 35 .+ rand(rng, N, nC)
    @testset "surface thickness forcing" begin
        w = randn(rng, N, nC)
        adfd("sfc_thickness_forcing! wrt fluxes", x -> begin
            out = zeros(N, nC)
            OSF.sfc_thickness_forcing!(out, x, a0.minLC, a0.maxLC)
            wsum(w, out)
        end, F; rel=1e-2)
    end
    @testset "surface tracer forcing" begin
        w = randn(rng, 2, N, nC); wf = randn(rng, 2, nC)
        for (teos, sw) in ((true, true), (false, false))
            f(x, t) = begin
                out = zeros(2, N, nC); sf = zeros(2, nC)
                OSF.sfc_tracer_forcing!(out, sf, t, x, a0.minLC, a0.maxLC; iTemp=1, iSalt=2,
                                        teos10=teos, include_shortwave=sw)
                wsum(w, out) + wsum(wf, sf)
            end
            # FD step: default (1e-6 * max(|x|, 1e-3)), was rel=1e-2. Since Omega develop
            # (PR #704, merge c649143021; guard PR #773) SurfaceTracerFlux holds the
            # sea-ice meltwater enthalpy at the freezing CT of SeaIceSalt/SeaIceFreshWater,
            # which is nonlinear in the ~1e-7 sea-ice salt flux; a 1e-5 step (100x the
            # flux) gave max_rel_err 3.1e-2 there, the default step 1e-8 (AD unchanged).
            adfd("sfc_tracer_forcing! (teos=$teos, sw=$sw) wrt fluxes", x -> f(x, tr), F)
            adfd("sfc_tracer_forcing! (teos=$teos, sw=$sw) wrt tracers", x -> f(F, x), tr)
        end
    end
    @testset "penetrating shortwave" begin
        zI = zeros(N + 1, nC)
        for c in 1:nC, k in 1:N+1
            zI[k, c] = 0.5 - (k - 1) * 2.0 + 1e-3 * rand(rng)   # surface at SSH ~ 0.5 m
        end
        kr = 0.3 .+ 0.1 .* rand(rng, nC); kb = 0.03 .+ 0.01 .* rand(rng, nC)
        P = [0.58, 2.86, 0.21, 0.21]
        w = randn(rng, 2, N, nC)
        f(z, x, r, p) = begin
            out = zeros(2, N, nC)
            OSF.penetrating_shortwave!(out, z, x, r, kb, p, a0.minLC, a0.maxLC; iTemp=1)
            wsum(w, out)
        end
        adfd("penetrating_shortwave! wrt interface heights", z -> f(z, F, kr, P), zI)
        adfd("penetrating_shortwave! wrt fluxes", x -> f(zI, x, kr, P), F; rel=1e-2)
        adfd("penetrating_shortwave! wrt red extinction", r -> f(zI, F, r, P), kr)
        adfd("penetrating_shortwave! wrt band parameters", p -> f(zI, F, kr, p), P)
    end
    @testset "KPP non-local tendency" begin
        sf = 1e-5 .* randn(rng, 2, nC); nl = zeros(N + 1, nC)
        nl[2:20, :] .= rand(rng, 19, nC)
        w = randn(rng, 2, N, nC)
        f(x, g) = begin
            out = zeros(2, N, nC)
            KPP.kpp_nonlocal_tendency!(out, x, g, a0.minLC, a0.maxLC)
            wsum(w, out)
        end
        adfd("kpp_nonlocal_tendency! wrt surface tracer flux", x -> f(x, nl), sf; rel=1e-2)
        adfd("kpp_nonlocal_tendency! wrt non-local profile", g -> f(sf, g), nl; rel=1e-2)
    end
    @testset "vertical-mixing coefficients with KPP" begin
        U = 0.3 .* randn(rng, N, nE); Vt = 0.1 .* randn(rng, N, nE)
        zM = [-(k - 0.5) * 4.0 for k in 1:N, c in 1:nC]
        bvf = 1e-4 .* (1 .+ rand(rng, N + 1, nC))
        bvf[40:45, :] .= -1e-6                               # convective below the OSBL
        kd = zeros(N + 1, nC); kv = zeros(N + 1, nC)
        kd[2:15, :] .= 1e-2 .* rand(rng, 14, nC); kv[2:15, :] .= 1e-2 .* rand(rng, 14, nC)
        idx = Int32.(fill(10, nC))
        vp = UOL.OmegaVertMix.default_vmix_params(; RiCrit=50.0)  # smooth shear branch
        fwork() = UOL.OmegaVertMix.VertMixWorkspace(be, N, nC, nE)
        zc() = zeros(N + 1, nC)
        w = randn(rng, N + 1, nC)
        mesh = (C.nEdgesOnCell, C.edgesOnCell, C.cellsOnCell, E.dcEdge, E.dvEdge)
        for match in (false, true)
            function Lc(vd, vv, ri, rs, id, iv, work, u, d)
                KPP.compute_vert_mix_kpp!(vd, vv, ri, rs, work, u, Vt, bvf, zM, mesh, a0.minLC,
                                          a0.maxLC, a0.maxLET, vp, d, kv, idx, id, iv;
                                          match_both=match)
                return wsum(w, vd) + wsum(w, vv) + wsum(w, id)
            end
            dU = zeros(N, nE); dkd = zeros(N + 1, nC)
            autodiff(Reverse, Const(Lc), Active, Duplicated(zc(), zc()), Duplicated(zc(), zc()),
                     Duplicated(zc(), zc()), Duplicated(zc(), zc()), Duplicated(zc(), zc()),
                     Duplicated(zc(), zc()), Duplicated(fwork(), fwork()), Duplicated(U, dU),
                     Duplicated(kd, dkd))
            fd_check("compute_vert_mix_kpp! (MatchBoth=$match) wrt KPP diffusivity",
                     x -> Lc(zc(), zc(), zc(), zc(), zc(), zc(), fwork(), U, x), kd, dkd; rel=1e-2)
            fd_check("compute_vert_mix_kpp! (MatchBoth=$match) wrt velocity",
                     x -> Lc(zc(), zc(), zc(), zc(), zc(), zc(), fwork(), x, kd), U, dU)
        end
    end
end

@testset "Enzyme reverse vs FD: submesoscale eddy kernels" begin
    # a stratified column under a 30 m mixed layer, with a lateral density front
    zI = [0.2 - (k - 1) * 4.0 for k in 1:N+1, c in 1:nC]
    zM = [0.5 * (zI[k, c] + zI[k+1, c]) for k in 1:N, c in 1:nC]
    sv = [1 / (1020.0 + (zM[k, c] < -30 ? 0.02 * (-30 - zM[k, c]) : 0.0) +
               0.05 * sin(2pi * c / nC)) for k in 1:N, c in 1:nC]
    bvf = 1e-5 .* (1 .+ rand(rng, N + 1, nC)); bvf[1:8, :] .= 1e-7
    mH = 4.0 .+ 0.01 .* rand(rng, N, nE)
    mlIdx = Int32.(fill(9, nC)); mlD = 30.0 .+ rand(rng, nC)
    ts = SM.submeso_time_scale(E.fᵉ, 172800.0)
    P = [0.08, 1000.0, 100.0e3]
    @testset "mixed-layer depth" begin
        w = randn(rng, nC)
        f(x) = begin
            idx = zeros(Int32, nC); d = zeros(nC)
            SM.mixed_layer_depth!(idx, d, x, zI, zM, a0.minLC, a0.maxLC)
            wsum(w, d)
        end
        adfd("mixed_layer_depth! wrt displaced specific volume", f, sv; rel=1e-9, tol=1e-5)
    end
    @testset "buoyancy gradient and eddy velocity" begin
        wg = randn(rng, N + 1, nE)
        g(x) = begin
            out = zeros(N + 1, nE)
            SM.submeso_buoyancy_gradient!(out, x, mH, zM, bvf, E.cellsOnEdge, E.dcEdge, a0.minLEB,
                                          a0.maxLET)
            wsum(wg, out)
        end
        adfd("submeso_buoyancy_gradient! wrt specific volume", g, sv; rel=1e-6)
        gb = zeros(N + 1, nE)
        SM.submeso_buoyancy_gradient!(gb, sv, mH, zM, bvf, E.cellsOnEdge, E.dcEdge, a0.minLEB,
                                      a0.maxLET)
        we = randn(rng, N, nE)
        h(x, d) = begin
            out = zeros(N, nE)
            SM.submeso_eddy_velocity!(out, d, mlIdx, bvf, mH, x, ts, zI, E.cellsOnEdge, E.dcEdge,
                                      a0.minLC, a0.minLEB, a0.maxLET, P)
            wsum(we, out)
        end
        adfd("submeso_eddy_velocity! wrt buoyancy gradient", x -> h(x, mlD), gb; rel=1e-4)
        adfd("submeso_eddy_velocity! wrt mixed-layer depth", d -> h(gb, d), mlD)
    end
end

# ---------------------------------------------------------------------------
# KPP as a whole, on a developed boundary layer (kpp_combined after 6 steps)
# ---------------------------------------------------------------------------
statek = setup_case("kpp_combined")
let (mesh, Prog, Diag, Tend, L, integ, dt) = deepcopy(statek)
    UOL.layered_init!(L, Prog, mesh, dt)
    for _ in 1:6
        UOL.layered_step!(L, dt, Prog, Diag, Tend, mesh, integ; simTime=zeros(1))
    end
    a = L.a; K0 = a.kpp
    Ck = mesh.HorzMesh.PrimaryCells; Ek = mesh.HorzMesh.Edges
    Nk = mesh.VertMesh.nVertLevels; nCk = Ck.nCells
    kmesh = (Ck.nEdgesOnCell, Ck.edgesOnCell, Ck.cellsOnCell, Ck.areaCell, Ek.dcEdge, Ek.dvEdge)
    Ct0 = copy(Prog.tracers[end][1, :, :]); Sa0 = copy(Prog.tracers[end][2, :, :])
    u0 = copy(Prog.normalVelocity[end]); vt0 = copy(K0.vt); F0 = copy(a.sflux)
    st0 = copy(K0.stressZ)
    wd = randn(rng, Nk + 1, nCk); wv = randn(rng, Nk + 1, nCk); wn = randn(rng, Nk + 1, nCk)
    wo = randn(rng, nCk)
    @info "KPP test state" osbl = Array(K0.osbl)[1] idx = Array(K0.osblIdx)[1] b0 = Array(K0.b0)[1]
    for match in (false, true)
        function Lk(K, Ct, u, F, sz)
            KPP.kpp_update!(K, L.eos, Ct, Sa0, u, vt0, F, sz, K0.stressM, a.pMid, a.sfcP, a.sv,
                            a.bvf, a.zInt, a.zMid, a.sshCell, kmesh, a.minLC, a.maxLC, a.minLEB,
                            a.maxLET, K0.P, K0.intDiff .+ 1e-4, K0.intVisc .+ 1e-3;
                            use_tracer_forcing=true, langmuir=false, smoothing=true,
                            enhanced=true, match_both=match)
            return wsum(wd, K.diff) + wsum(wv, K.visc) + wsum(wn, K.nonLocal) + wsum(wo, K.osbl)
        end
        Kf() = deepcopy(K0)
        dCt = zeros(size(Ct0)); du = zeros(size(u0)); dF = zeros(size(F0)); dst = zeros(size(st0))
        autodiff(Reverse, Const(Lk), Active, Duplicated(Kf(), Enzyme.make_zero(K0)),
                 Duplicated(Ct0, dCt), Duplicated(u0, du), Duplicated(F0, dF), Duplicated(st0, dst))
        fd_check("kpp_update! (MatchBoth=$match) wrt temperature", x -> Lk(Kf(), x, u0, F0, st0), Ct0, dCt;
                 tol=1e-5)
        fd_check("kpp_update! (MatchBoth=$match) wrt velocity", x -> Lk(Kf(), Ct0, x, F0, st0), u0, du;
                 tol=1e-5)
        fd_check("kpp_update! (MatchBoth=$match) wrt surface fluxes", x -> Lk(Kf(), Ct0, u0, x, st0), F0,
                 dF; tol=1e-5)
        fd_check("kpp_update! (MatchBoth=$match) wrt surface stress", x -> Lk(Kf(), Ct0, u0, F0, x), st0,
                 dst; tol=1e-5)
    end
end

# KPP's per-edge surface-layer average past a shallower neighbour's floor: the
# neighbours of cell 1 are cut to 3 layers, so for the deep layers of cell 1
# SurfaceLayerExtent * depth lies below their floor, where the neighbour's
# GeomZInterface holds Omega's fill value 9.97e36 (kept by compute_geom_z!).
# Omega e17561c read that fill value in the edge average; Omega develop
# (PR #705, merge 2048be860e, commit b1cdb58924: KEdgeMax = min(K, KEMax))
# stops the average at the edge bottom, so it is never read. The forward and the
# reverse pass must stay finite, the result must not depend on what lies below
# the floor (fill value or zeros give the same shear), and AD must match FD
# w.r.t. velocity and temperature.
@testset "Enzyme reverse vs FD: KPP past a shallower neighbour's floor (fill value)" begin
    (mesh, Prog, Diag, Tend, L, integ, dt) = deepcopy(statek)
    UOL.layered_init!(L, Prog, mesh, dt)
    for _ in 1:6
        UOL.layered_step!(L, dt, Prog, Diag, Tend, mesh, integ; simTime=zeros(1))
    end
    a = L.a; K0 = a.kpp
    Ck = mesh.HorzMesh.PrimaryCells; Ek = mesh.HorzMesh.Edges
    Nk = mesh.VertMesh.nVertLevels; nCk = Ck.nCells
    kmesh = (Ck.nEdgesOnCell, Ck.edgesOnCell, Ck.cellsOnCell, Ck.areaCell, Ek.dcEdge, Ek.dvEdge)
    VC = UOL.OmegaVertCoord
    kcut = 3
    nbrs = [j for j in Ck.cellsOnCell[1:Ck.nEdgesOnCell[1], 1] if 1 <= j <= nCk && j != 1]
    mx = copy(a.maxLC); bd = copy(a.botDepth)
    for j in nbrs
        mx[j] = kcut
        bd[j] = -a.zInt[kcut+1, j]      # same z for the kept layers
    end
    h = Prog.layerThickness[end]
    zI = similar(a.zInt); zM = similar(a.zMid); ssh = similar(a.sshCell)
    VC.compute_geom_z!(zI, zM, ssh, h, a.sv, bd, a.minLC, mx)
    @test all(zI[kcut+2:end, nbrs] .== UOL.OmegaConstants.FillValueReal)
    _, minLEB, maxLET, _ = VC.edge_layer_ranges(Ek.cellsOnEdge, a.minLC, mx, Nk)
    Ct0 = copy(Prog.tracers[end][1, :, :]); Sa0 = copy(Prog.tracers[end][2, :, :])
    u0 = copy(Prog.normalVelocity[end]); vt0 = copy(K0.vt); F0 = copy(a.sflux)
    wd = randn(rng, Nk + 1, nCk); wv = randn(rng, Nk + 1, nCk); wr = randn(rng, Nk + 1, nCk)
    wo = randn(rng, nCk)
    function Lf(K, Ct, u, zInt, zMid)
        KPP.kpp_update!(K, L.eos, Ct, Sa0, u, vt0, F0, K0.stressZ, K0.stressM, a.pMid, a.sfcP,
                        a.sv, a.bvf, zInt, zMid, ssh, kmesh, a.minLC, mx, minLEB, maxLET, K0.P,
                        K0.intDiff .+ 1e-4, K0.intVisc .+ 1e-3; use_tracer_forcing=true,
                        langmuir=false, smoothing=true, enhanced=true, match_both=true,
                        full_ri_profile=true)
        return wsum(wd, K.diff) + wsum(wv, K.visc) + wsum(wr, K.riShear) + wsum(wo, K.osbl)
    end
    Kf() = deepcopy(K0)
    # Omega develop (PR #705): nothing below the floor is read, so zeros there give
    # the same resolved shear of cell 1 (at Omega e17561c the fill value was read and
    # this test asserted Kfill.riShear[:, 1] != Kzero.riShear[:, 1])
    Kfill = Kf(); Lf(Kfill, Ct0, u0, zI, zM)
    z0 = copy(zI); z0[z0 .== UOL.OmegaConstants.FillValueReal] .= 0.0
    zm0 = copy(zM); zm0[zm0 .== UOL.OmegaConstants.FillValueReal] .= 0.0
    Kzero = Kf(); Lf(Kzero, Ct0, u0, z0, zm0)
    @test Kfill.riShear == Kzero.riShear
    @test all(isfinite, Kfill.riShear) && all(isfinite, Kfill.diff) && all(isfinite, Kfill.osbl)
    dCt = zeros(size(Ct0)); du = zeros(size(u0)); dz = zeros(size(zI)); dzm = zeros(size(zM))
    autodiff(Reverse, Const(Lf), Active, Duplicated(Kf(), Enzyme.make_zero(K0)),
             Duplicated(Ct0, dCt), Duplicated(u0, du), Duplicated(copy(zI), dz), Duplicated(copy(zM), dzm))
    @test all(isfinite, dCt) && all(isfinite, du) && all(isfinite, dz) && all(isfinite, dzm)
    fd_check("kpp_update! past a shallower floor wrt velocity", x -> Lf(Kf(), Ct0, x, zI, zM), u0, du;
             tol=1e-5)
    fd_check("kpp_update! past a shallower floor wrt temperature", x -> Lf(Kf(), x, u0, zI, zM), Ct0,
             dCt; tol=1e-5)
end

# CLibm.libm_pow (the C library pow, as Kokkos::pow in Omega's CPU build) in the
# shear-mixing coefficient and the KPP powers: its Enzyme rule (UnstructuredOceansEnzymeExt)
# against central FD, reverse and forward mode, w.r.t. both arguments.
@testset "Enzyme vs FD: C library pow (shear mixing, KPP)" begin
    CL = UOL.CLibm
    sc = UOL.OmegaVertMix.shear_coeff
    for (x, y) in ((0.37, 3.0), (2.5, 0.25), (7.0, 1.0 / 3.0), (1e-6, 1.0 / 3.0))
        hx = 1e-6 * x; hy = 1e-6
        ex = (CL.libm_pow(x + hx, y) - CL.libm_pow(x - hx, y)) / (2hx)
        ey = (CL.libm_pow(x, y + hy) - CL.libm_pow(x, y - hy)) / (2hy)
        gx, gy = autodiff(Reverse, CL.libm_pow, Active, Active(x), Active(y))[1]
        fx = autodiff(Forward, CL.libm_pow, Duplicated(x, 1.0), Const(y))[1]
        fy = autodiff(Forward, CL.libm_pow, Const(x), Duplicated(y, 1.0))[1]
        @test gx ≈ ex rtol = 1e-6
        @test fx ≈ ex rtol = 1e-6
        @test gy ≈ ey rtol = 1e-6
        @test fy ≈ ey rtol = 1e-6
    end
    # d/dy at x = 0 (KPP max(0, w^3)^(1/3)) is 0, not 0 * log(0) = NaN
    @test autodiff(Reverse, CL.libm_pow, Active, Const(0.0), Active(1.0 / 3.0))[1][2] == 0.0
    for ri in (0.05, 0.1, 0.2)
        g = autodiff(Reverse, sc, Active, Active(ri), Const(5e-3), Const(0.25), Const(3.0))[1][1]
        e = (sc(ri + 1e-7, 5e-3, 0.25, 3.0) - sc(ri - 1e-7, 5e-3, 0.25, 3.0)) / 2e-7
        @test g ≈ e rtol = 1e-6
    end
end

# ---------------------------------------------------------------------------
# whole steps
# ---------------------------------------------------------------------------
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

_getpath(x, path) = foldl(getfield, path; init=x)

"loss with the array at `path` (field names below `L.a`) replaced by `x`"
function loss_with(state, path, x, nsteps, wU, wT)
    mesh, Prog, Diag, Tend, L, integ, dt = deepcopy(state)
    _getpath(L.a, path) .= x
    u0 = copy(Prog.normalVelocity[end]); T0 = copy(Prog.tracers[end])
    run_loss(L, Prog, Diag, Tend, mesh, dt, zeros(1), integ, nsteps, u0, wU, T0, wT)
end

@testset "Enzyme reverse vs FD: Omega column physics, whole steps" begin
    matchboth = s -> replace(s, "MatchTechnique: SimpleShapes" => "MatchTechnique: MatchBoth")
    for (case, edit, nsteps, paths) in (
            ("kpp_combined", identity, 3, ((:sflux,), (:vmixParams,), (:kpp, :P), (:normalStress,))),
            ("kpp_combined", matchboth, 3, ((:sflux,), (:vmixParams,))),
            ("shortwave_manizza", identity, 3, ((:sflux,), (:kRed,), (:swParams,))))
        lbl = edit === identity ? case : "$case (MatchBoth)"
        state = case == "kpp_combined" && edit === identity ? statek : setup_case(case; edit=edit)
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
        for path in paths
            x0 = copy(_getpath(state[5].a, path))
            g = _getpath(dL.a, path)
            # forcing arrays are perturbed as a whole (x0 -> (1+ε) x0), keeping the
            # column horizontally uniform; parameters one entry at a time
            dirs = path in ((:sflux,), (:normalStress,)) ? [("all", copy(x0))] :
                   path == (:vmixParams,) ? [("[1]", (d = zero(x0); d[1] = x0[1]; d)),
                                             ("[2]", (d = zero(x0); d[2] = x0[2]; d))] :
                   # the band fraction only: through three steps the gradient with
                   # respect to the near-infrared exponent is small enough that its
                   # central differences stall at 1e-5 (round-off of T - T0); the
                   # kernel test above checks the exponents to 4e-8
                   path == (:swParams,) ? [("[1]", (d = zero(x0); d[1] = x0[1]; d))] :
                   [("[1]", (d = zero(x0); d[1] = x0[1]; d)), ("[2]", (d = zero(x0); d[2] = x0[2]; d))]
            for (dl, d) in dirs
                gad = sum(g .* d)
                # central differences at several relative steps, keeping the best:
                # some directions are linear (shortwave band fractions, fluxes) and
                # want a large step to stay above round-off, others (KPP, the
                # extinction exponents) a small one to keep truncation down
                # (with Richardson extrapolation of each pair of steps, for the
                # exponential depth dependence of the shortwave absorption)
                cdiff(ε) = (loss_with(state, path, x0 .+ ε .* d, nsteps, wU, wT) -
                         loss_with(state, path, x0 .- ε .* d, nsteps, wU, wT)) / (2ε)
                gfd = NaN; best = Inf
                for ε in (1e-2, 1e-3, 1e-4, 1e-5)
                    f1 = cdiff(ε); f2 = cdiff(ε / 2)
                    for f in (f1, f2, (4 * f2 - f1) / 3)
                        r = abs(gad - f) / max(abs(f), 1e-300)
                        r < best && (best = r; gfd = f)
                    end
                end
                rel = abs(gad - gfd) / max(abs(gfd), 1e-300)
                @info "AD vs FD: $lbl $nsteps steps, d/d $(join(path, "."))$dl (relative)" g_ad = gad g_fd = gfd rel
                @test abs(gfd) > 0
                @test rel < 1e-5
            end
        end
    end
end
