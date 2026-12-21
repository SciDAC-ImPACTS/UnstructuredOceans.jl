# Omega develop (0e560b5d30) re-sync: forward checks and reverse-mode AD vs
# central FD for the code paths that the sync added:
#
# - PR #747: penetrating shortwave adds the shortwave absorbed above
#   SurfaceBuoyancyDepth to SurfaceTracerFlux (penetrating_shortwave! with
#   sfcTrFlux), and KPP's B0 counts only that part (kpp_update! with pen_sw);
# - PR #704 / #773: SurfaceTracerFlux from the surface tracer forcing (heat flux
#   without the mass-flux enthalpy and the sea-ice meltwater enthalpy, with the
#   sea-ice salinity guard), which needs the top-layer pressure;
# - PR #598: Math::pow<2> grouping in the matched KPP shape and the submesoscale
#   shape function;
# - PR #714: the Coriolis parameter on the sphere, 2 Omega sin(lat).
#
#   julia --project=<repo>/examples <repo>/test/enzyme/test_Enzyme_omega_develop.jl
using Test
using Random
using Dates
using Enzyme
using UnstructuredOceans
import KernelAbstractions as KA

const UOL = UnstructuredOceans
const OSF = UOL.OmegaSfcForcing
const KPP = UOL.OmegaKPP
const DATA = joinpath(@__DIR__, "..", "ocn", "omega_layered")

function setup_case(case)
    tmp = mktempdir()
    for f in readdir(joinpath(DATA, case))
        cp(joinpath(DATA, case, f), joinpath(tmp, f))
    end
    cd(tmp) do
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
function fd_check(name, f, x, g; nidx=3, rel=1e-6, tol=1e-6, floor=1e-3)
    idx = partialsortperm(vec(abs.(g)), 1:min(nidx, length(g)); rev=true)
    worst = 0.0
    for i in idx
        ε = rel * max(abs(x[i]), floor)
        xp = copy(x); xp[i] += ε
        xm = copy(x); xm[i] -= ε
        gfd = (f(xp) - f(xm)) / (2ε)
        worst = max(worst, abs(g[i] - gfd) / max(abs(gfd), 1e-300))
    end
    @info "AD vs FD: $name" max_rel_err = worst
    @test maximum(abs, g) > 0
    @test all(isfinite, g)
    @test worst < tol
    return worst
end

"AD of `f(args...)` with every argument Duplicated; FD check w.r.t. argument `i`."
function adfd_all(name, f, args, i; kw...)
    shadows = map(zero, args)
    autodiff(Reverse, Const(f), Active, map(Duplicated, args, shadows)...)
    fx = x -> f(ntuple(j -> j == i ? x : args[j], length(args))...)
    fd_check(name, fx, args[i], shadows[i]; kw...)
end

function adfd(name, L, x; kw...)
    dx = zero(x)
    autodiff(Reverse, Const(L), Active, Duplicated(x, dx))
    fd_check(name, L, x, dx; kw...)
end

rng = MersenneTwister(23)

mesh0, Prog0, Diag0, Tend0, L0, integ0, dt0 = setup_case("inertial")
const C = mesh0.HorzMesh.PrimaryCells
const N = mesh0.VertMesh.nVertLevels
const nC = C.nCells
const a0 = L0.a

# fluxes of the thermo/kpp tasks' magnitudes (W m-2 and kg m-2 s-1)
function fluxes()
    F = zeros(OSF.NSFLUX, nC)
    F[1:6, :] .= 1e-5 .* (1 .+ rand(rng, 6, nC))
    F[3, :] .*= -1                                       # evaporation
    F[7:12, :] .= 100 .* (rand(rng, 6, nC) .- 0.5)
    F[12, :] .= 200 .+ rand(rng, nC)                     # shortwave
    F[13, :] .= 1e-7 .* (1 .+ rand(rng, nC))
    return F
end

@testset "Omega develop: shortwave transmission and KPP shapes (forward)" begin
    P = (0.58, 2.86, 0.21, 0.21)
    kr, kb = 0.3, 0.03
    # all of the shortwave is absorbed in a column not deeper than SurfaceBuoyancyDepth
    @test OSF.sfc_shortwave_transmission_below_depth(1.0, 1.0, P[1], P[2], P[3], kr, P[4], kb) == 0.0
    @test OSF.sfc_shortwave_transmission_below_depth(1.0, 0.5, P[1], P[2], P[3], kr, P[4], kb) == 0.0
    T1 = OSF.sfc_shortwave_transmission_below_depth(1.0, 50.0, P[1], P[2], P[3], kr, P[4], kb)
    @test T1 == P[1] * exp(-P[2] * 1.0) + P[3] * exp(-kr * 1.0) + P[4] * exp(-kb * 1.0)
    @test OSF.sfc_shortwave_transmission(0.0, P[1], P[2], P[3], kr, P[4], kb) == P[1] + P[3] + P[4]
    # PR #598 groupings. kppShapeMomentum/kppShapeScalar keep s*(1-s)*(1-s);
    # only kppShapeMatched's Simple term is s*Math::pow<2>(1-s). The submesoscale
    # shape function squares Tmp once (TmpSq). Sigma = -SigmaMu.
    for s in (0.1, 0.37, 0.9)
        @test KPP.shape_simple(-s) === s * (1.0 - s) * (1.0 - s)
        @test KPP.shape_matched(-s, 0.0) === s * ((1.0 - s) * (1.0 - s))
    end
    for (Z, H) in ((-3.0, 40.0), (-17.3, 40.0), (-1.0, 7.0))
        Tmp = (2 * Z) / H + 1; TmpSq = Tmp * Tmp
        @test UOL.OmegaSubmeso.shape_function(Z, H) === max(0.0, (1 - TmpSq) * (1 + 5 * TmpSq / 21))
    end
    # PR #714: 2 Omega with the GRS80 rotation rate of the Physical Constants Dictionary
    @test UOL.MPASMesh.OMEGA_TWO_OMEGA === 2.0 * 7292115.0e-11
end

@testset "Omega develop: SurfaceTracerFlux (PRs #704, #747, #773)" begin
    tr = zeros(2, N, nC)
    tr[1, :, :] .= 10 .+ rand(rng, N, nC)
    tr[2, :, :] .= 34 .+ rand(rng, N, nC)
    pM = [1.0e4 * (k - 0.5) for k in 1:N, c in 1:nC]
    @testset "sea-ice meltwater salinity guard" begin
        F = fluxes()
        F[4, :] .= 1e-5                                  # sea-ice freshwater
        F[13, 1] = 1e-9                                  # meltwater salinity 0.1 g/kg < SaTop
        F[13, 2] = 1e-6                                  # 100 g/kg > SaTop: capped at SaTop
        code = Val(2)
        SaTop = tr[2, 1, 1]
        h1 = OSF.sfc_sea_ice_liq_enthalpy(F, 1, SaTop, pM[1, 1] * 1e-4, code)
        h2 = OSF.sfc_sea_ice_liq_enthalpy(F, 2, SaTop, pM[1, 2] * 1e-4, code)
        @test h1 == F[4, 1] * UOL.OmegaConstants.Cp0Sw *
                    OSF.ct_freezing(code, F[13, 1] / F[4, 1] * 1000.0, pM[1, 1] * 1e-4, 0.0)
        @test h2 == F[4, 2] * UOL.OmegaConstants.Cp0Sw * OSF.ct_freezing(code, SaTop, pM[1, 2] * 1e-4, 0.0)
    end
    @testset "AD vs FD" begin
        F = fluxes()
        F[4, :] .= 1e-5 .* (1 .+ rand(rng, nC))         # sea-ice meltwater, inside the guard
        F[13, :] .= 1e-7 .* (1 .+ rand(rng, nC))         # meltwater salinity 10..30 g/kg
        w = randn(rng, 2, N, nC); wf = randn(rng, 2, nC)
        for teos in (true, false)
            # (locals declared local: the testset scope below also has an `sf`, and a
            # closure assigning a captured variable boxes it, which hides it from AD)
            f(x, t, p) = begin
                local out = zeros(2, N, nC)
                local sfl = zeros(2, nC)
                OSF.sfc_tracer_forcing!(out, sfl, t, x, a0.minLC, a0.maxLC; iTemp=1, iSalt=2,
                                        teos10=teos, include_shortwave=false, pMid=p)
                wsum(w, out) + 1e3 * wsum(wf, sfl)
            end
            # every input Duplicated (in the model the pressure is part of the
            # differentiated state, like the fluxes and tracers)
            # FD steps relative to each entry (the fluxes are 1e-7..1e2): the meltwater
            # enthalpy is nonlinear in the 1e-7 sea-ice salt flux, and the pressure enters
            # only through it, a 1e-11 change on a 1e2 W m-2 heat flux at a 1e-6 step
            adfd_all("sfc_tracer_forcing! (teos=$teos) wrt fluxes", f, (F, tr, pM), 1; rel=1e-5,
                     floor=0.0)
            adfd_all("sfc_tracer_forcing! (teos=$teos) wrt tracers", f, (F, tr, pM), 2)
            teos && adfd_all("sfc_tracer_forcing! (teos=$teos) wrt pressure", f, (F, tr, pM), 3;
                             rel=1e-2)
        end
        # penetrating shortwave adding to SurfaceTracerFlux, incl. SurfaceBuoyancyDepth
        zI = zeros(N + 1, nC)
        for c in 1:nC, k in 1:N+1
            zI[k, c] = 0.5 - (k - 1) * 2.0 + 1e-3 * rand(rng)
        end
        kr = 0.3 .+ 0.1 .* rand(rng, nC); kb = 0.03 .+ 0.01 .* rand(rng, nC)
        P = [0.58, 2.86, 0.21, 0.21, 1.5]
        g(z, x, r, p) = begin
            local out = zeros(2, N, nC)
            local sfl = zeros(2, nC)
            OSF.penetrating_shortwave!(out, z, x, r, kb, p, a0.minLC, a0.maxLC; iTemp=1,
                                       sfcTrFlux=sfl)
            wsum(w, out) + 1e3 * wsum(wf, sfl)
        end
        # forward: the flux added is SW (1 - T(SurfaceBuoyancyDepth)) HFluxFac
        sf = zeros(2, nC)
        OSF.penetrating_shortwave!(zeros(2, N, nC), zI, F, kr, kb, P, a0.minLC, a0.maxLC; iTemp=1,
                                   sfcTrFlux=sf)
        c = 1; kt = a0.minLC[c]; kbot = a0.maxLC[c]
        Tr = OSF.sfc_shortwave_transmission_below_depth(P[5], abs(zI[kbot+1, c] - zI[kt, c]), P[1],
                                                        P[2], P[3], kr[c], P[4], kb[c])
        @test sf[1, c] == F[12, c] * (1.0 - Tr) * OSF.HFluxFac
        @test sf[2, c] == 0.0
        args = (zI, F, kr, P)
        adfd_all("penetrating_shortwave! + SurfaceTracerFlux wrt interface heights", g, args, 1)
        adfd_all("penetrating_shortwave! + SurfaceTracerFlux wrt fluxes", g, args, 2; rel=1e-2)
        adfd_all("penetrating_shortwave! + SurfaceTracerFlux wrt red extinction", g, args, 3)
        adfd_all("penetrating_shortwave! + SurfaceTracerFlux wrt band parameters and depth", g, args, 4;
                 nidx=5)
    end
end

# KPP's surface buoyancy flux with the shortwave absorbed above SurfaceBuoyancyDepth
# (PR #747), on a developed boundary layer (kpp_combined after 6 steps)
@testset "Omega develop: KPP B0 with penetrating shortwave (PR #747)" begin
    mesh, Prog, Diag, Tend, L, integ, dt = setup_case("kpp_combined")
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
    F0[12, :] .= 150.0                                   # shortwave
    kr0 = 0.3 .+ 0.1 .* rand(rng, nCk); kb0 = 0.03 .+ 0.01 .* rand(rng, nCk)
    swP0 = [0.58, 2.86, 0.21, 0.21, 1.0]
    wd = randn(rng, Nk + 1, nCk); wn = randn(rng, Nk + 1, nCk); wo = randn(rng, nCk)
    wb = randn(rng, nCk)
    function Lk(K, Ct, F, kr, swP; pen=true)
        KPP.kpp_update!(K, L.eos, Ct, Sa0, u0, vt0, F, K0.stressZ, K0.stressM, a.pMid, a.sfcP, a.sv,
                        a.bvf, a.zInt, a.zMid, a.sshCell, kmesh, a.minLC, a.maxLC, a.minLEB,
                        a.maxLET, K0.P, K0.intDiff .+ 1e-4, K0.intVisc .+ 1e-3;
                        use_tracer_forcing=true, langmuir=false, smoothing=true, enhanced=true,
                        match_both=false, pen_sw=pen, kRed=kr, kBlue=kb0, swP=swP)
        return wsum(wd, K.diff) + wsum(wn, K.nonLocal) + wsum(wo, K.osbl) + 1e7 * wsum(wb, K.b0)
    end
    Kf() = deepcopy(K0)
    # forward: B0 with and without the shortwave correction differ by exactly the
    # transmitted shortwave below SurfaceBuoyancyDepth
    Kon = Kf(); Lk(Kon, Ct0, F0, kr0, swP0)
    Koff = Kf(); Lk(Koff, Ct0, F0, kr0, swP0; pen=false)
    @test Kon.b0 != Koff.b0
    @test all(isfinite, Kon.b0) && all(isfinite, Kon.diff)
    # a SurfaceBuoyancyDepth deeper than the column: all shortwave counts, B0 as without
    Kdeep = Kf(); Lk(Kdeep, Ct0, F0, kr0, [0.58, 2.86, 0.21, 0.21, 1.0e5])
    @test Kdeep.b0 == Koff.b0
    dCt = zeros(size(Ct0)); dF = zeros(size(F0)); dkr = zeros(size(kr0)); dP = zeros(size(swP0))
    autodiff(Reverse, Const(Lk), Active, Duplicated(Kf(), Enzyme.make_zero(K0)),
             Duplicated(Ct0, dCt), Duplicated(F0, dF), Duplicated(kr0, dkr), Duplicated(swP0, dP))
    fd_check("kpp_update! (pen_sw) wrt temperature", x -> Lk(Kf(), x, F0, kr0, swP0), Ct0, dCt;
             tol=1e-5)
    fd_check("kpp_update! (pen_sw) wrt surface fluxes", x -> Lk(Kf(), Ct0, x, kr0, swP0), F0, dF;
             tol=1e-5)
    fd_check("kpp_update! (pen_sw) wrt red extinction", x -> Lk(Kf(), Ct0, F0, x, swP0), kr0, dkr;
             tol=1e-5)
    fd_check("kpp_update! (pen_sw) wrt band parameters and depth",
             x -> Lk(Kf(), Ct0, F0, kr0, x), swP0, dP; nidx=5, tol=1e-5)
end
