# Milestone 3: Enzyme reverse mode vs central finite differences through the
# standalone M3 kernels (CPU backend). Each case is a scalar loss
# L = sum(w .* output) of a host function that launches the KA kernels.
using Test, Random
using Enzyme
using UnstructuredOceans
const E  = UnstructuredOceans.OmegaEos
const TD = UnstructuredOceans.TriDiagSolvers
const VC = UnstructuredOceans.OmegaVertCoord
const PG = UnstructuredOceans.OmegaPGrad
const VM = UnstructuredOceans.OmegaVertMix
const OC = UnstructuredOceans.OmegaConstants

function wsum(w, a)
    s = 0.0
    @inbounds for i in eachindex(a)
        s += w[i] * a[i]
    end
    return s
end

"Compare the AD gradient `g` of `f(x)` with central FD at the `nidx` largest entries."
function fd_check(name, f, x, g; nidx=3, rel=1e-6, tol=1e-5)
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
    @test worst < tol
    return worst
end

rng = MersenneTwister(11)

@testset "Enzyme M3" begin
    # ----------------------------------------------------------------- EOS
    @testset "EOS" begin
        N, nC = 8, 3
        kmin = Int32[1, 2, 1]; kmax = Int32[8, 8, 5]
        ct = 5 .+ 10 .* rand(rng, N, nC); sa = 33 .+ 3 .* rand(rng, N, nC)
        p = 1e5 .* (1:N) .* ones(1, nC) .+ 1e4 .* rand(rng, N, nC)
        w = randn(rng, N, nC)
        function L_teos(sv, ct, sa, p)
            E.compute_specvol!(sv, E.Teos10Eos(), ct, sa, p, kmin, kmax)
            return wsum(w, sv)
        end
        sv = zeros(N, nC); dsv = zeros(N, nC)
        dct = zeros(N, nC); dsa = zeros(N, nC); dp = zeros(N, nC)
        autodiff(Reverse, Const(L_teos), Active, Duplicated(sv, dsv), Duplicated(ct, dct),
                 Duplicated(sa, dsa), Duplicated(p, dp))
        # exact check against the analytic derivative kernel
        s2 = zeros(N, nC); aT = zeros(N, nC); aS = zeros(N, nC); aP = zeros(N, nC)
        E.compute_specvol_and_derivs!(s2, aT, aS, aP, E.Teos10Eos(), ct, sa, p, kmin, kmax)
        mask = [kmin[c] <= k <= kmax[c] for k in 1:N, c in 1:nC]
        @test dct ≈ w .* aT .* mask rtol = 1e-12
        @test dsa ≈ w .* aS .* mask rtol = 1e-12
        @test dp ≈ w .* aP .* mask rtol = 1e-10
        fd_check("TEOS-10 specvol wrt Ct", x -> L_teos(zeros(N, nC), x, sa, p), ct, dct)

        # linear EOS: derivative w.r.t. the coefficients [DRhoDT, DRhoDS, RhoT0S0]
        function L_lin(sv, coeffs, ct, sa)
            E.compute_specvol!(sv, E.LinearEos(coeffs), ct, sa, p, kmin, kmax)
            return wsum(w, sv)
        end
        cf = [-0.2, 0.8, 1000.0]; dcf = zeros(3)
        autodiff(Reverse, Const(L_lin), Active, Duplicated(zeros(N, nC), zeros(N, nC)),
                 Duplicated(cf, dcf), Const(ct), Const(sa))
        fd_check("linear EOS wrt coefficients", x -> L_lin(zeros(N, nC), x, ct, sa), cf, dcf;
                 nidx=3)

        # derivative kernel and TEOS BVF (second derivatives of the polynomial)
        function L_bvf(bvf, sv, ct, sa)
            E.compute_specvol!(sv, E.Teos10Eos(), ct, sa, p, kmin, kmax)
            E.compute_bvf_sq!(bvf, E.Teos10Eos(), ct, sa, p, sv, sv, kmin, kmax)
            return wsum(w, view(bvf, 1:N, :))
        end
        dct .= 0
        autodiff(Reverse, Const(L_bvf), Active, Duplicated(zeros(N + 1, nC), zeros(N + 1, nC)),
                 Duplicated(zeros(N, nC), zeros(N, nC)), Duplicated(ct, dct), Const(sa))
        fd_check("TEOS-10 BVF wrt Ct", x -> L_bvf(zeros(N + 1, nC), zeros(N, nC), x, sa), ct, dct)
    end

    # --------------------------------------------------------------- TriDiag
    @testset "TriDiag" begin
        N, NB = 12, 4
        G = rand(rng, N, NB) .* 50; G[N, :] .= 0
        H = 0.5 .+ rand(rng, N, NB); X = randn(rng, N, NB); w = randn(rng, N, NB)
        function L_td(Y, Hw, Xw, G, H, X)
            TD.thomas_diffusion_solve!(Y, G, H, X; Hw, Xw)
            return wsum(w, Y)
        end
        z() = zeros(N, NB)
        dG = z(); dH = z(); dX = z()
        autodiff(Reverse, Const(L_td), Active, Duplicated(z(), z()), Duplicated(z(), z()),
                 Duplicated(z(), z()), Duplicated(G, dG), Duplicated(H, dH), Duplicated(X, dX))
        f(G_, H_, X_) = L_td(z(), z(), z(), G_, H_, X_)
        fd_check("diffusion solve wrt G", x -> f(x, H, X), G, dG)
        fd_check("diffusion solve wrt H", x -> f(G, x, X), H, dH)
        fd_check("diffusion solve wrt X", x -> f(G, H, x), X, dX)

        DL = randn(rng, N, NB); DU = randn(rng, N, NB); D = 4 .+ rand(rng, N, NB)
        function L_th(Y, Dw, Xw, DL, D, DU, X)
            TD.thomas_solve!(Y, DL, D, DU, X; Dw, Xw)
            return wsum(w, Y)
        end
        dD = z(); dDL = z()
        autodiff(Reverse, Const(L_th), Active, Duplicated(z(), z()), Duplicated(z(), z()),
                 Duplicated(z(), z()), Duplicated(DL, dDL), Duplicated(D, dD), Const(DU), Const(X))
        fd_check("general solve wrt D", x -> L_th(z(), z(), z(), DL, x, DU, X), D, dD)
        fd_check("general solve wrt DL", x -> L_th(z(), z(), z(), x, D, DU, X), DL, dDL)
    end

    # ------------------------------------------------------------- VertCoord
    @testset "VertCoord" begin
        N, nC = 10, 3
        kmin = Int32[1, 2, 1]; kmax = Int32[10, 10, 7]
        h = 5 .+ 5 .* rand(rng, N, nC); ps = [0.0, 1e4, 3e3]; bd = [100.0, 90.0, 60.0]
        sv = (1 / OC.RhoSw) .* (1 .+ 1e-3 .* randn(rng, N, nC))
        wp = randn(rng, N, nC); wz = randn(rng, N, nC); wt = randn(rng, N, nC)
        # zM outside [kmin, kmax] holds Omega's fill value (constant); weight only the
        # active layers so the FD of L is not lost in round-off of 1e37-sized terms
        wz .*= [kmin[c] <= k <= kmax[c] for k in 1:N, c in 1:nC]
        href = fill(7.0, N, nC); mw = collect(range(1.0, 0.2; length=N))
        function L_vc(pI, pM, zI, zM, ssh, tgt, h, sv, ps)
            VC.compute_pressure!(pI, pM, h, ps, kmin, kmax)
            VC.compute_geom_z!(zI, zM, ssh, h, sv, bd, kmin, kmax)
            VC.compute_target_thickness!(tgt, pI, href, mw, kmin, kmax)
            return wsum(wp, pM) * 1e-5 + wsum(wz, zM) + wsum(wt, tgt) + ssh[1] + ssh[2]
        end
        bufs() = (zeros(N + 1, nC), zeros(N, nC), zeros(N + 1, nC), zeros(N, nC), zeros(nC),
                  zeros(N, nC))
        b = bufs(); db = bufs()
        dh = zeros(N, nC); dsv = zeros(N, nC); dps = zeros(nC)
        autodiff(Reverse, Const(L_vc), Active, (Duplicated(b[i], db[i]) for i in 1:6)...,
                 Duplicated(h, dh), Duplicated(sv, dsv), Duplicated(ps, dps))
        fd_check("pressure/z/target wrt pseudo-thickness",
                 x -> L_vc(bufs()..., x, sv, ps), h, dh)
        fd_check("z wrt specvol", x -> L_vc(bufs()..., h, x, ps), sv, dsv; tol=1e-4)
        # L is linear in ps: dL/dps_c = 1e-5 * sum(wp over active layers of c)
        # (target thickness depends only on p_bot - p_top). FD step must be
        # O(1) Pa, not rel*|ps|, to beat round-off in L ~ O(10).
        @test dps ≈ [1e-5 * sum(wp[kmin[c]:kmax[c], c]) for c in 1:nC] rtol = 1e-12
        fd_check("pressure wrt surface pressure", x -> L_vc(bufs()..., h, sv, x), ps .+ 1e3, dps;
                 rel=1e-3)
    end

    # --------------------------------------------------------------- VertMix
    @testset "VertMix" begin
        N = 12; nC = 2; nE = 2
        coe = Int32[1 2; 2 1]; eoc = Int32[1 1; 2 2]; coc = Int32[2 1; 2 1]; neoc = Int32[2, 2]
        mn = Int32[1, 1]; mx = Int32[N, N]; mnE = Int32[1, 1]; mxE = Int32[N, N]
        hk = 8 .+ 4 .* rand(rng, N, nC)
        sv = (1 / OC.RhoSw) .* (1 .+ 1e-3 .* randn(rng, N, nC))
        visc = 1e-3 .* (1 .+ rand(rng, N + 1, nC)); visc[1, :] .= 0; visc[N+1, :] .= 0
        U = 0.1 .* randn(rng, N, nE); KE = 0.01 .* (1 .+ rand(rng, N, nC))
        w = randn(rng, N, nE)
        work = VM.VertMixWorkspace(VM.KA.CPU(), N, nC, nE; nTracers=2)
        dwork = VM.VertMixWorkspace(VM.KA.CPU(), N, nC, nE; nTracers=2)
        dt = [1800.0]; dp = [1e-3, 1e-5]
        function L_vel(Un, work, U, hk, visc, KE)
            VM.vel_vert_mix_implicit!(Un, U, work, sv, KE, hk, visc, coe, mnE, mxE, dt, dp;
                                      bottom_drag=true, rayleigh=true)
            return wsum(w, Un)
        end
        dU = zeros(N, nE); dhk = zeros(N, nC); dvisc = zeros(N + 1, nC); dKE = zeros(N, nC)
        autodiff(Reverse, Const(L_vel), Active, Duplicated(zeros(N, nE), zeros(N, nE)),
                 Duplicated(work, dwork), Duplicated(U, dU), Duplicated(hk, dhk),
                 Duplicated(visc, dvisc), Duplicated(KE, dKE))
        fwork() = VM.VertMixWorkspace(VM.KA.CPU(), N, nC, nE; nTracers=2)
        fd_check("implicit velocity mixing wrt u", x -> L_vel(zeros(N, nE), fwork(), x, hk, visc, KE), U, dU)
        fd_check("implicit velocity mixing wrt h~", x -> L_vel(zeros(N, nE), fwork(), U, x, visc, KE), hk, dhk)
        fd_check("implicit velocity mixing wrt visc", x -> L_vel(zeros(N, nE), fwork(), U, hk, x, KE), visc, dvisc)
        fd_check("implicit bottom drag wrt KE", x -> L_vel(zeros(N, nE), fwork(), U, hk, visc, x), KE, dKE)

        Tr = randn(rng, 2, N, nC); wT = randn(rng, 2, N, nC)
        function L_tr(TrN, work, Tr, diff)
            VM.tracer_vert_mix_implicit!(TrN, Tr, work, sv, hk, diff, mn, mx, dt)
            return wsum(wT, TrN)
        end
        dTr = zeros(2, N, nC); ddiff = zeros(N + 1, nC)
        dwork = VM.VertMixWorkspace(VM.KA.CPU(), N, nC, nE; nTracers=2)
        autodiff(Reverse, Const(L_tr), Active, Duplicated(zeros(2, N, nC), zeros(2, N, nC)),
                 Duplicated(fwork(), dwork), Duplicated(Tr, dTr), Duplicated(visc, ddiff))
        fd_check("implicit tracer mixing wrt tracer", x -> L_tr(zeros(2, N, nC), fwork(), x, visc), Tr, dTr)
        fd_check("implicit tracer mixing wrt diffusivity", x -> L_tr(zeros(2, N, nC), fwork(), Tr, x), visc, ddiff)

        # coefficients through Ri (shear) -- smooth branch: stable stratification
        z = [-(k - 0.5) * 10.0 for k in 1:N, c in 1:nC]
        bvf = 1e-4 .* (1 .+ rand(rng, N + 1, nC))
        Vt = 0.1 .* randn(rng, N, nE)
        Uc = 0.3 .* randn(rng, N, nE)
        par = VM.default_vmix_params(; RiCrit=50.0)   # keep Ri inside the smooth branch
        wd = randn(rng, N + 1, nC)
        function L_coef(diff, visc, Ri, RiS, work, U, bvf)
            VM.compute_vert_mix!(diff, visc, Ri, RiS, work, U, Vt, bvf, z,
                                 (neoc, eoc, coc, [1e3, 1e3], [577.0, 577.0]), mn, mx, mxE, par)
            return wsum(wd, diff) + wsum(wd, visc)
        end
        zc() = zeros(N + 1, nC)
        dUc = zeros(N, nE); dbvf = zeros(N + 1, nC)
        autodiff(Reverse, Const(L_coef), Active, Duplicated(zc(), zc()), Duplicated(zc(), zc()),
                 Duplicated(zc(), zc()), Duplicated(zc(), zc()), Duplicated(fwork(), fwork()),
                 Duplicated(Uc, dUc), Duplicated(bvf, dbvf))
        fd_check("shear mixing coefficients wrt u", x -> L_coef(zc(), zc(), zc(), zc(), fwork(), x, bvf), Uc, dUc)
        fd_check("shear mixing coefficients wrt N^2", x -> L_coef(zc(), zc(), zc(), zc(), fwork(), Uc, x), bvf, dbvf)
    end

    # ----------------------------------------------------------------- PGrad
    @testset "PGrad (full diagnostic chain)" begin
        N = 16
        mn = Int32[1, 1]; mx = Int32[16, 14]
        coe = reshape(Int32[1, 2], 2, 1)
        _, minBot, maxTop, _ = VC.edge_layer_ranges(coe, mn, mx, N)
        h = zeros(N, 2); h[:, 1] .= 30.0; h[1:14, 2] .= 30.0 .* (1 .+ 0.1 .* sin.(1:14))
        T = [20.0 - 0.02 * 30 * k + 0.3 * c for k in 1:N, c in 1:2]
        S = [34.5 + 0.002 * 30 * k + 0.05 * c for k in 1:N, c in 1:2]
        ps = [0.0, 2e3]; bd = [480.0, 430.0]
        w = randn(rng, N, 1)
        nb() = (zeros(N + 1, 2), zeros(N, 2), zeros(N, 2), zeros(N, 2), zeros(N, 2), zeros(N, 2),
                zeros(N + 1, 2), zeros(N, 2), zeros(2), zeros(N, 1),
                PG.PGradFVWorkspace(E.KA.CPU(), N, 2, 1))
        function L_pg(pI, pM, sv, dT, dS, dP, zI, zM, ssh, tend, work, T, S, h, fv::Bool)
            VC.compute_pressure!(pI, pM, h, ps, mn, mx)
            E.compute_specvol_and_derivs!(sv, dT, dS, dP, E.Teos10Eos(), T, S, pM, mn, mx)
            VC.compute_geom_z!(zI, zM, ssh, h, sv, bd, mn, mx)
            if fv
                PG.pgrad_finite_volume!(tend, work, pM, pI, zI, T, S, sv, dT, dS, dP,
                                        zeros(2), zeros(2), coe, [1000.0], mn, mx, minBot, maxTop)
            else
                PG.pgrad_centered!(tend, pM, pI, zI, sv, zeros(2), zeros(2), coe, [1000.0],
                                   minBot, maxTop)
            end
            return wsum(w, tend) * 1e4
        end
        for fv in (false, true)
            name = fv ? "FiniteVolume" : "Centered"
            b = nb(); db = nb()
            dTT = zeros(N, 2); dSS = zeros(N, 2); dh = zeros(N, 2)
            autodiff(Reverse, Const(L_pg), Active, (Duplicated(b[i], db[i]) for i in 1:11)...,
                     Duplicated(T, dTT), Duplicated(S, dSS), Duplicated(h, dh), Const(fv))
            fd_check("$name PGrad wrt Ct", x -> L_pg(nb()..., x, S, h, fv), T, dTT; nidx=4)
            fd_check("$name PGrad wrt Sa", x -> L_pg(nb()..., T, x, h, fv), S, dSS; nidx=4)
            fd_check("$name PGrad wrt pseudo-thickness", x -> L_pg(nb()..., T, S, x, fv), h, dh;
                     nidx=4, tol=1e-4)
        end
    end
end
