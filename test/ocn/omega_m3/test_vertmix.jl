# Milestone 3: OmegaVertMix unit tests.
#   - implicit tracer/velocity diffusion of a cosine mode: the one-step decay
#     factor equals the backward-Euler factor of the discrete Neumann
#     Laplacian exactly, and many small steps converge to exp(-kappa m^2 t);
#   - conservation of sum(h * phi);
#   - implicit bottom drag and Rayleigh damping on a single layer (closed form);
#   - explicit bottom drag;
#   - coefficients: background / convective / LMD94 shear / boundaries, and
#     the gradient Richardson number + 1-2-1 filter vs a host reference.
using Test, Random
using UnstructuredOceans
const VM = UnstructuredOceans.OmegaVertMix
const OC = UnstructuredOceans.OmegaConstants

# two cells joined by two edges (a periodic pair): every edge has both cells
const coe = Int32[1 2; 2 1]                  # cellsOnEdge (2, nEdges=2)
const eoc = Int32[1 1; 2 2]                  # edgesOnCell (2, nCells=2)
const coc = Int32[2 1; 2 1]                  # cellsOnCell
const neoc = Int32[2, 2]

@testset "OmegaVertMix" begin
    @testset "implicit diffusion of a cosine mode" begin
        N = 40; H = 400.0; h = H / N; κ = 1e-2; dt = 600.0
        sv = fill(1 / OC.RhoSw, N, 2)           # RhoSw*SpecVol = 1
        hk = fill(h, N, 2)
        diff = fill(κ, N + 1, 2); diff[1, :] .= 0; diff[N+1, :] .= 0
        mn = Int32[1, 1]; mx = Int32[N, N]
        m = 3
        zc = [(k - 0.5) * h for k in 1:N]
        mode = cos.(m * π .* zc ./ H)
        Tr = zeros(2, N, 2); Tr[1, :, 1] .= mode; Tr[1, :, 2] .= 2 .* mode; Tr[2, :, :] .= 5.0
        work = VM.VertMixWorkspace(VM.KA.CPU(), N, 2, 2; nTracers=2)
        TrN = similar(Tr)
        VM.tracer_vert_mix_implicit!(TrN, Tr, work, sv, hk, diff, mn, mx, [dt])
        λ = 4 * sin(m * π / (2N))^2 / h^2
        fac = 1 / (1 + dt * κ * λ)
        @test TrN[1, :, 1] ≈ fac .* mode rtol = 1e-12
        @test TrN[1, :, 2] ≈ 2fac .* mode rtol = 1e-12
        @test TrN[2, :, :] ≈ fill(5.0, N, 2) rtol = 1e-14   # constant preserved
        @info "tracer mode decay" factor = TrN[1, 1, 1] / mode[1] backward_euler = fac
        # convergence to the continuous decay with many small steps
        T = 5 * 86400.0; nsteps = 400; dts = T / nsteps
        cur = copy(Tr)
        for _ in 1:nsteps
            VM.tracer_vert_mix_implicit!(TrN, cur, work, sv, hk, diff, mn, mx, [dts])
            cur .= TrN
        end
        amp = cur[1, 1, 1] / mode[1]
        exact = exp(-κ * (m * π / H)^2 * T)
        @info "tracer mode after 5 days" amp exact relerr = abs(amp - exact) / exact
        # exact discrete answer: backward-Euler factor ^ nsteps
        @test amp ≈ (1 / (1 + dts * κ * λ))^nsteps rtol = 1e-10
        # continuous answer within the expected O(h^2) + O(dt) error
        # (~1.1% spatial, ~0.7% temporal here)
        @test abs(amp - exact) / exact < 3e-2
        @test sum(hk[:, 1] .* cur[1, :, 1]) ≈ sum(hk[:, 1] .* Tr[1, :, 1]) atol = 1e-10

        # velocity: same mode on both edges, viscosity at both cells
        U = zeros(N, 2); U[:, 1] .= mode; U[:, 2] .= -mode
        Un = similar(U); KE = zeros(N, 2)
        VM.vel_vert_mix_implicit!(Un, U, work, sv, KE, hk, diff, coe, Int32[1, 1],
                                  Int32[N, N], [dt], [0.0, 0.0])
        @test Un ≈ fac .* U rtol = 1e-12
    end

    @testset "implicit bottom drag / Rayleigh (one layer)" begin
        N = 1; h = 50.0; dt = 3600.0; Cd = 1e-3; r = 1e-4
        sv = fill(1 / 1030.0, N, 2); hk = fill(h, N, 2); visc = zeros(N + 1, 2)
        U = fill(0.3, N, 2); KE = fill(0.5 * 0.3^2, N, 2)
        work = VM.VertMixWorkspace(VM.KA.CPU(), N, 2, 2)
        Un = similar(U)
        VM.vel_vert_mix_implicit!(Un, U, work, sv, KE, hk, visc, coe, Int32[1, 1], Int32[1, 1],
                                  [dt], [Cd, r]; bottom_drag=true, rayleigh=true)
        svk = 1 / 1030.0
        ref = 0.3 * h / (h * (1 + dt * r) + dt * Cd * 0.3 / (OC.RhoSw * svk))
        @test Un[1, 1] ≈ ref rtol = 1e-14
        # explicit drag
        Tend = zeros(N, 2)
        VM.explicit_bottom_drag!(Tend, U, KE, fill(h, N, 2), coe, Int32[1, 1], Int32[1, 1], [Cd])
        @test Tend[1, 1] ≈ -Cd * 0.3 * 0.3 / h rtol = 1e-14
    end

    @testset "coefficients" begin
        rng = MersenneTwister(3)
        N = 16; nC = 2; nE = 2
        mn = Int32[1, 1]; mx = Int32[N, N]
        z = [-(k - 0.5) * 10.0 for k in 1:N, c in 1:nC]
        U = 0.1 .* randn(rng, N, nE); Vt = 0.1 .* randn(rng, N, nE)
        bvf = 1e-5 .* randn(rng, N + 1, nC)          # mixed signs -> convective on some
        p = VM.default_vmix_params()
        dc = [1000.0, 1000.0]; dv = [577.0, 577.0]
        Ri = zeros(N + 1, nC); RiS = zeros(N + 1, nC)
        diff = zeros(N + 1, nC); visc = zeros(N + 1, nC)
        work = VM.VertMixWorkspace(VM.KA.CPU(), N, nC, nE)
        VM.compute_vert_mix!(diff, visc, Ri, RiS, work, U, Vt, bvf, z, (neoc, eoc, coc, dc, dv),
                             mn, mx, Int32[N, N], p)
        # host reference following VertMix.h line by line
        Rr = fill(p[8], N + 1, nC)
        for c in 1:nC, k in 2:N
            nrm = 1e-12; acc = p[8]
            for j in 1:2
                e = eoc[j, c]; cj = coc[j, c]
                dU = U[k-1, e] - U[k, e]; dV = Vt[k-1, e] - Vt[k, e]
                dz = 0.5 * (z[k-1, c] + z[k-1, cj] - (z[k, c] + z[k, cj]))
                s2 = (dU^2 + dV^2) / dz^2
                re = max(0.0, 0.5 * (bvf[k, c] + bvf[k, cj])) / (s2 + 1e-12)
                w = 0.25 * dc[e] * dv[e]
                nrm += w; acc += w * re
            end
            Rr[k, c] = acc / nrm
        end
        Rr[1, :] .= Rr[2, :]; Rr[N+1, :] .= Rr[N, :]
        @test Ri ≈ Rr rtol = 1e-14
        S = copy(Rr)
        for _ in 1:2
            S2 = copy(S)
            for k in 2:N
                S2[k, :] .= (S[k-1, :] .+ 2 .* S[k, :] .+ S[k+1, :]) ./ 4
            end
            S = S2
        end
        @test RiS ≈ S rtol = 1e-14
        nu(ri) = ri <= 0 ? p[5] : ri < p[6] ? (1 - (ri / p[6])^2)^p[7] * p[5] : 0.0
        dref = [k == 1 || k == N + 1 ? 0.0 :
                p[1] + nu(S[k, c]) + (bvf[k, c] < p[4] ? p[3] : 0.0) for k in 1:N+1, c in 1:nC]
        vref = [k == 1 || k == N + 1 ? 0.0 :
                p[2] + nu(S[k, c]) + (bvf[k, c] < p[4] ? p[3] : 0.0) for k in 1:N+1, c in 1:nC]
        @test diff ≈ dref rtol = 1e-14
        @test visc ≈ vref rtol = 1e-14
        @test any(diff .> 0.5) && any(0 .< diff .< 0.5)       # both branches hit
        # background only
        VM.compute_vert_mix!(diff, visc, Ri, RiS, work, U, Vt, bvf, z, (neoc, eoc, coc, dc, dv),
                             mn, mx, Int32[N, N], p; shear=false, convective=false)
        @test all(diff[2:N, :] .== p[1]) && all(visc[2:N, :] .== p[2])
    end

    @testset "tangential velocity" begin
        U = [1.0 2.0; 3.0 4.0]
        Vt = zeros(2, 2)
        VM.compute_tangential_velocity!(Vt, U, Int32[1, 2], Int32[2 1; 0 2], [0.5 0.25; 0.0 0.5])
        @test Vt[:, 1] == 0.5 .* U[:, 2]
        @test Vt[:, 2] == 0.25 .* U[:, 1] .+ 0.5 .* U[:, 2]
    end
end
