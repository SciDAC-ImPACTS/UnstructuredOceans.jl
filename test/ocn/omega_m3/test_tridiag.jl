# Milestone 3: TriDiagSolvers vs dense LU solves.
using Test, LinearAlgebra, Random
using UnstructuredOceans
const TD = UnstructuredOceans.TriDiagSolvers

@testset "TriDiagSolvers" begin
    rng = MersenneTwister(42)
    for N in (1, 2, 7, 64), NB in (1, 13)
        # general form, diagonally dominant
        DL = randn(rng, N, NB); DU = randn(rng, N, NB)
        D = 4.0 .+ abs.(randn(rng, N, NB)); X = randn(rng, N, NB)
        Y = zeros(N, NB)
        TD.thomas_solve!(Y, DL, D, DU, X)
        err = 0.0
        for i in 1:NB
            A = Tridiagonal(DL[2:N, i], D[:, i], DU[1:N-1, i])
            err = max(err, norm(Y[:, i] - Matrix(A) \ X[:, i], Inf) / norm(Matrix(A) \ X[:, i], Inf))
        end
        @test err < 1e-13

        # diffusion form; huge G/H ratios (stiff implicit diffusion)
        G = 10.0 .^ (6 .* rand(rng, N, NB)); G[N, :] .= 0
        H = 0.1 .+ rand(rng, N, NB)
        Yd = zeros(N, NB)
        TD.thomas_diffusion_solve!(Yd, G, H, X)
        errd = 0.0
        for i in 1:NB
            g = G[:, i]; gm = [0.0; g[1:N-1]]
            A = Tridiagonal(-g[1:N-1], H[:, i] .+ gm .+ g, -g[1:N-1])
            ref = Matrix(A) \ X[:, i]
            errd = max(errd, norm(Yd[:, i] - ref, Inf) / norm(ref, Inf))
        end
        @test errd < 1e-10
        N == 64 && NB == 13 && @info "TriDiag max rel err vs dense" general = err diffusion = errd
    end

    # masked rows (G = 0, H = 1, X = 0) decouple, as Omega fills inactive layers
    N = 10
    G = fill(2.0, N, 1); H = ones(N, 1); X = collect(1.0:N)[:, :]
    G[3, 1] = 0; G[N, 1] = 0
    Y = zeros(N, 1); TD.thomas_diffusion_solve!(Y, G, H, X)
    Y1 = zeros(3, 1); TD.thomas_diffusion_solve!(Y1, [G[1:2, :]; 0.0;;], H[1:3, :], X[1:3, :])
    @test Y[1:3, 1] ≈ Y1[:, 1] rtol = 1e-14
    # conservation: sum(H .* Y) == sum(X) for diffusion form
    @test sum(H .* Y) ≈ sum(X) rtol = 1e-13
end
