"""
    TriDiagSolvers

Batched tridiagonal solvers ported from Omega `components/omega/src/base/TriDiagSolvers.h`
(the CPU `ThomasSolver` and `ThomasDiffusionSolver`). One work-item solves one
system (one column), sweeping the rows sequentially.

Storage: every array is `(NRow, NBatch)` -- row index first, matching the
`(nVertLevels, nCells/nEdges)` layout of the model fields -- and system `i` is
column `i`.

General form (`thomas_solve!`), row `k`:

    DL[k] x[k-1] + D[k] x[k] + DU[k] x[k+1] = X[k]     (DL[1], DU[NRow] unused)

Diffusion form (`thomas_diffusion_solve!`), row `k`:

    -G[k-1] y[k-1] + (G[k-1] + G[k] + H[k]) y[k] - G[k] y[k+1] = X[k]

with `G[k]` the coupling between rows `k` and `k+1` (`G[NRow]` must be 0 and
`G[0]` is taken as 0). This is the form Omega's implicit vertical mixing builds;
the elimination works on `H` and the accumulated `Alpha` rather than on the
assembled diagonal, which keeps it stable for very large `G/H` (Omega's
"diffusion-type systems, with better stability").

AD design (Enzyme reverse mode through KernelAbstractions):
- the row loops have static bounds `1:N` with `N` passed as `Val`;
- no input is overwritten: the eliminated diagonal and right-hand side go to
  workspace arrays (`Dw`/`Hw`, `Xw`), the solution to `Y`; each element is
  written exactly once, so reverse mode needs no tape for overwritten values;
- the `Alpha` recurrence is carried in a register.

`*_column!` are `@inline` device functions so other kernels (e.g. the fused
setup+solve kernels of `OmegaVertMix`) can call them for their own column `i`.

Omega's GPU variants (`PCRSolver`, `PCRDiffusionSolver`, parallel cyclic
reduction across a team) are not ported; on GPU these kernels still run one
column per thread, which agrees with PCR to round-off.
"""
module TriDiagSolvers

using KernelAbstractions
const KA = KernelAbstractions

export thomas_solve!, thomas_diffusion_solve!, thomas_column!, thomas_diffusion_column!

const NTHREADS = 64

"""
    thomas_column!(Y, Dw, Xw, DL, D, DU, X, i, Val(N))

Thomas algorithm for column `i` (Omega `ThomasSolver::solve`).
"""
@inline function thomas_column!(Y, Dw, Xw, DL, D, DU, X, i, ::Val{N}) where {N}
    @inbounds begin
        Dw[1, i] = D[1, i]
        Xw[1, i] = X[1, i]
        for k in 2:N
            W = DL[k, i] / Dw[k-1, i]
            Dw[k, i] = D[k, i] - W * DU[k-1, i]
            Xw[k, i] = X[k, i] - W * Xw[k-1, i]
        end
        Y[N, i] = Xw[N, i] / Dw[N, i]
        for kk in 1:N-1
            k = N - kk
            Y[k, i] = (Xw[k, i] - DU[k, i] * Y[k+1, i]) / Dw[k, i]
        end
    end
    return nothing
end

"""
    thomas_diffusion_column!(Y, Hw, Xw, G, H, X, i, Val(N))

Diffusion-form Thomas algorithm for column `i` (Omega
`ThomasDiffusionSolver::solve`), 1-based translation:

    Alpha[1] = 0
    Alpha[k] = G[k-1] (H[k-1] + Alpha[k-1]) / (H[k-1] + Alpha[k-1] + G[k-1])
    Hw[k]    = H[k] + Alpha[k] + G[k]
    Xw[k]    = X[k] + G[k-1] / Hw[k-1] * Xw[k-1]
    Y[N]     = Xw[N] / Hw[N];   Y[k] = (Xw[k] + G[k] Y[k+1]) / Hw[k]
"""
@inline function thomas_diffusion_column!(Y, Hw, Xw, G, H, X, i, ::Val{N}) where {N}
    @inbounds begin
        alpha = zero(eltype(Hw))
        Hw[1, i] = H[1, i] + G[1, i]
        Xw[1, i] = X[1, i]
        for k in 2:N
            hprev = H[k-1, i] + alpha
            alpha = G[k-1, i] * hprev / (hprev + G[k-1, i])
            Hw[k, i] = H[k, i] + (alpha + G[k, i])   # Omega: H += (Alpha + G)
            Xw[k, i] = X[k, i] + G[k-1, i] / Hw[k-1, i] * Xw[k-1, i]
        end
        Y[N, i] = Xw[N, i] / Hw[N, i]
        for kk in 1:N-1
            k = N - kk
            Y[k, i] = (Xw[k, i] + G[k, i] * Y[k+1, i]) / Hw[k, i]
        end
    end
    return nothing
end

@kernel function thomas_kernel!(Y, Dw, Xw, @Const(DL), @Const(D), @Const(DU), @Const(X), n)
    i = @index(Global, Linear)
    thomas_column!(Y, Dw, Xw, DL, D, DU, X, i, n)
end

@kernel function thomas_diffusion_kernel!(Y, Hw, Xw, @Const(G), @Const(H), @Const(X), n)
    i = @index(Global, Linear)
    thomas_diffusion_column!(Y, Hw, Xw, G, H, X, i, n)
end

"""
    thomas_solve!(Y, DL, D, DU, X; Dw=similar(D), Xw=similar(X))

Solve the `size(X,2)` tridiagonal systems (general form). `Y` may not alias
any input. Workspaces may be supplied to avoid allocation.
"""
function thomas_solve!(Y, DL, D, DU, X; Dw=similar(D), Xw=similar(X), nthreads=NTHREADS)
    backend = KA.get_backend(Y)
    N, NB = size(X)
    thomas_kernel!(backend, nthreads)(Y, Dw, Xw, DL, D, DU, X, Val(N); ndrange=NB)
    return Y
end

"""
    thomas_diffusion_solve!(Y, G, H, X; Hw=similar(H), Xw=similar(X))

Solve the `size(X,2)` diffusion-form tridiagonal systems.
"""
function thomas_diffusion_solve!(Y, G, H, X; Hw=similar(H), Xw=similar(X), nthreads=NTHREADS)
    backend = KA.get_backend(Y)
    N, NB = size(X)
    thomas_diffusion_kernel!(backend, nthreads)(Y, Hw, Xw, G, H, X, Val(N); ndrange=NB)
    return Y
end

end # module TriDiagSolvers
