# Enzyme forward mode on CUDA through derived CuArrays (a contiguous `view` or a
# `reshape` of a CuArray is a new CuArray on the same memory, GPUArrays.derive). CUDA.jl's
# forward rule for that constructor gives the derived array the primal memory as its shadow;
# UnstructuredOceansCUDAEnzymeExt adds the corrected rule. The RungeKutta4 stepper reads its
# coefficients through `view(P.coef, j:j)`, so without the rule the GPU tangents of RK4 runs
# are wrong (a zero seed gave a nonzero tangent). Runs only with a GPU (runtests "Enzyme Tests").
using Test, Enzyme, CUDA, UnstructuredOceans
using KernelAbstractions: @kernel, @index

@kernel function _fwd_axpy!(y, x, t, c)
    i = @index(Global, Linear)
    @inbounds y[i] = x[i] + c[1] * t[i]
end
@kernel function _fwd_axpy_m!(y, x, t, M)
    i = @index(Global, Linear)
    @inbounds y[i] = x[i] + M[2, 1] * t[i]
end
_fwd_view!(y, x, t, K, ::Val{J}) where {J} =
    (_fwd_axpy!(CUDABackend(), 64)(y, x, t, view(K, J:J), ndrange=length(y)); nothing)
_fwd_reshape!(y, x, t, K, ::Val{J}) where {J} =
    (_fwd_axpy_m!(CUDABackend(), 64)(y, x, t, reshape(K, 2, 2), ndrange=length(y)); nothing)

@testset "Enzyme forward mode through derived CuArrays (CUDA)" begin
    n = 300
    x = CuArray(rand(n)); t = CuArray(rand(n)); K = CuArray([8.0, 3.0, 5.0, 7.0])
    for (f, J, sel) in ((_fwd_view!, 1, 1), (_fwd_view!, 3, 3), (_fwd_reshape!, 1, 2))
        for seed in ([0.0, 0.0, 0.0, 0.0], [0.5, 0.25, 2.0, 4.0])
            y = CUDA.zeros(Float64, n); dy = CUDA.zeros(Float64, n)
            autodiff(Forward, f, Const, Duplicated(y, dy), Duplicated(x, CUDA.zeros(Float64, n)),
                     Duplicated(t, CUDA.zeros(Float64, n)), Duplicated(K, CuArray(seed)), Const(Val(J)))
            @test Array(dy) == seed[sel] .* Array(t)
        end
    end
end
