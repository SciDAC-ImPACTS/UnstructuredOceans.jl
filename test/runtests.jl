using Test
using UnstructuredOceans

include("utilities.jl")

# GPU tests require the UnstructuredOceansCUDAExt extension to be loaded (CUDA.jl installed)
# and actual GPU hardware available (GPU() succeeds).
const _cuda_ext_loaded = !isnothing(Base.get_extension(UnstructuredOceans, :UnstructuredOceansCUDAExt))
const _has_gpu = _cuda_ext_loaded && try (GPU(); true) catch; false end

# Self-contained test files that define their own globals (`const NV`, `build_mesh`,
# ...) run in a fresh module each, so their definitions cannot collide.
include_isolated(file) =
    Base.include(Module(gensym(basename(file))), joinpath(@__DIR__, file))

@testset "UnstructuredOceans" begin

    @testset "Infrastructure Tests" begin
        include("infra/test_Config.jl")
        include("infra/test_timeManager.jl")
    end

    @testset "Operator/Kernel Tests" begin
        include("ocn/test_Operators.jl")
        include_isolated("ocn/test_Del4.jl")
        include_isolated("ocn/test_SplitExplicit.jl")
        include_isolated("ocn/test_Tracers.jl")
    end

    if _has_gpu
        @testset "GPU Tests" begin
            include("ocn/test_GPU.jl")
        end
        @testset "Enzyme Tests" begin
            include("enzyme/test_Enzyme_Operators.jl")
            include("enzyme/test_Enzyme_model_gradient.jl")
            include("enzyme/test_Enzyme_viscosity.jl")
            include_isolated("enzyme/test_Enzyme_omega_terms.jl")
            include_isolated("enzyme/test_Enzyme_split_explicit.jl")
            include_isolated("enzyme/test_Enzyme_tracers.jl")
        end
    end
end
