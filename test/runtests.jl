using Test
using UnstructuredOceans

include("utilities.jl")

# GPU tests require the UnstructuredOceansCUDAExt extension to be loaded (CUDA.jl installed)
# and actual GPU hardware available (GPU() succeeds).
const _cuda_ext_loaded = !isnothing(Base.get_extension(UnstructuredOceans, :UnstructuredOceansCUDAExt))
const _has_gpu = _cuda_ext_loaded && try (GPU(); true) catch; false end

# Self-contained test files that define their own globals (`const NV`, `build_mesh`,
# ...) run in a fresh module each, so their definitions cannot collide. The module
# gets its own `include` (as a `module` block would) for files that include others.
function include_isolated(file)
    m = Module(gensym(basename(file)))
    Core.eval(m, :(include(path) = Base.include($m, path)))
    Base.include(m, joinpath(@__DIR__, file))
end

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

    # Omega column physics (EOS, tridiagonal solver, vertical coordinate,
    # vertical mixing, pressure gradient) incl. AD-vs-FD checks; ~12 min on CPU
    @testset "Omega M3 standalone physics" begin
        include_isolated("ocn/omega_m3/runtests_m3.jl")
    end

    # Omega multilayer split-explicit dynamics (Polaris ocean/column inputs,
    # including the Milestone 4 surface forcing, shortwave and KPP cases)
    # against real Omega output, and the errors on unported switches
    @testset "Omega multilayer dynamics" begin
        include_isolated("ocn/omega_layered/test_layered.jl")
    end

    # ... on planar meshes (Milestone 4): walls, partial bottom cells, the
    # RungeKutta4 and Forward-Backward steppers, against real Omega output
    @testset "Omega multilayer dynamics, planar" begin
        include_isolated("ocn/omega_layered/test_planar.jl")
    end

    # Omega-compatible restart I/O: a restarted run is bitwise identical to the
    # continuous one (multilayer split-explicit and single-layer RK4)
    @testset "Omega restart" begin
        include_isolated("ocn/omega_restart/test_restart.jl")
    end

    # Omega terms for the realistic_global tasks: mesh scaling of del2/del4,
    # Rayleigh damping, day-less time intervals
    @testset "Omega realistic_global terms" begin
        include_isolated("ocn/omega_global/test_global_terms.jl")
    end

    # realistic_global inputs and outputs: a vertical coordinate without
    # MinLayerCell, Omega's GlobalStats analysis file
    @testset "Omega realistic_global I/O" begin
        include_isolated("ocn/omega_global/test_realistic.jl")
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
            # forward mode on CUDA through views/reshapes of device arrays (RK4 coefficients)
            include_isolated("enzyme/test_Enzyme_gpu_forward.jl")
            include_isolated("enzyme/test_Enzyme_tracers.jl")
            include_isolated("enzyme/test_Enzyme_omega_layered.jl")
            include_isolated("enzyme/test_Enzyme_omega_planar.jl")
            # optional derivative rules of the FCT limiters (Advection.FCTDerivative)
            include_isolated("enzyme/test_Enzyme_fct_deriv.jl")
            include_isolated("enzyme/test_Enzyme_omega_column.jl")
            include_isolated("enzyme/test_Enzyme_omega_m5.jl")
            include_isolated("enzyme/test_Enzyme_omega_realistic.jl")
            # checkpointed adjoints of whole runs: scramble test of the checkpointed
            # state, checkpointed vs plain reverse, Taylor and dot tests (Phase 0)
            include_isolated("enzyme/test_Enzyme_checkpointed.jl")
            # checkpointed adjoints of the shallow-water Polaris configurations
            # (manufactured_solution x4, geostrophic, barotropic_gyre; Phase 1)
            include_isolated("enzyme/test_Enzyme_polaris_sw.jl")
            # the same gyre on the Omega multilayer path (one layer, SplitExplicitRK2)
            include_isolated("enzyme/test_Enzyme_omega_gyre.jl")
            # code paths of the Omega develop (0e560b5d30) re-sync: shortwave in
            # SurfaceTracerFlux and KPP B0, sea-ice meltwater enthalpy guard
            include_isolated("enzyme/test_Enzyme_omega_develop.jl")
            # checkpointed adjoints of the tracer-transport configurations
            # (sphere rotation/nondivergent with FCT and order 2, merry_go_round;
            # FCT switch log, correlated tracers, backward transport; Phase 2)
            include_isolated("enzyme/test_Enzyme_polaris_tracers.jl")
            # physical losses (SectionTransport, BoundaryLayerDepth, BottomTracer,
            # BottomDensity, RegionHeatContent) and the mesh-unchanged check of the
            # reverse pass (Phases 3-4)
            include_isolated("enzyme/test_Enzyme_physical_losses.jl")
        end
    end
end
