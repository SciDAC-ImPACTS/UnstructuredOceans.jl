module UnstructuredOceans

    export ocn_run_loop, ocn_run_loop_fwd!, ocn_run_loop_checkpointed!, ocn_loss, OceanModel, ocn_step!, ocn_init, ocn_init_shadows, ocn_init_alarms, is_ringing, advance!, ocn_timestep, change_time_step!, reset!
    export RungeKutta4, ForwardEuler, ForwardBackward, UnsplitRK2, SplitExplicitRK2, parse_integrator,
           integrator_from_config, split_explicit_init!, ocn_physics,
           PrescribeNone, PrescribeInit, PrescribeNonDivergent, PrescribeDivergent
    export write_netcdf, io_initialize, io_write_timestep, io_finalize
    export Clock, OneTimeAlarm, PeriodicAlarm
    # automatic differentiation of whole runs (forward/ad_support.jl)
    export AbstractLoss, SshSquared, WeightedSum, Misfit, RegionTracerContent, TimeIntegrated,
           ocn_loss!, ocn_loss_value, ocn_checkpoint_copy, layered_params, layered_carry,
           layered_param_paths, layered_carry_paths, layered_static_paths,
           ocn_build_model, ocn_expose_controls, ocn_controls

    # MPASMesh
    export VerticalMesh, read_horz_mesh, Mesh, HorzMesh, Constants, ForcingVars, TransportVars,
           Cell, Edge, Vertex

    # Operators
    export GradientOnEdge!,
           DivergenceOnCell!,
           CurlOnVertex!,
           ZeroOutVector!

    # Architectures
    export CPU, GPU, AbstractArchitecture, AbstractSerialArchitecture,
           device, architecture, array_type, on_architecture,
           set_ad_device_heap!, ensure_ad_device_heap!, ad_device_heap,
           AD_DEVICE_HEAP_BYTES, DEFAULT_NTHREADS

    using Dates, Printf, YAML, NCDatasets, UnPack, Statistics, Logging, KernelAbstractions

    include("Architectures.jl")
    # C library math (glibc libm) for bitwise agreement with Omega's CPU build
    include("base/CLibm.jl")

    # include infrastructure code
    # (Should all of this just be it's own module which is imported here?)
    include("infra/Config.jl")
    # Omega physical constants (single definition; OmegaConfig and the M3
    # column-physics modules below all use these)
    include("ocn/OmegaConstants.jl")
    include("infra/OmegaConfig.jl")
    include("infra/TimeManager.jl")
    include("infra/MPASMesh/MPASMesh.jl")
    include("infra/ModelSetup.jl")


    include("ocn/Operators.jl")
    # CPU twin loader: the restructured (GPU) files below run their pre-restructuring
    # versions (src/cpu_base/) on the CPU, see base/cpu_twin.jl
    include("base/cpu_twin.jl")

    # Milestone 3 (Omega port): column physics, used by the multilayer
    # split-explicit dynamics in forward/omega_layered.jl (OmegaConstants is
    # included above, before OmegaConfig)
    for p in ("base/TriDiagSolvers.jl", "ocn/OmegaEos.jl", "ocn/OmegaVertCoord.jl",
              "ocn/OmegaPGrad.jl", "ocn/OmegaVertMix.jl", "ocn/OmegaSfcForcing.jl",
              "ocn/OmegaKPP.jl", "ocn/OmegaSubmeso.jl")
        twin_include(@__MODULE__, [joinpath(@__DIR__, p)], [joinpath(@__DIR__, "cpu_base", p)])
    end
    export OmegaConstants, TriDiagSolvers, OmegaEos, OmegaVertCoord, OmegaPGrad, OmegaVertMix,
           OmegaSfcForcing, OmegaKPP, OmegaSubmeso
    include("ocn/PrognosticVars.jl")
    include("ocn/DiagnosticVars.jl")

    # This infrastructure code is lower down b/c it depends on Prog/Diag structures
    # for now, so those have to be defined before it can be included
    include("infra/OutPut.jl")
    # Omega-compatible restart read/write (Milestone 5)
    include("infra/Restart.jl")
    include("infra/GlobalStats.jl")

    include("ocn/Tendencies/TendencyVars.jl")
    include("ocn/Tendencies/normalVelocity/normalVelocity.jl")
    include("ocn/Tendencies/layerThickness/layerThickness.jl")
    include("ocn/Tendencies/tracers/tracers.jl")

    include("forward/prescribed_velocity.jl")
    include("forward/init.jl")
    include("forward/physics_options.jl")
    include("forward/time_integration.jl")
    let L = ("forward/omega_layered.jl", "forward/omega_layered_horz.jl",
             "forward/omega_layered_vert.jl", "forward/omega_layered_hadv.jl",
             "forward/omega_layered_unsplit.jl", "forward/omega_layered_column.jl")
        twin_include(@__MODULE__, [joinpath(@__DIR__, p) for p in L],
                     [joinpath(@__DIR__, "cpu_base", p) for p in L])
    end
    include("forward/run_loop.jl")
    # losses, checkpointed state and parameters for AD of whole runs
    include("forward/ad_support.jl")

    ###
    ### Needed so we can export names from sub-modules at the top level
    ###
    using .MPASMesh
    using .NormalVelocity
    using .LayerThickness
    using .TracerTendency
end
