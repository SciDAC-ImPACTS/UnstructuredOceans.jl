# %%
using Dates
using UnstructuredOceans
using Statistics
import KernelAbstractions as KA
using GPUArraysCore: @allowscalar

function ocn_run(config_fp, arch::AbstractArchitecture = CPU())
    backend = UnstructuredOceans.device(arch)
    println("Setting the backend...")
    @show backend

    # Initialize the model
    Setup, Diag, Tend, Prog = ocn_init(config_fp; backend=backend)
    println("Initialized the model")
    clock, simulationAlarm, outputAlarm = ocn_init_alarms(Setup)
    println("Initialized the clock.")
    timestep = KA.zeros(backend, Float64, (1,))
    @allowscalar timestep[1] = Dates.value(Millisecond(Setup.timeManager.timeStep)) / 1000

    dt_seconds = Dates.value(Millisecond(Setup.timeManager.timeStep)) / 1000
    integrator = UnstructuredOceans.integrator_from_config(Setup.config, dt_seconds)
    println("Time integrator: $integrator")
    physics = ocn_physics(Setup.config, Setup.mesh)
    println("Physics: ", physics)
    layered = get(physics, :layered, nothing)
    # Omega StartType Continue/Branch/Hybrid: the rest of the Restart group and
    # the clock come from the restart file (PrognosticVars already read the state)
    restart = UnstructuredOceans.omega_restart_config(Setup.config)
    readRestart = UnstructuredOceans.restart_reads(restart)
    readRestart && UnstructuredOceans.restart_read!(Setup, Prog; layered=layered)
    if layered !== nothing
        # Omega SplitExplicitRK2Stepper::prepareFirstStep, multilayer
        UnstructuredOceans.layered_init!(layered, Prog, Setup.mesh, timestep;
                                         read_restart=readRestart)
    elseif integrator <: UnstructuredOceans.SplitExplicitRK2 && !readRestart
        # Omega SplitExplicitRK2Stepper::initializeStateFromInput (cold start)
        UnstructuredOceans.split_explicit_init!(Prog, Setup.mesh)
    end
    # seconds since the clock start (Omega SimTime - StartTime), on device
    simTime = KA.zeros(backend, Float64, 1)
    @allowscalar simTime[1] = UnstructuredOceans.restart_sim_time(clock)
    initial_record = UnstructuredOceans.history_initial_record(
        Setup.config, clock, simulationAlarm.ringTime)
    output_ds = io_initialize(Setup, Prog; layered=layered, initial_record=initial_record)
    writer = restart === nothing ? nothing : UnstructuredOceans.RestartWriter(restart, clock)
    ocn_run_loop(timestep, Prog, Diag, Tend, Setup, integrator, clock, simulationAlarm, outputAlarm;
                 output_ds=output_ds, physics=physics, simTime=simTime, restart=writer,
                 histories=UnstructuredOceans.extra_histories(Setup))
    io_finalize(output_ds)

    arch_str = arch isa GPU ? "GPU" : "CPU"

    println("UnstructuredOceans.jl ran on $arch_str")
    println(clock.currTime)
end

if abspath(PROGRAM_FILE) == @__FILE__
    if isfile(ARGS[1])
        if length(ARGS) == 2 && ARGS[2] == "cuda"
            using CUDA
            ocn_run(ARGS[1], GPU())
        else
            ocn_run(ARGS[1])
        end
    else
        error("yaml config file invalid")
    end
end
