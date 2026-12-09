# Per-kernel resolution-scaling benchmark (barotropic gyre)
# =========================================================
# The resolution_scaling_benchmark.jl harness times the WHOLE forward/AD loop, so a
# slow kernel is invisible inside the aggregate. This harness instead times each
# individual compute kernel that a single forward step launches, at every available
# mesh resolution, so suboptimal GPU kernels (launch-overhead-bound, low-occupancy,
# or badly-scaling) stand out on their own.
#
# One forward barotropic-gyre step decomposes into these kernels (grouped by stage):
#
#   diagnostics        (diagnostic_compute!)
#     thicknessFlux           nEdges     u * h_edge
#     velocityDivCell         nCells     divergence of thicknessFlux  (Div op, 2 kernels)
#     relativeVorticity       nVertices  curl of normalVelocity
#     layerThicknessEdge      nEdges     cell->edge interpolation
#   normalVelocity tendency  (compute_normal_velocity_tendency!)
#     zeroTendNormalVel       nEdges
#     pressureGradient        nEdges     -g d(ssh)/dx        (Gradient op)
#     advectionCoriolis       nEdges     linear Coriolis
#     momentumMixing          nEdges     del2 viscosity
#     windForcing             nEdges     surface wind stress
#   layerThickness tendency  (compute_layer_thickness_tendency!)
#     zeroTendLayerThk        nCells
#     thicknessFluxDiv        nCells     divergence of thicknessFlux
#   time integration
#     advanceTimeLevels       fields     copy [end] -> [end-1]
#
# For context the harness ALSO times the three composite drivers (diagnostic_compute!,
# compute_normal_velocity_tendency!, compute_layer_thickness_tendency!) and one full
# ocn_timestep, so per-kernel numbers can be checked against the stage totals.
#
# GPU timing: a kernel launch is asynchronous, so the timed body launches the kernel
# and THEN KA.synchronize(backend)s — otherwise we would measure host launch latency,
# not device execution. Each sample is preceded (untimed) by an identical state reset
# (restore the initial prognostic fields + recompute diagnostics) so every sample times
# the same work, and mutating/accumulating kernels never drift toward Inf across samples.
# The CSV reports the BenchmarkTools MINIMUM (least noise-contaminated) plus median/mean.
#
# Run with:  julia --project=examples examples/barotropic_gyre/kernel_benchmark.jl
#
# Backends: the CPU and every functional CUDA (NVIDIA) or AMDGPU (AMD/ROCm) device
# detected at startup are swept. This makes each output file directly comparable across
# the host and its accelerators without requiring shell configuration.
#
# HPC-friendly output: the CSV is APPENDED to (not overwritten) and every row is
# stamped with the host node, the concrete device string, and a UTC timestamp, so
# per-kernel timings gathered from GPUs on different compute nodes accumulate into one
# shared file and stay attributable.

using Dates
import KernelAbstractions as KA
using BenchmarkTools
using UnstructuredOceans
using GPUArraysCore: @allowscalar
using DelimitedFiles
using Printf

# --- GPU vendors ----------------------------------------------------------------
# Detect and load whichever GPU vendor packages are installed + functional, picking a
# device on each. Each contributes a "name => KA backend" pair to BACKENDS and a
# hardware string to DEVICE_LABELS (written into every row for multi-node provenance).
# @allowscalar above is GPUArraysCore's vendor-agnostic version (works for CuArray and
# ROCArray). The CPU is always included; detected accelerators are appended below.
const BACKENDS      = Pair{String,Any}["CPU" => KA.CPU()]
const DEVICE_LABELS = Dict{String,String}("CPU" => Sys.CPU_NAME)

try
    @eval import CUDA
    if CUDA.functional()
        push!(BACKENDS, "CUDA" => CUDA.CUDABackend())
        DEVICE_LABELS["CUDA"] = CUDA.name(CUDA.device())
    end
catch err
    @debug "CUDA not available for the kernel benchmark" exception = err
end

try
    @eval import AMDGPU
    if AMDGPU.has_rocm_gpu()
        push!(BACKENDS, "AMD" => AMDGPU.ROCBackend())
        DEVICE_LABELS["AMD"] = AMDGPU.HIP.name(AMDGPU.device())
    end
catch err
    @debug "AMDGPU not available for the kernel benchmark" exception = err
end

length(BACKENDS) == 1 && @warn "No functional GPU (CUDA or AMD) detected; benchmarking CPU only."

device_label(bname) = get(DEVICE_LABELS, bname, "unknown")
const HOSTNAME = gethostname()

# Provenance: which code + runtime produced each row (the CSV schema has drifted before;
# rows must be self-describing). git hash is best-effort — a .git-less checkout records
# "unknown" rather than failing.
const GIT_COMMIT = try
    readchomp(`git -C $(@__DIR__) rev-parse --short HEAD`)
catch
    "unknown"
end
const JULIA_VERSION_STR = string(VERSION)
const NTHREADS = Threads.nthreads()

# --- Resolution ladder (barotropic gyre) --------------------------------------------
# Only directories that actually contain a config are swept; ncells/nEdges are read
# from the mesh at run time and written to the CSV.
const BG = @__DIR__
const ALL_RES = [
    (name = "40km", dir = joinpath(BG, "40km"), config = "config.yml"),
    (name = "20km", dir = joinpath(BG, "20km"), config = "config.yml"),
    (name = "10km", dir = joinpath(BG, "10km"), config = "config.yml"),
    (name = "5km",  dir = joinpath(BG, "5km"),  config = "config.yml"),
    (name = "2.5km", dir = joinpath(BG, "2.5km"), config = "config.yml"),
]

const RESOLUTIONS = filter(r -> isfile(joinpath(r.dir, r.config)), ALL_RES)
const SAMPLES = 200
const SECONDS = 30.0
const REPEATS = 1
const CSV = joinpath(BG, "kernel_benchmark.csv")

_dt_seconds(Setup) = convert(Float64, Dates.value(Second(Setup.timeManager.timeStep)))

# --- Kernel catalogue ---------------------------------------------------------------
# Each entry: (group, name, ndrange-field, apply). `ndrange` labels the parallel
# extent the kernel loops over (nEdges/nCells/nVertices) so per-element throughput can
# be derived. `apply(st)` launches the kernel(s) but does NOT synchronize — the timed
# wrapper does that once, after REPEATS launches.
const nV = UnstructuredOceans.NormalVelocity
const lT = UnstructuredOceans.LayerThickness

struct Kernel
    group::String
    name::String
    extent::Symbol            # :nEdges | :nCells | :nVertices | :mixed
    apply::Function
end

const KERNELS = Kernel[
    # diagnostics
    Kernel("diagnostics", "thicknessFlux",      :nEdges,    st -> UnstructuredOceans.calculate_thickness_flux!(st.Diag, st.Prog, st.Mesh)),
    Kernel("diagnostics", "velocityDivCell",    :nCells,    st -> UnstructuredOceans.calculate_velocity_div_cell!(st.Diag, st.Prog, st.Mesh)),
    Kernel("diagnostics", "relativeVorticity",  :nVertices, st -> UnstructuredOceans.calculate_relative_vorticity!(st.Diag, st.Prog, st.Mesh)),
    Kernel("diagnostics", "layerThicknessEdge", :nEdges,    st -> UnstructuredOceans.calculate_layer_thickness_edge!(st.Diag, st.Prog, st.Mesh)),
    # normalVelocity tendency terms
    Kernel("normalVelTend", "pressureGradient",   :nEdges, st -> nV.pressure_gradient_tendency!(st.Tend, st.Prog, st.Diag, st.Mesh, nV.sshGradient)),
    Kernel("normalVelTend", "advectionCoriolis",  :nEdges, st -> nV.horizontal_advection_and_coriolis_tendency!(st.Tend, st.Prog, st.Diag, st.Mesh, nV.linearCoriolis)),
    Kernel("normalVelTend", "momentumMixing",     :nEdges, st -> nV.horizontal_momentum_mixing_tendency!(st.Tend, st.Prog, st.Diag, st.Mesh, nV.Del2)),
    Kernel("normalVelTend", "windForcing",        :nEdges, st -> nV.forcing_tendency!(st.Tend, st.Diag, st.Mesh, UnstructuredOceans.NormalVelocity.WindForcing)),
    # layerThickness tendency
    Kernel("layerThkTend", "thicknessFluxDiv",    :nCells, st -> lT.horizontal_advection_tendency!(st.Tend, st.Prog, st.Diag, st.Mesh)),
    # time integration
    Kernel("integration", "advanceTimeLevels",    :mixed,  st -> UnstructuredOceans.advance_time_levels!(st.Prog)),
    # composite drivers (for cross-checking against the sum of their parts)
    Kernel("composite", "diagnostic_compute!",           :mixed, st -> UnstructuredOceans.diagnostic_compute!(st.Mesh, st.Diag, st.Prog)),
    Kernel("composite", "compute_normal_velocity_tendency!", :nEdges, st -> UnstructuredOceans.compute_normal_velocity_tendency!(st.Tend, st.Prog, st.Diag, st.Mesh)),
    Kernel("composite", "compute_layer_thickness_tendency!", :nCells, st -> UnstructuredOceans.compute_layer_thickness_tendency!(st.Tend, st.Prog, st.Diag, st.Mesh)),
    Kernel("composite", "ocn_timestep",                   :mixed, st -> ocn_timestep(st.timestep, st.Prog, st.Diag, st.Tend, st.Mesh, st.integrator)),
]

# --- State setup / reset ------------------------------------------------------------
snapshot_prog(Prog) = (ssh            = map(copy, Prog.ssh),
                       normalVelocity = map(copy, Prog.normalVelocity),
                       layerThickness = map(copy, Prog.layerThickness))

function restore_prog!(Prog, snap)
    foreach(copyto!, Prog.ssh,            snap.ssh)
    foreach(copyto!, Prog.normalVelocity, snap.normalVelocity)
    foreach(copyto!, Prog.layerThickness, snap.layerThickness)
    return nothing
end

function setup_state(dir, config, backend)
    cd(dir)
    Setup, Diag, Tend, Prog = ocn_init(config; backend=backend)
    Mesh = Setup.mesh
    timestep = KA.zeros(backend, Float64, (1,))
    @allowscalar timestep[1] = _dt_seconds(Setup)
    integrator = parse_integrator(
        UnstructuredOceans.config_get(UnstructuredOceans.config_get(Setup.config.namelist, "time_integration"),
                       "config_time_integrator"))
    edges    = Mesh.HorzMesh.Edges
    cells    = Mesh.HorzMesh.PrimaryCells
    vertices = Mesh.HorzMesh.DualCells
    return (; Prog, Diag, Tend, Mesh, timestep, integrator, backend,
              snap = snapshot_prog(Prog),
              nEdges = edges.nEdges, nCells = cells.nCells,
              nVertices = getfield(vertices, :nVertices))
end

# Untimed per-sample reset: restore the initial prognostic fields and repopulate the
# diagnostics so every tendency kernel sees identical, valid inputs each sample.
function reset_state!(st)
    restore_prog!(st.Prog, st.snap)
    UnstructuredOceans.diagnostic_compute!(st.Mesh, st.Diag, st.Prog)
    KA.synchronize(st.backend)
    return nothing
end

extent_count(st, e) = e === :nEdges    ? st.nEdges :
                      e === :nCells    ? st.nCells :
                      e === :nVertices ? st.nVertices : 0

# --- Timed body ---------------------------------------------------------------------
# Launch the kernel REPEATS times, then synchronize ONCE. Reported time is divided by
# REPEATS downstream so it is per-launch. On GPU this amortizes host launch latency
# into the device-execution estimate; on CPU it is simply REPEATS iterations.
function timed!(apply, st)
    @inbounds for _ in 1:REPEATS
        apply(st)
    end
    KA.synchronize(st.backend)
    return nothing
end

function benchmark_kernel(k::Kernel, st)
    apply = k.apply
    timed!(apply, st)                    # warm-up: JIT compile, untimed
    bench = @benchmarkable timed!($apply, $st) setup = (reset_state!($st)) evals = 1 samples = SAMPLES seconds = SECONDS
    return run(bench)
end

ns_per_launch(trial) = (min    = minimum(trial).time / REPEATS,
                        median = BenchmarkTools.median(trial).time / REPEATS,
                        mean   = BenchmarkTools.mean(trial).time / REPEATS,
                        n      = length(trial.times))

function append_rows!(out, header, rows)
    exists = isfile(out) && filesize(out) > 0
    if exists
        existing = open(readline, out)
        wanted   = chomp(sprint(io -> writedlm(io, header, ',')))
        existing == wanted || error("""
            CSV schema mismatch: $out already exists with a different header.
              existing: $existing
              expected: $wanted
            Appending would misalign columns. Remove/rename the old file (or set a
            different output path in this script) and re-run.""")
    end
    open(out, "a") do io
        exists || writedlm(io, header, ',')      # header only on first creation
        writedlm(io, permutedims(hcat(rows...)), ',')
    end
    return out
end

function main()
    backends    = BACKENDS
    resolutions = RESOLUTIONS
    isempty(resolutions) && error("No barotropic-gyre resolutions found to benchmark.")
    stamp = Dates.format(Dates.now(Dates.UTC), "yyyy-mm-ddTHH:MM:SSZ")

    rows = Vector{Any}[]
    for (bname, backend) in backends
        device = device_label(bname)
        for res in resolutions
            print("\n=== [$bname] $(res.name)  host=$HOSTNAME  device=$device: init + warm-up... "); flush(stdout)
            st = setup_state(res.dir, res.config, backend)
            integrator = string(nameof(st.integrator))
            @printf("nEdges=%d nCells=%d nVertices=%d integrator=%s ===\n",
                    st.nEdges, st.nCells, st.nVertices, integrator)
            @printf("  %-13s %-30s %10s  %12s  %12s  %10s\n",
                    "group", "kernel", "extent", "min(µs)", "median(µs)", "ns/elem")
            for k in KERNELS
                trial = try
                    benchmark_kernel(k, st)
                catch err
                    @printf("  %-13s %-30s  FAILED: %s\n", k.group, k.name, sprint(showerror, err))
                    continue
                end
                s   = ns_per_launch(trial)
                ext = extent_count(st, k.extent)
                nspe = ext > 0 ? s.min / ext : NaN
                @printf("  %-13s %-30s %10d  %12.3f  %12.3f  %10.4f\n",
                        k.group, k.name, ext, s.min/1e3, s.median/1e3, nspe)
                push!(rows, Any[HOSTNAME, device, stamp, GIT_COMMIT, JULIA_VERSION_STR, NTHREADS,
                                bname, res.name, integrator,
                                st.nEdges, st.nCells, st.nVertices,
                                k.group, k.name, string(k.extent), ext, s.n,
                                s.min, s.median, s.mean, nspe])
                GC.gc()
            end
        end
    end

    isempty(rows) && (println("\nNo successful kernels — nothing written."); return nothing)

    # host/device/timestamp/commit/julia/nthreads identify which node+GPU+code produced
    # each row (appended-file safe); integrator records which time-stepper was timed.
    header = ["host" "device" "timestamp" "commit" "julia" "nthreads" "backend" "res" "integrator" "nEdges" "nCells" "nVertices" "group" "kernel" "extent" "extent_count" "samples" "min_ns" "median_ns" "mean_ns" "ns_per_elem"]
    append_rows!(CSV, header, rows)
    println("\nAppended $(length(rows)) row(s) to $CSV")
end

main()
