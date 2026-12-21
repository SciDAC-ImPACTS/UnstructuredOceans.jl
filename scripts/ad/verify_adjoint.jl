# Gradient checks of the checkpointed adjoint on one Polaris shallow-water forward
# step (plan "ad-omega-configs", Phase 1, section 3 gates):
#   - Taylor tests (ADCheck.taylor_test) of every loss x control (sw_losses,
#     sw_controls: initial h, initial u, viscDel2, viscDel4, windStress,
#     manufactured), a new random direction per loss;
#   - forward/reverse dot tests per control;
#   - checkpointed (Revolve) vs plain reverse vs snapshot = :full, bitwise
#     (run with JULIA_NUM_THREADS=1 on the CPU);
#   - AD/primal time ratio and memory;
#   - the gradients and the final state saved for a CPU-vs-GPU comparison
#     (scripts/ad/compare_backends.jl).
#
#   julia --project=<env> scripts/ad/verify_adjoint.jl <cpu|cuda> <dir>:<nsteps>:<nsnaps>:<out.jls> ...
# Each <dir> holds omega.yml and its inputs (copied from a Polaris forward step);
# the cases run one after the other in one process (compiled code is reused).
# Env: VA_MODES (default "timing,taylor,dot"; also "bitwise"), VA_LOSSES (comma
# list of loss names to keep, default all), VA_CONTROLS (likewise), VA_HEAP_GIB
# (GPU malloc heap in GiB).
using Printf
using Random
using Serialization
using Statistics
using Enzyme
using Checkpointing
using UnstructuredOceans
import KernelAbstractions as KA

const BK = ARGS[1]
if BK == "cuda"
    using CUDA
end
const backend = BK == "cuda" ? CUDA.CUDABackend() : KA.CPU()
const MODES = split(get(ENV, "VA_MODES", "timing,taylor,dot"), ",")
# VA_HEAP_GIB: GPU in-kernel malloc heap (GiB) set before any AD kernel is loaded
# (ensure_ad_device_heap! only raises it, to AD_DEVICE_HEAP_BYTES = 4 GiB)
if BK == "cuda" && haskey(ENV, "VA_HEAP_GIB")
    UnstructuredOceans.set_ad_device_heap!(backend; bytes=round(Int, parse(Float64, ENV["VA_HEAP_GIB"]) * 2^30))
    println("GPU malloc heap set to ", UnstructuredOceans.ad_device_heap(backend) / 2^30, " GiB")
end

# stdout to a file is block-buffered: flush it regularly for the job logs
const FLUSHER = Timer(_ -> flush(stdout), 10; interval=10)

include(joinpath(@__DIR__, "ADPolaris.jl"))
using .ADPolaris
using .ADPolaris.ADCheck

# (maxrss, GPU memory in use, GPU memory reserved); the device-level numbers
# (total - free) when the pool statistics are not available
function gpu_mem()
    BK == "cuda" || return (Sys.maxrss(), 0, 0)
    try
        mi = CUDA.MemoryInfo()
        return (Sys.maxrss(), Int(mi.pool_used_bytes), Int(mi.pool_reserved_bytes))
    catch
        used = try Int(CUDA.total_memory() - CUDA.available_memory()) catch; -1 end
        return (Sys.maxrss(), used, used)
    end
end
# run one section; a failure is reported and the other sections still run
function section(f, name)
    try
        f()
    catch err
        @error "section $name failed" exception = (err, catch_backtrace())
        println("SECTION_FAILED $name: ", first(sprint(showerror, err), 300))
        flush(stdout)
    end
end

function verify(DIR, NSTEPS, NSNAPS, OUT)
    println("verify_adjoint: $DIR backend=$BK nsteps=$NSTEPS nsnaps=$NSNAPS threads=$(Threads.nthreads())")
    BK == "cuda" && println(CUDA.name(CUDA.device()))
    t = time()
    m0 = build(DIR; backend=backend)
    nCells = m0.Mesh.HorzMesh.PrimaryCells.nCells
    nEdges = m0.Mesh.HorzMesh.Edges.nEdges
    @printf("model: %s, nCells %d, nEdges %d, nVertLevels %d, dt %.3f s, controls %s (%.1f s)\n",
            typeof(m0).parameters[1], nCells, nEdges, m0.Mesh.VertMesh.nVertLevels, host(m0.dt)[1],
            join(keys(ocn_controls(m0)), ","), time() - t)

    keep(names, var) = (v = get(ENV, var, ""); isempty(v) ? names : filter(n -> n in split(v, ","), names))
    losses = sw_losses(m0, NSTEPS)
    losses = filter(p -> p.first in keep(first.(losses), "VA_LOSSES"), losses)
    ctls = sw_controls(m0)
    ctls = filter(c -> c.name in keep([c.name for c in ctls], "VA_CONTROLS"), ctls)

    R = Dict{String, Any}("dir" => DIR, "backend" => BK, "nsteps" => NSTEPS, "nsnaps" => NSNAPS,
                          "threads" => Threads.nthreads(), "nCells" => nCells, "nEdges" => nEdges)

    # final state of the forward run (for the CPU-vs-GPU forward round-off)
    let m = deepcopy(m0)
        for _ in 1:NSTEPS; ocn_step!(m); end
        R["final"] = Dict("ssh" => host(m.Prog.ssh[end]), "u" => host(m.Prog.normalVelocity[end]),
                          "h" => host(m.Prog.layerThickness[end]))
    end

    # ------------------------------------------------------------------ adjoints
    R["J"] = Dict{String, Float64}(); R["grad"] = Dict{String, Any}()
    R["adjoint_s"] = Dict{String, Float64}()
    grads = Dict{String, Any}()
    for (lname, loss) in losses
        J, dm, s = run_adjoint(m0, NSTEPS, loss; nsnaps=NSNAPS)
        Jv = ocn_loss_value(deepcopy(m0), NSTEPS; loss=loss)
        @printf("adjoint %-18s J = %.15e (primal %.15e, rel %.1e)  %.1f s\n", lname, J, Jv,
                abs(J - Jv) / max(abs(Jv), 1e-300), s)
        R["J"][lname] = J; R["adjoint_s"][lname] = s
        g = Dict(c.name => control_grad(dm, c) for c in ctls)
        R["grad"][lname] = g; grads[lname] = dm
        for c in ctls
            @printf("    %-14s max|g| %.3e  |g|_2 %.3e\n", c.name, maximum(abs, g[c.name]),
                    sqrt(sum(abs2, g[c.name])))
        end
    end

    # ------------------------------------------------------------- time, memory
    "timing" in MODES && section("timing") do
        lname, loss = losses[1]
        GC.gc(); BK == "cuda" && CUDA.reclaim()
        tp, _ = primal_time(m0, NSTEPS, loss)
        tp, _ = primal_time(m0, NSTEPS, loss)
        ap = @allocated primal_time(m0, NSTEPS, loss)
        GC.gc(); BK == "cuda" && CUDA.reclaim()
        mem0 = gpu_mem()
        _, _, ta = run_adjoint(m0, NSTEPS, loss; nsnaps=NSNAPS)
        mem1 = gpu_mem()
        aa = @allocated run_adjoint(m0, NSTEPS, loss; nsnaps=NSNAPS)
        @printf("TIMING primal %.4f s  adjoint %.4f s  ratio %.2f  (loss %s, %d steps, nsnaps %d)\n",
                tp, ta, ta / tp, lname, NSTEPS, NSNAPS)
        @printf("MEMORY host allocated: primal %.1f MiB, adjoint %.1f MiB; maxrss %.1f MiB; GPU pool used %.1f MiB, reserved %.1f MiB (after the adjoint; before: %.1f / %.1f)\n",
                ap / 2^20, aa / 2^20, mem1[1] / 2^20, mem1[2] / 2^20, mem1[3] / 2^20,
                mem0[2] / 2^20, mem0[3] / 2^20)
        R["timing"] = (primal=tp, adjoint=ta, ratio=ta / tp, alloc_primal=ap, alloc_adjoint=aa,
                       maxrss=mem1[1], gpu_used=mem1[2], gpu_reserved=mem1[3])
    end

    # -------------------------------------------------------------- Taylor tests
    "taylor" in MODES && section("taylor") do
        R["taylor"] = Dict{Tuple{String, String}, Any}()
        for (il, (lname, loss)) in enumerate(losses), (ic, c) in enumerate(ctls)
            rng = MersenneTwister(1000 * il + ic)
            r = taylor_control(m0, grads[lname], c, NSTEPS, loss, rng; label="$lname")
            R["taylor"][(lname, c.name)] = (status=r.status, slope=r.slope, pass=r.pass,
                                            testable=r.testable)
        end
        println("TAYLOR SUMMARY")
        for c in ctls
            st = [R["taylor"][(l, c.name)] for (l, _) in losses]
            @printf("  %-14s %s\n", c.name, join(["$(l):$(s.status)" *
                    (isnan(s.slope) ? "" : @sprintf("(%.2f)", s.slope)) for ((l, _), s) in zip(losses, st)], "  "))
        end
        nfail = count(v -> v.testable && !v.pass, values(R["taylor"]))
        println("TAYLOR failures: $nfail"); flush(stdout)
    end

    # ----------------------------------------------------------------- dot tests
    "dot" in MODES && section("dot") do
        rng = MersenneTwister(77)
        wS = randn(rng, nCells); wU = randn(rng, size(m0.Prog.normalVelocity[end]))
        dev(x) = (y = similar(m0.Prog.ssh[end], eltype(x), size(x)); copyto!(y, x); y)
        _, dmS, _ = run_adjoint(m0, NSTEPS, WeightedSum(:ssh, dev(wS)); nsnaps=NSNAPS)
        _, dmU, _ = run_adjoint(m0, NSTEPS, WeightedSum(:normalVelocity, dev(wU)); nsnaps=NSNAPS)
        R["dot"] = Dict{String, Any}()
        for (ic, c) in enumerate(ctls)
            rS, rU, tf = dot_control(m0, c, NSTEPS, control_grad(dmS, c), control_grad(dmU, c),
                                     wS, wU, MersenneTwister(500 + ic); label=basename(DIR))
            R["dot"][c.name] = (ssh=rS.rel, u=rU.rel, pass=rS.pass && rU.pass, forward_s=tf)
        end
        flush(stdout)
        println("DOT failures: $(count(v -> !v.pass, values(R["dot"])))")
    end

    # ------------------------------------------------- checkpointed vs plain
    "bitwise" in MODES && section("bitwise") do
        lname, loss = losses[end]   # the time-integrated loss
        Jp, dp, _ = run_adjoint(m0, NSTEPS, loss; checkpointing=false)
        _, dp2, _ = run_adjoint(m0, NSTEPS, loss; checkpointing=false)
        Jc, dc, _ = run_adjoint(m0, NSTEPS, loss; nsnaps=NSNAPS)
        Jf, df, _ = run_adjoint(m0, NSTEPS, loss; nsnaps=NSNAPS, snapshot=:full)
        bp = bitwise_shadows(dp2, dp); bc = bitwise_shadows(dc, dp); bf = bitwise_shadows(df, dp)
        @printf("BITWISE (%s, threads %d): J plain %.17e ckpt %.17e full %.17e  identical %s\n",
                lname, Threads.nthreads(), Jp, Jc, Jf, Jp === Jc === Jf)
        @printf("  plain vs plain: %d differing (worst %.2e); checkpointed vs plain: %d (%.2e); :full vs plain: %d (%.2e); nonzero shadows %d\n", length(bp[1]), bp[2],
                length(bc[1]), bc[2], length(bf[1]), bf[2], bc[3])
        isempty(bc[1]) || println("  differing: ", join(bc[1], ", "))
        R["bitwise"] = (J=(Jp, Jc, Jf), plain=bp, ckpt=bc, full=bf)
    end

    Serialization.serialize(OUT, R)
    println("saved $OUT")
    return R
end

for spec in ARGS[2:end]
    dir, n, k, out = split(spec, ":")
    try
        verify(String(dir), parse(Int, n), parse(Int, k), String(out))
    catch err
        @error "case $spec failed" exception = (err, catch_backtrace())
        println("CASE_FAILED $spec: ", first(sprint(showerror, err), 400))
    end
    GC.gc()
end
println("ALL_DONE")
