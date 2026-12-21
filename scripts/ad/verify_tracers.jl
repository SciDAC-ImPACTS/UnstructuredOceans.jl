# Gradient checks of the checkpointed adjoint on one Polaris tracer-transport
# forward step (plan "ad-omega-configs", Phase 2): merry_go_round, cosine_bell,
# sphere_transport.
#   - losses (scripts/ad/ADTracers.jl, tracer_losses): thickness-weighted tracer
#     content in a region (RegionTracerContent), misfit to a reference run, and for
#     correlated tracers the departure from the initial nonlinear relation (CorrMix);
#   - controls: the initial tracer, the initial velocity (when it is the
#     transporting velocity of the whole run), and for correlated tracers the
#     initial tracer with its partner tied by the relation (CorrControl);
#   - Taylor tests (ADCheck.taylor_test) in a random and a limiter-preserving
#     direction (shape_direction) per loss x control; with FCT the primal runs
#     carry the switch log, and the points whose limiter branches differ from the
#     base run are reported and left out of the slope fit;
#   - forward/reverse dot tests per control, and for linear schemes (order-2
#     fluxes, no limiter) the primal dot test <A x, y> = <x, Aᵀ y>;
#   - the backward-transport check of the adjoint (steady velocity only);
#   - checkpointed (Revolve) vs plain reverse vs snapshot = :full, bitwise;
#   - AD/primal time ratio and memory; gradients saved for compare_backends.jl.
#
#   julia --project=<env> scripts/ad/verify_tracers.jl <cpu|cuda> <dir>:<nsteps>:<nsnaps>:<out.jls>:<tracer> ...
# Env: VT_MODES (default "timing,taylor,dot,linear,backward"; also "bitwise"),
# VT_EPS_MIN (smallest Taylor step, default 1e-9 with FCT, else 1e-7),
# VT_LOSSES, VT_CONTROLS (comma lists of names to keep), VT_DIRS (Taylor
# directions, default "random,shape"), VT_NOGRAD=1 (skip the per-loss adjoints;
# with modes that do not need them), VA_HEAP_GIB (GPU malloc heap, GiB).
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
const MODES = split(get(ENV, "VT_MODES", "timing,taylor,dot,linear,backward"), ",")
const DIRS = split(get(ENV, "VT_DIRS", "random,shape"), ",")
if BK == "cuda" && haskey(ENV, "VA_HEAP_GIB")
    UnstructuredOceans.set_ad_device_heap!(backend; bytes=round(Int, parse(Float64, ENV["VA_HEAP_GIB"]) * 2^30))
end
const FLUSHER = Timer(_ -> flush(stdout), 10; interval=10)

include(joinpath(@__DIR__, "ADTracers.jl"))
using .ADTracers
using .ADTracers.ADPolaris
using .ADTracers.ADPolaris.ADCheck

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
function section(f, name)
    try
        f()
    catch err
        @error "section $name failed" exception = (err, catch_backtrace())
        println("SECTION_FAILED $name: ", first(sprint(showerror, err), 300))
        flush(stdout)
    end
end

function verify(DIR, NSTEPS, NSNAPS, OUT, TRNAME)
    println("verify_tracers: $DIR backend=$BK nsteps=$NSTEPS nsnaps=$NSNAPS tracer=$TRNAME threads=$(Threads.nthreads())")
    BK == "cuda" && println(CUDA.name(CUDA.device()))
    t = time()
    m0, names = build_tracers(DIR; backend=backend)
    l = tracer_index(names, TRNAME)
    nCells = m0.Mesh.HorzMesh.PrimaryCells.nCells
    nEdges = m0.Mesh.HorzMesh.Edges.nEdges
    nV = m0.Mesh.VertMesh.nVertLevels
    fct = has_fct(m0)
    @printf("model: nCells %d, nEdges %d, nVertLevels %d, dt %.3f s, tracers %s, horizontal %s, vertical %s, prescribed velocity %s, FCT %s (%.1f s)\n",
            nCells, nEdges, nV, host(m0.dt)[1], join(names, ","), get(m0.physics, :tracerHorzAdv, nothing),
            get(m0.physics, :tracerVertAdv, nothing), prescribed_velocity(m0), fct, time() - t)

    # correlated tracers: the partner tied to tracer l by φ_lb = a φ_l² + b in the initial state
    corr = nothing
    for (lb, nm) in enumerate(names)
        (lb == l || startswith(nm, "Temperature") || startswith(nm, "Salinity")) && continue
        a, b, res = corr_relation(m0, l, lb)
        if res < 1e-12 && abs(a) > 1e-3
            @printf("correlated: %s = %.6f %s² + %.6f (residual %.1e)\n", nm, a, TRNAME, b, res)
            corr = (l, lb, a, b)
            # base state exactly on the relation (the control sets both tracers)
            cc0 = CorrControl("initial $TRNAME (+ $nm tied)", l, lb, a, b, control_value(m0, tracer_control(l)))
            m0 = set_control!(m0, cc0, cc0.x0)
            break
        end
    end
    x, = cell_coords(m0)
    _, _, _, sphere, Rs = cell_coords(m0)
    rad = sphere ? 0.35 * Rs : 0.125 * (maximum(x) - minimum(x))
    keep(ns, var) = (v = get(ENV, var, ""); isempty(v) ? ns : filter(n -> n in split(v, ","), ns))
    losses, ind = tracer_losses(m0, NSTEPS, l; region_radius=rad, corr=corr)
    losses = filter(p -> p.first in keep(first.(losses), "VT_LOSSES"), losses)
    ctls = tracer_controls(m0, l)
    corr === nothing || push!(ctls, CorrControl("tied $(TRNAME)+$(names[corr[2]])", corr[1], corr[2],
                                                corr[3], corr[4], control_value(m0, tracer_control(l))))
    ctls = filter(c -> c.name in keep([c.name for c in ctls], "VT_CONTROLS"), ctls)
    println("losses: ", join(first.(losses), ", "), "; controls: ", join([c.name for c in ctls], ", "))

    R = Dict{String, Any}("dir" => DIR, "backend" => BK, "nsteps" => NSTEPS, "nsnaps" => NSNAPS,
                          "threads" => Threads.nthreads(), "nCells" => nCells, "nEdges" => nEdges,
                          "tracer" => TRNAME, "fct" => fct)
    let mf = final_state(m0, NSTEPS)
        R["final"] = Dict("ssh" => host(mf.Prog.ssh[end]), "u" => host(mf.Prog.normalVelocity[end]),
                          "h" => host(mf.Prog.layerThickness[end]), "tr" => host(mf.Prog.tracers[end]))
    end

    # ------------------------------------------------------------------ adjoints
    R["J"] = Dict{String, Float64}(); R["grad"] = Dict{String, Any}(); R["adjoint_s"] = Dict{String, Float64}()
    dms = Dict{String, Any}()
    # VT_NOGRAD=1: skip these adjoints (runs of the backward/bitwise sections only)
    for (lname, loss) in (get(ENV, "VT_NOGRAD", "0") == "1" ? Pair[] : losses)
        J, dm, s = run_adjoint(m0, NSTEPS, loss; nsnaps=NSNAPS)
        Jv = ocn_loss_value(deepcopy(m0), NSTEPS; loss=loss)
        @printf("adjoint %-8s J = %.15e (primal %.15e, rel %.1e)  %.1f s\n", lname, J, Jv,
                abs(J - Jv) / max(abs(Jv), 1e-300), s)
        R["J"][lname] = J; R["adjoint_s"][lname] = s; dms[lname] = dm
        R["grad"][lname] = Dict(c.name => control_grad(dm, c) for c in ctls)
        for c in ctls
            g = R["grad"][lname][c.name]
            @printf("    %-34s max|g| %.3e  |g|_2 %.3e\n", c.name, maximum(abs, g), sqrt(sum(abs2, g)))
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
        @printf("MEMORY host allocated: primal %.1f MiB, adjoint %.1f MiB; maxrss %.1f MiB; GPU pool used %.1f MiB, reserved %.1f MiB (before: %.1f / %.1f)\n",
                ap / 2^20, aa / 2^20, mem1[1] / 2^20, mem1[2] / 2^20, mem1[3] / 2^20, mem0[2] / 2^20, mem0[3] / 2^20)
        R["timing"] = (primal=tp, adjoint=ta, ratio=ta / tp, alloc_primal=ap, alloc_adjoint=aa,
                       maxrss=mem1[1], gpu_used=mem1[2], gpu_reserved=mem1[3])
    end

    # -------------------------------------------------------------- Taylor tests
    "taylor" in MODES && section("taylor") do
        R["taylor"] = Dict{Tuple{String, String, String}, Any}()
        for (il, (lname, loss)) in enumerate(losses), (ic, c) in enumerate(ctls), (id, dk) in enumerate(DIRS)
            rng = MersenneTwister(1000 * il + 10 * ic + id)
            d = dk == "shape" ? shape_direction(rng, m0, c) : direction(rng, m0, c)
            cnt = Any[]
            Jfun = if fct
                L, _ = record_switches!(m0, NSTEPS, loss, c isa CorrControl ? [c.la, c.lb] : [l])
                switch_J(L, NSTEPS, loss; counts=cnt)
            else
                m -> ocn_loss_value(m, NSTEPS; loss=loss)
            end
            # with FCT the branch switches of long runs only vanish at small ε:
            # extend the steps to VT_EPS_MIN (default 1e-9; the noise steps are smaller)
            epsl = (1e-3, 3e-4, 1e-4, 3e-5, 1e-5, 3e-6, 1e-6, 3e-7, 1e-7)
            emin = parse(Float64, get(ENV, "VT_EPS_MIN", fct ? "1e-9" : "1e-7"))
            epsl = (epsl..., filter(e -> e >= emin * (1 - 1e-12), (3e-8, 1e-8, 3e-9, 1e-9))...)
            vals = Float64[]
            Jrec = m -> (v = Jfun(m); push!(vals, first(v)); v)
            r = taylor_control(m0, dms[lname], c, NSTEPS, loss, rng; label="$lname, $dk", d=d, Jfun=Jrec,
                               eps=epsl)
            # Where the log flags a switch at every ε, also judge the same J values
            # ignoring the log (no new runs): if they still fall as ε² (or agree
            # with the gradient to fd_rtol), the flagged switches do not move J
            # beyond the noise at those ε (status_nolog).
            st_nolog = r.status
            if fct && r.status === :switched
                ne = length(r.eps)
                noise = (1e-10, 7e-11, 5e-11, 3e-11, 2e-11, 1e-11)
                cache = Dict{Float64, Float64}(zip((r.eps..., noise...), vals[2:ne+7]))
                gd = sum(control_grad(dms[lname], c) .* d)
                r2 = ADTracers.ADPolaris.ADCheck.taylor_test(ε -> cache[ε], vals[1], gd; eps=r.eps,
                        noise_eps=noise, label="$lname, $dk, d/d $(c.name), ignoring the switch log")
                st_nolog = r2.status
            end
            sw = [q[1] for q in cnt]
            if fct
                # calls: J(0), then the Taylor ε, then the noise steps (then central differences)
                ne = length(r.eps)
                @printf("  switch log (%s, %s, %s): J(0) %d sites; per ε %s; of %d sites per run\n",
                        lname, c.name, dk, sw[1], join(["$(e)=>$(n)" for (e, n) in zip(r.eps, sw[2:ne+1])], " "),
                        cnt[1][3])
                clean = [r.eps[i] for i in 1:ne if sw[i + 1] == 0]
                @printf("  largest ε without a limiter switch: %s\n", isempty(clean) ? "none" : @sprintf("%.1e", maximum(clean)))
            end
            R["taylor"][(lname, c.name, dk)] = (status=r.status, slope=r.slope, pass=r.pass,
                                                testable=r.testable, eps=r.eps, rem=r.rem, switches=cnt,
                                                status_nolog=st_nolog)
        end
        println("TAYLOR SUMMARY")
        for ((ln, cn, dk), s) in sort(collect(R["taylor"]); by=first)
            @printf("  %-8s %-34s %-6s %s%s%s\n", ln, cn, dk, s.status, isnan(s.slope) ? "" : @sprintf(" (%.2f)", s.slope),
                    s.status === :switched ? " [ignoring the log: $(s.status_nolog)]" : "")
        end
        println("TAYLOR failures: ", count(v -> v.testable && !v.pass, values(R["taylor"])))
        flush(stdout)
    end

    # ----------------------------------------------------------------- dot tests
    "dot" in MODES && section("dot") do
        rng = MersenneTwister(77)
        w = randn(rng, size(m0.Prog.tracers[end]))
        _, dmW, _ = run_adjoint(m0, NSTEPS, WeightedSum(:tracers, dev_like(m0, w)); nsnaps=NSNAPS)
        R["dot"] = Dict{String, Any}()
        for (ic, c) in enumerate(ctls)
            c isa CorrControl && continue
            d = direction(MersenneTwister(500 + ic), m0, c)
            r = dot_tracer(m0, c, NSTEPS, w, control_grad(dmW, c), d; label=basename(DIR))
            R["dot"][c.name] = r
        end
        println("DOT failures: $(count(v -> !v.pass, values(R["dot"])))")
        flush(stdout)
    end

    # --------------------------------- primal dot test of a linear tracer map
    "linear" in MODES && !fct && section("linear") do
        rng = MersenneTwister(91)
        y = randn(rng, size(m0.Prog.tracers[end])[2:3]...)
        w = zeros(size(m0.Prog.tracers[end])); w[l, :, :] .= y
        _, dmY, _ = run_adjoint(m0, NSTEPS, WeightedSum(:tracers, dev_like(m0, w)); nsnaps=NSNAPS)
        g = control_grad(dmY, tracer_control(l))
        xr = randn(rng, size(y))
        r = linear_dot(m0, l, NSTEPS, y, g, xr; label=basename(DIR))
        R["linear"] = r
        println("LINEAR dot: ", r.pass ? "pass" : "FAIL", @sprintf(" rel %.2e", r.rel))
    end

    # ----------------------------------------------------- backward transport
    "backward" in MODES && (prescribed_velocity(m0) === nothing || prescribed_velocity(m0) === UnstructuredOceans.PrescribeInit) &&
        section("backward") do
            mf = final_state(m0, NSTEPS)
            tr0 = host(m0.Prog.tracers[end])[l, :, :]; trN = host(mf.Prog.tracers[end])[l, :, :]
            bg = ADTracers.background(tr0)
            ic = argmax(vec(maximum(abs.(trN .- bg); dims=1)))
            xs, ys, zs, sph, _ = cell_coords(m0)
            ctr = [xs[ic], ys[ic], zs[ic]]
            R["backward"] = Dict{String, Any}()
            R["coords"] = (x=xs, y=ys, z=zs, depth=ADTracers.layer_depth(m0),
                           area=host(m0.Mesh.HorzMesh.PrimaryCells.areaCell))
            for smooth in (true, false)
                depth = nothing
                if nV > 1
                    dz = ADTracers.layer_depth(m0)
                    kc = argmax(abs.(trN[:, ic] .- bg))
                    depth = (dz[kc, ic], 0.25 * sum(host(m0.Prog.layerThickness[end])[:, ic]))
                end
                ind = region_indicator(m0, ctr; radius=rad, smooth=smooth, depth=depth)
                r = backward_transport_check(m0, NSTEPS, l, ind; label="$(basename(DIR)) $(smooth ? "smooth" : "indicator")")
                R["backward"][smooth ? "smooth" : "indicator"] = r
            end
        end

    # ------------------------------------------------- checkpointed vs plain
    "bitwise" in MODES && section("bitwise") do
        lname, loss = losses[1]
        Jp, dp, _ = run_adjoint(m0, NSTEPS, loss; checkpointing=false)
        _, dp2, _ = run_adjoint(m0, NSTEPS, loss; checkpointing=false)
        Jc, dc, _ = run_adjoint(m0, NSTEPS, loss; nsnaps=NSNAPS)
        Jf, df, _ = run_adjoint(m0, NSTEPS, loss; nsnaps=NSNAPS, snapshot=:full)
        bp = bitwise_shadows(dp2, dp); bc = bitwise_shadows(dc, dp); bf = bitwise_shadows(df, dp)
        @printf("BITWISE (%s, threads %d): J plain %.17e ckpt %.17e full %.17e  identical %s\n",
                lname, Threads.nthreads(), Jp, Jc, Jf, Jp === Jc === Jf)
        @printf("  plain vs plain: %d differing (worst %.2e); checkpointed vs plain: %d (%.2e); :full vs plain: %d (%.2e); nonzero shadows %d\n",
                length(bp[1]), bp[2], length(bc[1]), bc[2], length(bf[1]), bf[2], bc[3])
        isempty(bc[1]) || println("  differing: ", join(bc[1], ", "))
        R["bitwise"] = (J=(Jp, Jc, Jf), plain=bp, ckpt=bc, full=bf)
    end

    Serialization.serialize(OUT, R)
    println("saved $OUT")
    return R
end

for spec in ARGS[2:end]
    dir, n, k, out, tr = split(spec, ":")
    try
        verify(String(dir), parse(Int, n), parse(Int, k), String(out), String(tr))
    catch err
        @error "case $spec failed" exception = (err, catch_backtrace())
        println("CASE_FAILED $spec: ", first(sprint(showerror, err), 400))
    end
    GC.gc()
end
println("ALL_DONE")
