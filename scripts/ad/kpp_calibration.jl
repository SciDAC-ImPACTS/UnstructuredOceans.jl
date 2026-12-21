# KPP calibration demo (plan ad-omega-configs, Phase 3): recover the KPP critical
# bulk Richardson number Ri_c (kpp_P[1]) and the background diffusivity κ_b
# (vmixParams[1]) of the Polaris kpp_combined single-column task (Omega dynamics,
# split-explicit, dt 600 s, 16 columns x 27 layers) from a reference run, with
# LBFGS on reverse-mode (checkpointed Enzyme) gradients. CPU.
#
# Needs Optim.jl (>= 2) next to the test environment, e.g. a stacked environment:
#   JULIA_LOAD_PATH="@:<env with Optim>:@stdlib" julia -t 8 --project=<testenv> kpp_calibration.jl <mode>
# env: KPP_CASE (Polaris kpp_combined forward dir; default the test input in test/ocn/omega_layered,
#      SimpleShapes), KPP_OUT (output dir), KPP_NSTEPS (576 = 4 days), KPP_NSNAPS, KPP_NOISE, KPP_NGRID.
# The demo in the AD report used the Polaris MatchBoth forward (16 columns x 27 layers).
#
#   julia --project=<testenv> kpp_calibration.jl <mode> [args]
#   modes: probe  - timing, gradient at truth/start, FD check
#          grid   - loss landscape on a grid of (Ri_c, κ_b)
#          calib  - the LBFGS run(s)
#          hess   - Hessian at the truth and Gauss-Newton posterior standard deviations
using Printf, Random, Statistics, Serialization, LinearAlgebra
using Enzyme, Checkpointing
using UnstructuredOceans
import KernelAbstractions as KA
const UO = UnstructuredOceans
using Optim

const CASE = get(ENV, "KPP_CASE", joinpath(@__DIR__, "..", "..", "test", "ocn", "omega_layered", "kpp_combined"))
const OUT = get(ENV, "KPP_OUT", pwd())
const NSTEPS = parse(Int, get(ENV, "KPP_NSTEPS", "576"))     # 4 days at dt = 600 s
const NSNAPS = parse(Int, get(ENV, "KPP_NSNAPS", "24"))
# observation noise in units of σ (0: perfect twin observations)
const NOISE = parse(Float64, get(ENV, "KPP_NOISE", "0"))
const TAG = "$(NSTEPS)" * (NOISE > 0 ? "_noise$(NOISE)" : "")

# truth (the Polaris/Omega configuration values) and the scales of the controls
const RI0 = 0.25
const KB0 = 1.0e-5

build() = cd(CASE) do
    first(ocn_build_model("omega.yml"; backend=KA.CPU()))
end

params(m) = UO.layered_params(m.physics.layered)

"θ = (Ri_c, κ_b) into a copy of the base model."
function with_theta(m0, θ)
    m = deepcopy(m0)
    P = params(m)
    P.kpp_P[1] = θ[1]
    P.vmixParams[1] = θ[2]
    return m
end

# controls in log space: x = (log(Ri_c/RI0), log(κ_b/KB0)); x = 0 is the truth
theta(x) = (RI0 * exp(x[1]), KB0 * exp(x[2]))

"""
Observation operator and loss: final temperature and salinity in every layer of
every column after NSTEPS steps, misfit to the reference weighted by
1/(σ² · nobs) with σ_T = 0.01 °C, σ_S = 0.001 g/kg (an instrument-like noise
level), so J = mean squared normalized misfit.
"""
function make_loss(m0, ref)
    nT, nK, nC = size(ref)
    w = zeros(nT, nK, nC)
    w[1, :, :] .= 1 / (0.01^2)
    w[2, :, :] .= 1 / (0.001^2)
    w ./= 2 * nK * nC
    return Misfit(:tracers, copy(ref), w)
end

function reference(m0, θ)
    m = with_theta(m0, θ)
    for _ in 1:NSTEPS
        ocn_step!(m)
    end
    return Array(m.Prog.tracers[end]), Array(m.physics.layered.a.kpp.osbl)
end

Jval(m0, loss, θ) = ocn_loss_value(with_theta(m0, θ), NSTEPS; loss=loss)

"J and dJ/dθ by checkpointed reverse mode."
function Jgrad(m0, loss, θ)
    m = with_theta(m0, θ)
    dm = ocn_init_shadows(m)
    J = ocn_run_loop_checkpointed!(m, dm, NSTEPS; loss=loss, nsnaps=NSNAPS)
    dP = params(dm)
    return J, [dP.kpp_P[1], dP.vmixParams[1]]
end

function probe()
    m0 = build()
    P = params(m0)
    @printf("kpp_P = %s\nvmixParams = %s\n", string(Array(P.kpp_P)), string(Array(P.vmixParams)))
    T0 = Array(m0.Prog.tracers[end])
    @printf("columns identical in T0: %s\n", all(T0[:, :, c] == T0[:, :, 1] for c in axes(T0, 3)))
    t = @elapsed ref, osbl = reference(m0, (RI0, KB0))
    @printf("primal %d steps: %.2f s; OSBL depth (m) %s\n", NSTEPS, t, string(round.(osbl[1:4]; digits=2)))
    loss = make_loss(m0, ref)
    for θ in ((RI0, KB0), (0.4, 3.0e-5), (0.25, 3.0e-5), (0.4, 1.0e-5))
        t = @elapsed J, g = Jgrad(m0, loss, θ)
        Jp = Jval(m0, loss, θ)
        @printf("θ = (%.3f, %.2e): J = %.6e (primal %.6e) dJ/dRi = %.4e dJ/dκ = %.4e  [%.1f s]\n",
                θ..., J, Jp, g..., t)
        # central FD on each control (relative step 1e-4)
        for i in 1:2
            h = 1e-4 * θ[i]
            θp = collect(θ); θp[i] += h; θm = collect(θ); θm[i] -= h
            fd = (Jval(m0, loss, θp) - Jval(m0, loss, θm)) / (2h)
            @printf("    FD d%d = %.6e  AD = %.6e  rel %.2e\n", i, fd, g[i], abs(fd - g[i]) / max(abs(fd), 1e-300))
        end
    end
end

function grid()
    m0 = build()
    ref, _ = reference(m0, (RI0, KB0))
    loss = make_loss(m0, ref)
    x1 = range(-1.0, 1.0; length=parse(Int, get(ENV, "KPP_NGRID", "21")))
    x2 = range(-2.5, 2.5; length=parse(Int, get(ENV, "KPP_NGRID", "21")))
    Jg = zeros(length(x1), length(x2))
    for (i, a) in enumerate(x1), (j, b) in enumerate(x2)
        Jg[i, j] = Jval(m0, loss, theta((a, b)))
    end
    Serialization.serialize(joinpath(OUT, "kpp_grid_$(NSTEPS).jls"), (x1=collect(x1), x2=collect(x2), J=Jg))
    open(joinpath(OUT, "kpp_grid_$(NSTEPS).csv"), "w") do io
        println(io, "logRi,logKb,Ri,Kb,J")
        for (i, a) in enumerate(x1), (j, b) in enumerate(x2)
            θ = theta((a, b))
            @printf(io, "%.6f,%.6f,%.8e,%.8e,%.10e\n", a, b, θ..., Jg[i, j])
        end
    end
    println("grid done: min J = ", minimum(Jg))
end

function calib(starts)
    m0 = build()
    ref, osbl_ref = reference(m0, (RI0, KB0))
    if NOISE > 0
        rng = MersenneTwister(2026)
        ref[1, :, :] .+= NOISE * 0.01 .* randn(rng, size(ref)[2:3])
        ref[2, :, :] .+= NOISE * 0.001 .* randn(rng, size(ref)[2:3])
    end
    loss = make_loss(m0, ref)
    results = []
    for (name, θs) in starts
        hist = NamedTuple[]
        neval = Ref(0)
        cache = Dict{Vector{Float64}, Tuple{Float64, Vector{Float64}}}()
        function fg!(F, G, x)
            key = copy(x)
            if !haskey(cache, key)
                θ = theta(x)
                t = @elapsed J, gθ = Jgrad(m0, loss, θ)
                gx = gθ .* collect(θ)          # chain rule for the log controls
                neval[] += 1
                cache[key] = (J, gx)
                push!(hist, (eval=neval[], x=copy(x), Ri=θ[1], Kb=θ[2], J=J, g=copy(gx), t=t))
                @printf("[%s] eval %3d  Ri_c = %.6f  κ_b = %.6e  J = %.6e  |g| = %.3e  (%.1f s)\n",
                        name, neval[], θ..., J, norm(gx), t)
                flush(stdout)
            end
            J, gx = cache[key]
            G === nothing || (G .= gx)
            return J
        end
        x0 = [log(θs[1] / RI0), log(θs[2] / KB0)]
        iters = NamedTuple[]
        # Optim 2: the callback receives the solver state (x, f_x, g_x) after each iteration
        cb = function (st)
            push!(iters, (iter=length(iters), J=st.f_x, gnorm=norm(st.g_x), x=copy(st.x)))
            false
        end
        res = optimize(x -> fg!(0.0, nothing, x), (G, x) -> fg!(0.0, G, x), x0, LBFGS(),
                       Optim.Options(; iterations=40, g_abstol=1e-10, f_reltol=0.0, x_abstol=0.0,
                                     callback=cb, extended_trace=true, store_trace=true,
                                     show_trace=false))
        xr = Optim.minimizer(res); θr = theta(xr)
        @printf("[%s] done: %d iterations, %d evaluations; Ri_c = %.8f (err %.2e), κ_b = %.8e (err %.2e), J = %.3e\n",
                name, Optim.iterations(res), neval[], θr[1], θr[1] / RI0 - 1, θr[2], θr[2] / KB0 - 1,
                Optim.minimum(res))
        push!(results, (name=name, start=θs, hist=hist, iters=iters, θ=θr, J=Optim.minimum(res),
                        converged=Optim.converged(res)))
    end
    Serialization.serialize(joinpath(OUT, "kpp_calib_$(TAG).jls"), results)
    open(joinpath(OUT, "kpp_calib_$(TAG).csv"), "w") do io
        println(io, "start,eval,Ri,Kb,J,g1,g2,seconds")
        for r in results, h in r.hist
            @printf(io, "%s,%d,%.10e,%.10e,%.10e,%.6e,%.6e,%.2f\n", r.name, h.eval, h.Ri, h.Kb, h.J,
                    h.g..., h.t)
        end
    end
    open(joinpath(OUT, "kpp_calib_iters_$(TAG).csv"), "w") do io
        println(io, "start,iter,Ri,Kb,J,gnorm")
        for r in results, it in r.iters
            θ = theta(it.x)
            @printf(io, "%s,%d,%.10e,%.10e,%.10e,%.6e\n", r.name, it.iter, θ..., it.J, it.gnorm)
        end
    end
end

"""
Hessian of J in the log controls at the truth (central differences of the
adjoint gradient, step 1e-3) and the Gauss-Newton posterior standard deviations
for observation noise σ: Φ = ½ Σ (d/σ)² = nK nC · J, cov = inv(nK nC · H).
"""
function hess()
    m0 = build()
    ref, _ = reference(m0, (RI0, KB0))
    loss = make_loss(m0, ref)
    nobs2 = size(ref, 2) * size(ref, 3)
    δ = 1e-3
    H = zeros(2, 2)
    for i in 1:2
        xp = zeros(2); xp[i] = δ; xm = zeros(2); xm[i] = -δ
        θp = theta(xp); θm = theta(xm)
        _, gp = Jgrad(m0, loss, θp); _, gm = Jgrad(m0, loss, θm)
        H[:, i] = (gp .* collect(θp) .- gm .* collect(θm)) ./ (2δ)
    end
    Hs = (H + H') / 2
    C = inv(nobs2 * Hs)
    @printf("H (log controls) = [%.6e %.6e; %.6e %.6e], asym %.2e\n", H..., abs(H[1, 2] - H[2, 1]) / abs(H[1, 2]))
    @printf("eigenvalues %s, condition %.3e\n", string(eigvals(Hs)), cond(Hs))
    @printf("posterior sd (σ-level noise): log Ri_c %.4e (%.3f %%), log κ_b %.4e (%.1f %%), corr %.3f\n",
            sqrt(C[1, 1]), 100 * sqrt(C[1, 1]), sqrt(C[2, 2]), 100 * sqrt(C[2, 2]),
            C[1, 2] / sqrt(C[1, 1] * C[2, 2]))
    Serialization.serialize(joinpath(OUT, "kpp_hess_$(NSTEPS).jls"), (H=H, C=C, nobs2=nobs2))
end

mode = isempty(ARGS) ? "probe" : ARGS[1]
if mode == "probe"
    probe()
elseif mode == "grid"
    grid()
elseif mode == "hess"
    hess()
elseif mode == "calib"
    calib(NOISE > 0 ? [("A", (0.40, 3.0e-5))] :
          [("A", (0.40, 3.0e-5)), ("B", (0.15, 0.3e-5)), ("C", (0.35, 0.5e-5))])
end
