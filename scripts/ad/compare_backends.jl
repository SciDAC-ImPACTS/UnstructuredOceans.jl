# CPU vs GPU adjoints of one configuration: compares the files that
# scripts/ad/verify_adjoint.jl saved for the two backends (same nsteps).
#
#   julia --project=<env> scripts/ad/compare_backends.jl <cpu.jls> <gpu.jls>
#
# Prints the forward round-off (final ssh, u, h) and, per loss and control, the
# relative difference max|g_gpu - g_cpu| / max|g_cpu| of the gradients. A
# gradient is flagged if its difference exceeds max(1e3 x the forward
# round-off, 1e-10): a pass means the adjoints agree to the forward round-off.
using Printf
using Serialization

const A = Serialization.deserialize(ARGS[1]); const B = Serialization.deserialize(ARGS[2])
@assert A["nsteps"] == B["nsteps"] "different nsteps"
rel(a, b) = maximum(abs.(a .- b); init=0.0) / max(maximum(abs, a; init=0.0), 1e-300)

fwd = maximum(rel(A["final"][k], B["final"][k]) for k in ("ssh", "u", "h"))
@printf("forward (%d steps): ssh %.2e, u %.2e, h %.2e (max %.2e)\n", A["nsteps"],
        rel(A["final"]["ssh"], B["final"]["ssh"]), rel(A["final"]["u"], B["final"]["u"]),
        rel(A["final"]["h"], B["final"]["h"]), fwd)
# tracers (verify_tracers.jl outputs): reported, and included in the tolerance
if haskey(A["final"], "tr") && haskey(B["final"], "tr")
    rtr = rel(A["final"]["tr"], B["final"]["tr"])
    @printf("  tracers %.2e\n", rtr)
    global fwd = max(fwd, rtr)
end
tol = max(1e3 * fwd, 1e-10)
worst = 0.0; nflag = 0
for (l, gA) in sort(collect(A["grad"]); by=first)
    haskey(B["grad"], l) || continue
    @printf("  %-18s J rel %.2e\n", l, abs(A["J"][l] - B["J"][l]) / max(abs(A["J"][l]), 1e-300))
    for (c, g) in sort(collect(gA); by=first)
        r = rel(g, B["grad"][l][c])
        flag = r > tol
        global worst = max(worst, r); global nflag += flag
        @printf("    %-14s rel %.2e  max|g| %.3e %s\n", c, r, maximum(abs, g; init=0.0),
                flag ? "FLAG" : "")
    end
end
@printf("COMPARE worst %.2e, flagged %d (tolerance %.1e)\n", worst, nflag, tol)
