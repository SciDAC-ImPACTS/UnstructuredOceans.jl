# Gradient checks shared by the AD tests (plan "ad-omega-configs", Phase 0):
#
#   taylor_test   |J(x+εd) - J(x) - ε<g,d>| must fall as ε² (slope fit over
#                 consecutive ε above the measured round-off of J and without a
#                 branch switch), or sit at that round-off
#   dot_test      forward/reverse consistency <ẏ, ȳ> = <ẋ, x̄>
#   compare_backends  agreement of two gradients (CPU vs GPU) to a tolerance
#
# include("ADCheck.jl") defines the module `ADCheck`; `using .ADCheck`.
module ADCheck

using Printf

export taylor_test, dot_test, compare_backends, rel_diff

"""
    taylor_test(J, J0, gd; eps=10.0 .^ (-3:-1:-7), noise_eps=(1e-10, 3e-11, 1e-11),
                slope=2, tol=0.2, window=3, resolve=10, fd_rtol=1e-6, min_digits=3,
                label="") -> NamedTuple

Second-order Taylor test of a gradient. `J(ε)` returns the loss at `x + ε d`, or
a tuple `(loss, switched::Bool)` where `switched` says that a piecewise branch
(KPP index, convection, shear Ri regime, ...) differs from the unperturbed run (a
"switch log"); `J0 = J(0)` and `gd = <∇J(x), d>` the AD directional derivative.
The remainder `r(ε) = |J(ε) - J0 - ε gd|` must fall as `ε^2`.

The round-off of `J` depends on the loss and the model (sums of thicknesses,
cancellation in ssh, ...), so it is measured, not assumed. The noise `σ` is the
largest of: the remainders at the tiny steps `noise_eps` (where `C ε²` and the
error `e |ε gd|` of a wrong gradient are negligible), the median remainder at the
`window` smallest unswitched `eps` if those are flat (max/min < 5 over a decade of
ε; a wrong gradient falls 10x, a correct one 100x), and 4 ulps of `J0`. A
remainder is *resolved* if it exceeds `resolve * σ`. Outcome (`status`):
- `:insensitive`: `max |ε gd| < 10^min_digits σ`: J does not resolve the control
  to `min_digits` digits (nothing to test; not a pass);
- `:switched`: fewer than `window` points of `eps` without a branch switch
  (nothing to test; not a pass);
- `:slope`: some run of `window` consecutive resolved, unswitched points has a
  least-squares slope of `log r` against `log ε` within `slope ± tol`;
- `:fd`: no such run, but the finite difference agrees with the gradient to
  `fd_rtol` at some unswitched point, `min r(ε) / |ε gd| <= fd_rtol` (a gradient
  wrong by a relative `e` keeps `r / |ε gd| >= e` at every ε);
- `:noise`: no unswitched remainder is resolved: the finite difference agrees with
  the gradient to the noise, `resolve σ / max |ε gd| <= 10^(1-min_digits)` (a pass,
  but a weak one);
- `:fail` otherwise.
`pass` is true for `:slope`, `:fd` and `:noise`; `testable` is false for
`:insensitive` and `:switched`. Returns `(pass, testable, status, slope, noise,
eps, rem)` and prints a table.
"""
function taylor_test(J, J0, gd; eps=10.0 .^ (-3:-1:-7), noise_eps=(1e-10, 3e-11, 1e-11),
                     slope=2.0, tol=0.2, window=3, resolve=10.0, fd_rtol=1e-6, min_digits=3,
                     label="")
    eps = collect(Float64, eps)
    unpack(v) = v isa Tuple ? (Float64(v[1]), Bool(v[2])) : (Float64(v), false)
    J0 = unpack(J0)[1]
    vals = [unpack(J(ε)) for ε in eps]
    Jv = first.(vals); sw = last.(vals)
    rem = [abs(Jv[i] - J0 - eps[i] * gd) for i in eachindex(eps)]
    nz = [unpack(J(δ)) for δ in noise_eps]
    nrem = [abs(nz[k][1] - J0 - noise_eps[k] * gd) for k in eachindex(noise_eps) if !nz[k][2]]
    σ = max(maximum(filter(isfinite, nrem); init=0.0), 4 * Base.eps(abs(J0)))
    tail = [rem[i] for i in eachindex(eps) if !sw[i] && isfinite(rem[i])]
    if length(tail) >= window
        t = sort(tail[end-window+1:end])
        t[1] > 0 && t[end] / t[1] < 5 && (σ = max(σ, t[(window + 1) ÷ 2]))
    end
    res = [!sw[i] && isfinite(rem[i]) && rem[i] > resolve * σ for i in eachindex(eps)]
    @printf("Taylor test %s: J0 = %.15e, <g,d> = %.15e, noise σ = %.2e\n", label, J0, gd, σ)
    for i in eachindex(eps)
        @printf("  ε = %.1e  remainder = %.3e  rem/|ε gd| = %.2e %s\n", eps[i], rem[i],
                rem[i] / abs(eps[i] * gd), sw[i] ? "(branch switch)" : res[i] ? "" : "(noise)")
    end
    result(status, s) = (pass=status in (:slope, :fd, :noise),
                         testable=!(status in (:insensitive, :switched)),
                         status=status, slope=s, noise=σ, eps=eps, rem=rem)
    if maximum(abs(ε * gd) for ε in eps) < 10.0^min_digits * σ
        @printf("  -> insensitive: max |ε gd| below 10^%d σ, not testable\n", min_digits)
        return result(:insensitive, NaN)
    end
    if count(!, sw) < window
        @printf("  -> fewer than %d ε without a branch switch, not testable\n", window)
        return result(:switched, NaN)
    end
    fit(ii) = (lx = log.(eps[ii]); ly = log.(rem[ii]); mx = sum(lx) / length(lx);
               my = sum(ly) / length(ly); sum((lx .- mx) .* (ly .- my)) / sum((lx .- mx) .^ 2))
    best = NaN
    for j in 1:(length(eps) - window + 1)
        all(res[j:j+window-1]) || continue
        s = fit(j:j+window-1)
        (isnan(best) || abs(s - slope) < abs(best - slope)) && (best = s)
    end
    if !isnan(best) && abs(best - slope) <= tol
        @printf("  -> pass: slope %.3f over %d consecutive ε (expected %.1f ± %.2f)\n", best, window,
                slope, tol)
        return result(:slope, best)
    end
    fdrel = minimum((rem[i] / abs(eps[i] * gd) for i in eachindex(eps) if !sw[i]); init=Inf)
    if fdrel <= fd_rtol
        @printf("  -> pass: no clean ε² window (best slope %.3f), finite difference agrees to %.1e\n",
                best, fdrel)
        return result(:fd, best)
    end
    if !any(res)
        @printf("  -> pass (noise): every remainder at the noise; finite difference agrees to %.1e\n",
                fdrel)
        return result(:noise, best)
    end
    @printf("  -> FAIL: best slope %.3f, finite difference agrees only to %.1e\n", best, fdrel)
    return result(:fail, best)
end

_dot(a, b) = sum(Float64(x) * Float64(y) for (x, y) in zip(Array(a), Array(b)))
_dot(a::Tuple, b::Tuple) = sum(_dot(x, y) for (x, y) in zip(a, b))

"""
    dot_test(ydot, ybar, xdot, xbar; rtol=1e-10, cs_rtol=1e-13, label="") -> (pass, lhs, rhs, rel)

Forward/reverse consistency of a linearization: with `ydot` the tangent of the
output for the input tangent `xdot` (forward mode) and `xbar` the adjoint of the
input for the output adjoint `ybar` (reverse mode), `<ydot, ybar> = <xdot, xbar>`
to round-off: relative difference `<= rtol`, or (for products that cancel to
much less than the norms) `|lhs - rhs| <= cs_rtol * |ydot| |ybar|`.
Arguments are arrays (or tuples of arrays, paired).
"""
function dot_test(ydot, ybar, xdot, xbar; rtol=1e-10, cs_rtol=1e-13, label="")
    lhs = _dot(ydot, ybar); rhs = _dot(xdot, xbar)
    rel = abs(lhs - rhs) / max(abs(lhs), abs(rhs), 1e-300)
    cs = abs(lhs - rhs) / max(sqrt(_dot(ydot, ydot) * _dot(ybar, ybar)), 1e-300)
    @printf("dot test %s: <ẏ,ȳ> = %.16e  <ẋ,x̄> = %.16e  rel = %.2e  rel to |ẏ||ȳ| = %.2e\n",
            label, lhs, rhs, rel, cs)
    return (pass=rel <= rtol || cs <= cs_rtol, lhs=lhs, rhs=rhs, rel=rel)
end

"Relative difference max|a-b| / max|b| of two arrays (any backends)."
rel_diff(a, b) = (A = Array(a); B = Array(b);
                  maximum(abs.(A .- B); init=0.0) / max(maximum(abs, B; init=0.0), 1e-300))

"""
    compare_backends(pairs; rtol=1e-10, label="") -> (pass, worst)

`pairs` is a collection of `name => (a, b)` (for example a CPU and a GPU
gradient). Each pair must agree to `rel_diff(a, b) <= rtol`; prints a table.
"""
function compare_backends(pairs; rtol=1e-10, label="")
    worst = 0.0; pass = true
    @printf("backend comparison %s (rtol %.1e)\n", label, rtol)
    for (name, (a, b)) in pairs
        r = rel_diff(a, b)
        ok = isfinite(r) && r <= rtol
        pass &= ok; worst = max(worst, r)
        @printf("  %-40s rel = %.3e  max|b| = %.3e  %s\n", name, r,
                maximum(abs, Array(b); init=0.0), ok ? "" : "FAIL")
    end
    return (pass=pass, worst=worst)
end

end # module ADCheck
