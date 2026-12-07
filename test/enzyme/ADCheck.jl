# Gradient checks shared by the AD tests (plan "ad-omega-configs", Phase 0):
#
#   taylor_test   |J(x+εd) - J(x) - ε<g,d>| must fall as ε² (slope fit over
#                 several ε), or sit at the round-off floor of J
#   dot_test      forward/reverse consistency <ẏ, ȳ> = <ẋ, x̄>
#   compare_backends  agreement of two gradients (CPU vs GPU) to a tolerance
#
# include("ADCheck.jl") defines the module `ADCheck`; `using .ADCheck`.
module ADCheck

using Printf

export taylor_test, dot_test, compare_backends, rel_diff

"""
    taylor_test(J, J0, gd; eps=10.0 .^ (-2:-1:-6), slope=2, tol=0.1, floor_rel=1e-13,
                label="") -> NamedTuple

Second-order Taylor test of a gradient. `J(ε)` returns the loss at `x + ε d`,
`J0 = J(0)` and `gd = <∇J(x), d>` the AD directional derivative. The remainder
`r(ε) = |J(ε) - J0 - ε gd|` must fall as `ε^2`: the slope of `log r` against
`log ε` is fitted by least squares over the `ε` whose remainder is above the
round-off floor `floor_rel * max(|J0|, |ε gd|)` (at least 3 points), and must lie
within `slope ± tol`. If fewer than 3 points are above the floor, the test
reports that the remainder is at round-off (`pass = true`, `floor = true`) when
the first-order term `ε gd` still dominates by at least six orders (then the
gradient is exact for that direction to round-off: J is linear along d).

Returns `(pass, slope, floor, eps, rem)` and prints a table.
"""
function taylor_test(J, J0, gd; eps=10.0 .^ (-2:-1:-6), slope=2.0, tol=0.1, floor_rel=1e-13,
                     label="")
    eps = collect(Float64, eps)
    rem = [abs(J(ε) - J0 - ε * gd) for ε in eps]
    floors = [floor_rel * max(abs(J0), abs(ε * gd)) for ε in eps]
    use = [rem[i] > floors[i] && rem[i] > 0 for i in eachindex(eps)]
    @printf("Taylor test %s: J0 = %.15e, <g,d> = %.15e\n", label, J0, gd)
    for i in eachindex(eps)
        @printf("  ε = %.1e  remainder = %.3e  %s\n", eps[i], rem[i], use[i] ? "" : "(round-off)")
    end
    if count(use) < 3
        firstorder = minimum(abs(ε * gd) for ε in eps)
        atfloor = all(rem[i] <= max(floors[i], 1e-6 * abs(eps[i] * gd)) for i in eachindex(eps))
        @printf("  remainder at the round-off floor (linear along d): %s\n", atfloor)
        return (pass=atfloor && firstorder > 0, slope=NaN, floor=true, eps=eps, rem=rem)
    end
    lx = log.(eps[use]); ly = log.(rem[use])
    mx = sum(lx) / length(lx); my = sum(ly) / length(ly)
    s = sum((lx .- mx) .* (ly .- my)) / sum((lx .- mx) .^ 2)
    pass = abs(s - slope) <= tol
    @printf("  fitted slope %.3f (expected %.1f ± %.2f) -> %s\n", s, slope, tol, pass ? "pass" : "FAIL")
    return (pass=pass, slope=s, floor=false, eps=eps, rem=rem)
end

_dot(a, b) = sum(Float64(x) * Float64(y) for (x, y) in zip(Array(a), Array(b)))
_dot(a::Tuple, b::Tuple) = sum(_dot(x, y) for (x, y) in zip(a, b))

"""
    dot_test(ydot, ybar, xdot, xbar; rtol=1e-10, label="") -> (pass, lhs, rhs, rel)

Forward/reverse consistency of a linearization: with `ydot` the tangent of the
output for the input tangent `xdot` (forward mode) and `xbar` the adjoint of the
input for the output adjoint `ybar` (reverse mode), `<ydot, ybar> = <xdot, xbar>`
to round-off. Arguments are arrays (or tuples of arrays, paired).
"""
function dot_test(ydot, ybar, xdot, xbar; rtol=1e-10, label="")
    lhs = _dot(ydot, ybar); rhs = _dot(xdot, xbar)
    rel = abs(lhs - rhs) / max(abs(lhs), abs(rhs), 1e-300)
    @printf("dot test %s: <ẏ,ȳ> = %.16e  <ẋ,x̄> = %.16e  rel = %.2e\n", label, lhs, rhs, rel)
    return (pass=rel <= rtol, lhs=lhs, rhs=rhs, rel=rel)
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
