# Adjoints of the shallow-water Polaris configurations (plan "ad-omega-configs",
# Phase 1): model set-up from a Polaris forward-step directory, the losses and
# controls used for the Milestone-1 tasks, and their gradient checks.
#
# include("ADPolaris.jl") defines the module `ADPolaris` (it includes
# test/enzyme/ADCheck.jl); `using .ADPolaris`. Used by scripts/ad/*.jl and
# test/enzyme/test_Enzyme_polaris_sw.jl. Needs Enzyme and Checkpointing loaded
# (and CUDA for GPU runs) before the include.
module ADPolaris

using Random
using Printf
using Statistics
using Enzyme
using Checkpointing
using UnstructuredOceans
import KernelAbstractions as KA

const UO = UnstructuredOceans

isdefined(@__MODULE__, :ADCheck) ||
    Base.include(@__MODULE__, joinpath(@__DIR__, "..", "..", "test", "enzyme", "ADCheck.jl"))
using .ADCheck

export build, sw_losses, sw_controls, Control, set_control!, control_grad, run_adjoint,
       taylor_control, dot_control, primal_time, shadow_leaves, bitwise_shadows,
       region_mask, host, tracer_control, control_value, direction

host(x) = Array(x)

"""
    build(dir; backend=KA.CPU()) -> model

The model of the Polaris forward step in `dir` (omega.yml and its input files),
as the driver builds it (`ocn_build_model`), with the shallow-water parameters
exposed as controls (`ocn_expose_controls`).
"""
function build(dir::AbstractString; backend=KA.CPU())
    cd(dir) do
        model, _ = ocn_build_model("omega.yml"; backend=backend)
        return ocn_expose_controls(model)
    end
end

# ---------------------------------------------------------------------------
# losses
# ---------------------------------------------------------------------------
"""
    region_mask(model) -> Vector{Float64}

`areaCell` in a box covering about a sixteenth of the domain, zero elsewhere:
planar meshes the cells with x and y in the first quarter of their ranges (the
south-west corner: the western boundary current of the gyre); the sphere the
cells with latitude in [20°, 50°] and longitude in [0°, 60°].
"""
function region_mask(m)
    C = m.Mesh.HorzMesh.PrimaryCells
    area = host(C.areaCell)
    x = host(C.xᶜ); y = host(C.yᶜ); z = host(C.zᶜ)
    if maximum(abs, z) > 0     # sphere (Cartesian cell centres)
        r = sqrt.(x .^ 2 .+ y .^ 2 .+ z .^ 2)
        lat = asind.(z ./ r); lon = mod.(atand.(y, x), 360)
        sel = (20 .<= lat .<= 50) .& (0 .<= lon .<= 60)
    else
        qx = minimum(x) + 0.25 * (maximum(x) - minimum(x))
        qy = minimum(y) + 0.25 * (maximum(y) - minimum(y))
        sel = (x .<= qx) .& (y .<= qy)
    end
    return Float64.(sel) .* area
end

"""
    sw_losses(m0, nsteps; seed=11) -> Vector{Pair{String, AbstractLoss}}

The losses of Phase 1 on the model `m0` (arrays on its backend; the random
weights are drawn on the host with `seed`, so CPU and GPU runs use the same ones):
- `SshSquared`;
- `WeightedSum(u)`: random weights on the final normal velocity;
- `Misfit(ssh)`: squared misfit of the final ssh to a reference run (the same
  configuration from an initial state with h perturbed by 1 % of the ssh range),
  weighted by `areaCell / Σ areaCell`;
- `RegionIntegral(ssh)`: time-integrated area-weighted ssh in a box (`region_mask`).
"""
function sw_losses(m0, nsteps::Int; seed=11)
    rng = MersenneTwister(seed)
    dev(x) = (y = similar(m0.Prog.ssh[end], eltype(x), size(x)); copyto!(y, x); y)
    nE = size(m0.Prog.normalVelocity[end])
    wU = dev(randn(rng, nE))
    area = host(m0.Mesh.HorzMesh.PrimaryCells.areaCell)
    # reference: perturbed initial state run nsteps
    mr = deepcopy(m0)
    ssh0 = host(m0.Prog.ssh[end])
    amp = 0.01 * max(maximum(ssh0) - minimum(ssh0), 1e-3)
    δ = amp .* randn(rng, size(ssh0))
    set_control!(mr, CTL_H, host(m0.Prog.layerThickness[end]) .+ reshape(δ, 1, :))
    for _ in 1:nsteps
        ocn_step!(mr)
    end
    ref = copy(mr.Prog.ssh[end])
    dt = host(m0.dt)[1]
    return ["SshSquared" => SshSquared(),
            "WeightedSum(u)" => WeightedSum(:normalVelocity, wU),
            "Misfit(ssh)" => Misfit(:ssh, ref, dev(area ./ sum(area))),
            "RegionIntegral(ssh)" => TimeIntegrated(WeightedSum(:ssh, dev(region_mask(m0) .* dt ./ sum(area))))]
end

# ---------------------------------------------------------------------------
# controls
# ---------------------------------------------------------------------------
"""
    Control(name, kind, key)

`kind` = `:h` (initial layer thickness, every time level, with the ssh moved by
the same column change, so the initial state stays consistent), `:u` (initial
normal velocity, every time level), `:tracer` (initial tracer `l`, every time
level, `key = Symbol("tracer", l)`; see [`tracer_control`](@ref)) or `:param`
(`key` in `ocn_controls(model)`: `viscDel2`, `viscDel4`, `windStress`,
`manufactured`).
"""
struct Control
    name::String
    kind::Symbol
    key::Symbol
end
const CTL_H = Control("initial h", :h, :h)
const CTL_U = Control("initial u", :u, :u)

"The initial tracer `l` (index in `Prog.tracers`) as a control, named `name`."
tracer_control(l::Integer, name=string("initial tracer ", l)) =
    Control(String(name), :tracer, Symbol("tracer", l))
_trindex(c::Control) = parse(Int, String(c.key)[7:end])

"The controls of `m`: initial h and u, and every exposed parameter."
sw_controls(m) = [CTL_H, CTL_U,
                  [Control(String(k), :param, k) for k in keys(ocn_controls(m))]...]

"The control's current value on the host"
function control_value(m, c::Control)
    c.kind === :h && return host(m.Prog.layerThickness[end])
    c.kind === :u && return host(m.Prog.normalVelocity[end])
    c.kind === :tracer && return host(m.Prog.tracers[end])[_trindex(c), :, :]
    return host(getfield(ocn_controls(m), c.key))
end

"Set the control of model `m` to the host array `x` (in place)."
function set_control!(m, c::Control, x)
    if c.kind === :h
        dh = vec(sum(x .- host(m.Prog.layerThickness[end]); dims=1))
        for l in eachindex(m.Prog.layerThickness)
            copyto!(m.Prog.layerThickness[l], x)
            copyto!(m.Prog.ssh[l], host(m.Prog.ssh[l]) .+ dh)
        end
    elseif c.kind === :u
        foreach(u -> copyto!(u, x), m.Prog.normalVelocity)
    elseif c.kind === :tracer
        l = _trindex(c)
        for t in m.Prog.tracers
            a = host(t); a[l, :, :] .= x; copyto!(t, a)
        end
    else
        copyto!(getfield(ocn_controls(m), c.key), x)
    end
    return m
end

"The gradient of the control from the shadow `dm`, on the host"
function control_grad(dm, c::Control)
    if c.kind === :h
        g = sum(host.(dm.Prog.layerThickness))
        return g .+ reshape(sum(host.(dm.Prog.ssh)), 1, :)
    elseif c.kind === :u
        return sum(host.(dm.Prog.normalVelocity))
    elseif c.kind === :tracer
        return sum(host(t)[_trindex(c), :, :] for t in dm.Prog.tracers)
    end
    return host(getfield(ocn_controls(dm), c.key))
end

"""
    direction(rng, m, c) -> host array

A random direction for the control `c`: Gaussian, scaled per entry to the
control (initial h: to the ssh range, at least 1e-4 of the mean thickness (a
fluid at rest); initial u: to max|u|, or 0.01 m/s for a
fluid at rest; a parameter: 50-150 % of its value (same sign), or for a zero
viscosity
1e-2 min(dcEdge)²/dt (ν₂; stable up to about 1/8) — a viscosity the run
resolves).
"""
function direction(rng, m, c::Control)
    x = control_value(m, c)
    if c.kind === :h
        ssh = host(m.Prog.ssh[end])
        return max(maximum(ssh) - minimum(ssh), 1e-4 * mean(x)) .* randn(rng, size(x))
    elseif c.kind === :u
        return max(maximum(abs, x), 0.01) .* randn(rng, size(x))
    elseif c.kind === :tracer
        return max(maximum(x) - minimum(x), 1e-3 * maximum(abs, x), 1e-12) .* randn(rng, size(x))
    end
    # increase each entry by 50-150 % of itself per unit ε: a viscosity stays positive
    any(!iszero, x) && return (0.5 .+ rand(rng, size(x))) .* x
    dc = minimum(host(m.Mesh.HorzMesh.Edges.dcEdge)); dt = host(m.dt)[1]
    return 1e-2 * dc^2 / dt .* abs.(randn(rng, size(x)))   # ν ≥ 0: no anti-diffusion
end

# ---------------------------------------------------------------------------
# adjoint, Taylor and dot tests
# ---------------------------------------------------------------------------
"""
    run_adjoint(m0, nsteps, loss; nsnaps=4, checkpointing=true) -> (J, dm, seconds)

Reverse-mode gradient of `loss` after `nsteps` steps from a copy of `m0`."""
function run_adjoint(m0, nsteps, loss; nsnaps=4, checkpointing=true, snapshot=:state)
    m = deepcopy(m0); dm = ocn_init_shadows(m)
    t = time()
    J = ocn_run_loop_checkpointed!(m, dm, nsteps; loss=loss, nsnaps=nsnaps,
                                   checkpointing=checkpointing, snapshot=snapshot)
    _sync(m)
    return J, dm, time() - t
end

_sync(m) = KA.synchronize(KA.get_backend(m.Prog.ssh[end]))

"Seconds of `nsteps` forward steps (the primal), and the loss value"
function primal_time(m0, nsteps, loss)
    m = deepcopy(m0)
    _sync(m)
    t = time()
    J = ocn_loss_value(m, nsteps; loss=loss)
    return time() - t, J
end

"""
    taylor_control(m0, dm, c, nsteps, loss, rng; label, eps) -> NamedTuple

ADCheck.taylor_test of the gradient in `dm` along a random direction of `c`. A
parameter's direction is relative to its value, and a short run resolves a
viscosity change only weakly, so parameters start at ε = 1 (J is smooth in
them), the initial state at ε = 1e-3."""
function taylor_control(m0, dm, c, nsteps, loss, rng; label="",
                        eps=c.kind === :param ?
                            (1.0, 3e-1, 1e-1, 3e-2, 1e-2, 3e-3, 1e-3, 3e-4, 1e-4, 3e-5, 1e-5, 3e-6, 1e-6) :
                            (1e-3, 3e-4, 1e-4, 3e-5, 1e-5, 3e-6, 1e-6, 3e-7, 1e-7),
                        d=direction(rng, m0, c),
                        Jfun=(m -> ocn_loss_value(m, nsteps; loss=loss)))
    # `d`: the direction (host array of the control's shape); `Jfun(model)`: the
    # loss of a perturbed model, a number or `(J, switched::Bool)` (a switch log,
    # see ADCheck.taylor_test)
    x0 = control_value(m0, c)
    gd = sum(control_grad(dm, c) .* d)
    J(ε) = Jfun(set_control!(deepcopy(m0), c, x0 .+ ε .* d))
    # six tiny steps measure the round-off of J (erratic: one sample can be 10x low)
    J0 = J(0.0)
    r = taylor_test(J, J0, gd; eps=eps, label="$label, d/d $(c.name)",
                    noise_eps=(1e-10, 7e-11, 5e-11, 3e-11, 2e-11, 1e-11))
    r.status === :fail || (flush(stdout); return r)
    # Fallback for weakly sensitive losses (|ε gd| only ~7 digits above the
    # round-off of J, which the tiny steps can underestimate): central
    # differences cancel the ε² term, so their error falls as ε² down to the
    # noise (then grow as noise / ε). Pass if they agree with gd to 1e-6, or if
    # two consecutive ε show the ε² fall (slope 2 ± 0.3: the gradient error is
    # then below the smaller of the two) and the best agreement is 1e-4 or better,
    # or if at some ε they agree to within twice the round-off bound σJ / (ε |gd|)
    # and to 1e-3 (a loss that barely resolves the control: a weak pass).
    ce = c.kind === :param ? (0.3, 0.1, 0.03, 0.01, 0.003) : eps[1:min(5, length(eps))]
    Jn(ε) = first(J(ε))
    rel = [abs((Jn(ε) - Jn(-ε)) / (2ε) - gd) / abs(gd) for ε in ce]
    @printf("  central differences (%s, d/d %s):\n", label, c.name)
    for (ε, q) in zip(ce, rel)
        @printf("    ε = %.1e  |cd - gd| / |gd| = %.2e\n", ε, q)
    end
    sl = [log(rel[i] / rel[i+1]) / log(ce[i] / ce[i+1]) for i in 1:length(ce)-1]
    # round-off of J: the largest remainder at the four smallest Taylor steps,
    # where C ε² is negligible and a gradient error e adds only e ε |gd|; the
    # central difference at ε then carries an error up to σJ / (ε |gd|)
    σJ = maximum(r.rem[max(1, end - 3):end])
    bound = [σJ / (ε * abs(gd)) for ε in ce]
    atnoise = any(i -> rel[i] <= max(2 * bound[i], 1e-6) && rel[i] <= 1e-3, eachindex(ce))
    ok = minimum(rel) <= 1e-6 || (any(s -> abs(s - 2) <= 0.3, sl) && minimum(rel) <= 1e-4) || atnoise
    @printf("  -> central differences %s: best agreement %.1e, slopes %s, noise bounds %s (σJ %.1e)\n",
            ok ? "pass" : "FAIL", minimum(rel), join([@sprintf("%.2f", s) for s in sl], " "),
            join([@sprintf("%.1e", b) for b in bound], " "), σJ)
    flush(stdout)
    return merge(r, (pass=ok, status=ok ? :central : :fail))
end

"""
    dot_control(m0, c, nsteps, gS, gU, wS, wU, rng; label) -> (rS, rU)

Forward/reverse dot tests: tangent of the final ssh and u along a random seed of
`c` (forward mode, `ocn_run_loop_fwd!`) against the gradients `gS`, `gU` (on the
host, from `control_grad`) of `WeightedSum(:ssh, wS)` and
`WeightedSum(:normalVelocity, wU)`."""
function dot_control(m0, c::Control, nsteps, gS, gU, wS, wU, rng; label="")
    m = deepcopy(m0); dm = ocn_init_shadows(m)
    d = direction(rng, m0, c)
    if c.kind === :h
        foreach(h -> copyto!(h, d), dm.Prog.layerThickness)
        foreach(s -> copyto!(s, vec(sum(d; dims=1))), dm.Prog.ssh)
    elseif c.kind === :u
        foreach(u -> copyto!(u, d), dm.Prog.normalVelocity)
    else
        copyto!(getfield(ocn_controls(dm), c.key), d)
    end
    t = time()
    ocn_run_loop_fwd!(m, dm, nsteps)
    _sync(m)
    tf = time() - t
    rS = dot_test(host(dm.Prog.ssh[end]), host(wS), d, gS; label="$label, ssh, d/d $(c.name)")
    rU = dot_test(host(dm.Prog.normalVelocity[end]), host(wU), d, gU;
                  label="$label, u, d/d $(c.name)")
    return rS, rU, tf
end

# every numeric array below `x` with its path (for the bitwise comparison)
function shadow_leaves!(out, x, path)
    if x isa AbstractArray{<:Number}
        push!(out, (path, x))
    elseif x isa NamedTuple || x isa Tuple
        for k in keys(x)
            shadow_leaves!(out, x[k], (path..., k))
        end
    elseif x === nothing || x isa Number || x isa Symbol || x isa Function || x isa Type ||
           x isa UO.MPASMesh.Mesh
    elseif x isa AbstractArray
        for i in eachindex(x)
            shadow_leaves!(out, x[i], (path..., i))
        end
    elseif isstructtype(typeof(x))
        for f in fieldnames(typeof(x))
            shadow_leaves!(out, getfield(x, f), (path..., f))
        end
    end
    return out
end
shadow_leaves(x) = shadow_leaves!(Any[], x, ())

"""
    bitwise_shadows(dA, dB) -> (differing paths, worst relative difference, nonzero count)

Compare every float array of two shadows bitwise."""
function bitwise_shadows(dA, dB)
    lA = shadow_leaves(dA); lB = shadow_leaves(dB)
    @assert length(lA) == length(lB)
    bad = String[]; worst = 0.0; nnz = 0
    for ((p, a), (_, b)) in zip(lA, lB)
        eltype(a) <: AbstractFloat || continue
        A = host(a); B = host(b)
        any(!iszero, A) && (nnz += 1)
        isequal(A, B) && continue
        push!(bad, join(string.(p), "."))
        worst = max(worst, maximum(abs.(A .- B)) / max(maximum(abs, B), floatmin()))
    end
    return bad, worst, nnz
end

end # module ADPolaris
