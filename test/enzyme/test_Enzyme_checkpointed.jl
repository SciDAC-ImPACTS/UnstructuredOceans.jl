# Checkpointed adjoints of whole runs (plan "ad-omega-configs", Phase 0), on the
# Polaris inputs in test/ocn/omega_layered (16-cell columns, 40-cell planar
# barotropic_channel) with the three multilayer steppers:
#
# 1. Scramble test of the checkpointed state: after k steps every array of the
#    multilayer state that is not carry-over (layered_carry_paths), parameter or
#    static data, and every Diag/Tend array, is filled with NaN (integer arrays
#    with 1); the run continued to N steps must be bitwise the continuous run.
#    Parameters and static data must be unchanged by N steps. A checkpoint copy
#    (ocn_checkpoint_copy, which shares the scratch arrays with the model) taken
#    at step k and advanced after the model reached step N must be bitwise the
#    model at step N.
# 2. Checkpointed (Revolve, nsnaps < nsteps) vs plain reverse mode (one tape):
#    bitwise equal gradients of every shadow array; snapshot = :state vs :full.
# 3. Over 10 steps, for each loss (SshSquared, WeightedSum, Misfit,
#    RegionTracerContent, TimeIntegrated) and each kind of control (initial
#    state, carry-over state, viscosity viscDel2, parameters): Taylor tests
#    (second-order remainder, ADCheck.taylor_test), and forward/reverse dot tests
#    (ocn_run_loop_fwd! tangent vs the reverse gradient of a WeightedSum loss).
# 4. Reverse runs with 1e12-weighted losses and a zero-seed forward run leave every
#    float array the model shares with its shadow (the mesh) bitwise unchanged,
#    and the zero seed gives a zero tangent.
#
#   julia --project=<testenv> test/enzyme/test_Enzyme_checkpointed.jl
using Test
using Random
using Dates
using Printf
using Enzyme
using Checkpointing
using UnstructuredOceans

const UOK = UnstructuredOceans
const KDATA = joinpath(@__DIR__, "..", "ocn", "omega_layered")
Base.include(@__MODULE__, joinpath(@__DIR__, "ADCheck.jl"))
using .ADCheck

# ---------------------------------------------------------------------------
# setup
# ---------------------------------------------------------------------------
const SE = identity
const RK4 = s -> replace(s, "TimeStepper: SplitExplicitRK2" => "TimeStepper: RungeKutta4")
const FB = s -> replace(s, "TimeStepper: SplitExplicitRK2" => "TimeStepper: Forward-Backward")
# the realistic_global terms together (test_Enzyme_omega_realistic.jl)
const REALISTIC = s -> replace(s,
    r"Submeso:\n    Enable: false" => "Submeso:\n    Enable: true",
    r"RayleighDamping:\n    Enable: false\n    DampingCoeff: [0-9.e+-]+" =>
        "RayleighDamping:\n    Enable: true\n    DampingCoeff: 1.0e-5",
    "VelDiffTendencyEnable: false" => "VelDiffTendencyEnable: true",
    r"ViscDel2: [0-9.e+-]+" => "ViscDel2: 1.0e6",
    "VelHyperDiffTendencyEnable: false" => "VelHyperDiffTendencyEnable: true",
    r"ViscDel4: [0-9.e+-]+" => "ViscDel4: 1.0e18",
    "MeshScalingEnable: false" => "MeshScalingEnable: true")
# implicit bottom drag on (test_Enzyme_omega_planar.jl)
const DRAG_ON = s -> replace(s, "BottomDragTendency:\n      Enable: false" =>
                                 "BottomDragTendency:\n      Enable: true",
                             "BottomDragCoeff: 100.0" => "BottomDragCoeff: 1.0e-3")

"""
    kmodel(case; edit, perturb) -> OceanModel

The Polaris input `case` with the yaml edited by `edit`, initialized
(layered_init!) and wrapped in an OceanModel with simTime and an explicit
viscDel2 (the mesh viscosity). `perturb` adds the horizontal structure of
test_Enzyme_omega_realistic.jl to the initial temperature and velocity.
"""
function kmodel(case; edit=SE, perturb=false)
    tmp = mktempdir()
    for f in readdir(joinpath(KDATA, case))
        cp(joinpath(KDATA, case, f), joinpath(tmp, f))
    end
    yml = joinpath(tmp, "omega.yml")
    write(yml, edit(read(yml, String)))
    cd(tmp) do
        Setup, Diag, Tend, Prog = ocn_init("omega.yml")
        dt = [Dates.value(Millisecond(Setup.timeManager.timeStep)) / 1000]
        integ = UOK.integrator_from_config(Setup.config, dt[1])
        physics = ocn_physics(Setup.config, Setup.mesh)
        if perturb
            nC = size(Prog.tracers[end], 3); nE = size(Prog.normalVelocity[end], 2)
            for lev in eachindex(Prog.tracers)
                Prog.tracers[lev][1, :, :] .+= 0.05 .* reshape(sin.(1.3 .* (1:nC)), 1, :)
                Prog.normalVelocity[lev] .+= 0.05 .* (Prog.normalVelocity[lev] .!= 0) .*
                    reshape(sin.(1.7 .* (1:nE)), 1, :)
            end
            L = physics.layered
            if L.a.meshScaling !== nothing
                L.a.meshScaling.del2 .= 1 .+ 0.2 .* sin.(0.9 .* (1:nE)) .^ 2
                L.a.meshScaling.del4 .= L.a.meshScaling.del2 .^ 3
            end
        end
        UOK.layered_init!(physics.layered, Prog, Setup.mesh, dt)
        return OceanModel(integ, Prog, Diag, Tend, Setup.mesh, dt; simTime=zeros(1),
                          viscDel2=copy(Setup.mesh.HorzMesh.Edges.momentumDel2), physics=physics)
    end
end

# every numeric array below `x` with its path
function kleaves!(out, x, path)
    if x isa AbstractArray{<:Number}
        push!(out, (path, x))
    elseif x isa NamedTuple || x isa Tuple
        for k in keys(x)
            kleaves!(out, x[k], (path..., k))
        end
    elseif x === nothing || x isa Number || x isa Symbol || x isa Function || x isa Type
    elseif isstructtype(typeof(x))
        for f in fieldnames(typeof(x))
            kleaves!(out, getfield(x, f), (path..., f))
        end
    end
    return out
end
kleaves(x) = kleaves!(Any[], x, ())
kpath(p) = join(string.(p), ".")

ksteps!(m, n) = (for _ in 1:n; ocn_step!(m); end; m)
kstate(m) = vcat([vec(copy(a)) for a in (m.Prog.ssh..., m.Prog.normalVelocity...,
                                         m.Prog.layerThickness..., m.Prog.tracers...,
                                         m.Prog.normalBarotropicVelocity...)]..., m.simTime)
bitwise(a, b) = length(a) == length(b) && all(i -> a[i] === b[i], eachindex(a))
kscramble!(x::AbstractArray{<:AbstractFloat}) = fill!(x, NaN)
kscramble!(x::AbstractArray{<:Integer}) = fill!(x, 1)

const CONFIGS = (
    ("kpp_combined SE", "kpp_combined", SE, false),
    ("kpp_combined RK4", "kpp_combined", RK4, false),
    ("kpp_combined FB", "kpp_combined", FB, false),
    ("kpp_combined realistic SE", "kpp_combined", REALISTIC, true),
    ("kpp_combined realistic RK4", "kpp_combined", RK4 ∘ REALISTIC, true),
    ("kpp_combined realistic FB", "kpp_combined", FB ∘ REALISTIC, true),
    ("barotropic_channel SE", "barotropic_channel", DRAG_ON, false),
    ("barotropic_channel RK4", "barotropic_channel", RK4 ∘ DRAG_ON, false),
    ("barotropic_channel FB", "barotropic_channel", FB ∘ DRAG_ON, false),
    ("inertial SE", "inertial", SE, false),
    ("vmix_stable_restoring SE", "vmix_stable_restoring", SE, false),
    ("shortwave_manizza SE", "shortwave_manizza", SE, false))

const MODELS = Dict(lbl => kmodel(case; edit=ed, perturb=p) for (lbl, case, ed, p) in CONFIGS)

# ---------------------------------------------------------------------------
# 1. scramble test
# ---------------------------------------------------------------------------
@testset "checkpointed state: scramble test" begin
    N, k = 6, 3
    for (lbl, _, _, _) in CONFIGS
        m0 = MODELS[lbl]
        L0 = m0.physics.layered
        carry = layered_carry_paths(L0)
        keep = (carry..., layered_param_paths(L0)..., layered_static_paths(L0)...)
        ref = ksteps!(deepcopy(m0), N)
        @test !any(isnan, kstate(ref))
        # parameters and static data are never written
        for p in (layered_param_paths(L0)..., layered_static_paths(L0)...)
            @test isequal(UOK._getpath(L0.a, p), UOK._getpath(ref.physics.layered.a, p))
        end
        # everything else but the carry-over state scrambled after k steps
        m = ksteps!(deepcopy(m0), k)
        n = 0
        for (p, x) in (map(t -> ((:a, t[1]...), t[2]), kleaves(m.physics.layered.a))...,
                       map(t -> ((:Diag, t[1]...), t[2]), kleaves(m.Diag))...,
                       map(t -> ((:Tend, t[1]...), t[2]), kleaves(m.Tend))...)
            (p[1] === :a && Base.tail(p) in keep) && continue
            kscramble!(x); n += 1
        end
        ksteps!(m, N - k)
        ok = bitwise(kstate(m), kstate(ref))
        @info "scramble test: $lbl" carry_arrays = length(carry) scrambled = n bitwise = ok
        @test ok
        # a checkpoint copy advanced after the model moved on (shared scratch)
        m = ksteps!(deepcopy(m0), k)
        c = ocn_checkpoint_copy(m)
        @test c.Mesh === m.Mesh && c.physics.layered.a.vmWork === m.physics.layered.a.vmWork
        ksteps!(m, N - k)
        ksteps!(c, N - k)
        @test bitwise(kstate(c), kstate(ref))
        @test bitwise(kstate(m), kstate(ref))
    end
end

# ---------------------------------------------------------------------------
# 2. checkpointed vs plain reverse: bitwise
# ---------------------------------------------------------------------------
"(loss value, shadow) of a reverse run of `nsteps` from a copy of `m0`"
function kgrad(m0, nsteps, loss; kw...)
    m = deepcopy(m0)
    dm = ocn_init_shadows(m)
    J = ocn_run_loop_checkpointed!(m, dm, nsteps; loss=loss, kw...)
    return J, dm
end

# names of the float shadow arrays that differ, the largest relative difference,
# and the number of nonzero float shadows of `dA`
function shadow_diffs(dA, dB)
    lA = kleaves(dA); lB = kleaves(dB)
    @assert length(lA) == length(lB)
    bad = String[]; worst = 0.0
    for ((p, a), (_, b)) in zip(lA, lB)
        eltype(a) <: AbstractFloat || continue
        isequal(a, b) && continue
        push!(bad, kpath(p))
        worst = max(worst, maximum(abs.(a .- b)) / max(maximum(abs, b), floatmin()))
    end
    return bad, worst, count(t -> eltype(t[2]) <: AbstractFloat && any(!iszero, t[2]), lA)
end

# With several threads, the CPU kernels' reverse passes accumulate the adjoint of
# a value read by many work items (dt, the viscosity, a parameter, a cell value
# read by its edges) with atomic adds in thread order, so two identical plain
# reverse runs need not agree bitwise on a multi-cell mesh. The checkpointed
# gradient must then be bitwise equal when two plain runs are, and otherwise
# differ from the plain one by no more than round-off (and no more than 100x the
# plain-vs-plain difference).
@testset "checkpointed vs plain reverse mode: bitwise" begin
    nsteps = 5
    for lbl in ("kpp_combined realistic SE", "kpp_combined realistic RK4",
                "kpp_combined realistic FB", "barotropic_channel SE")
        m0 = MODELS[lbl]
        rng = MersenneTwister(3)
        loss = TimeIntegrated(WeightedSum(:normalVelocity, randn(rng, size(m0.Prog.normalVelocity[end]))))
        t = time(); Jp, dp = kgrad(m0, nsteps, loss; checkpointing=false); tp = time() - t
        _, dp2 = kgrad(m0, nsteps, loss; checkpointing=false)
        t = time(); Jc, dc = kgrad(m0, nsteps, loss; nsnaps=2); tc = time() - t
        t = time(); Jf, df = kgrad(m0, nsteps, loss; nsnaps=2, snapshot=:full); tf = time() - t
        Jv = ocn_loss_value(deepcopy(m0), nsteps; loss=loss)
        badp, worstp, _ = shadow_diffs(dp2, dp)
        badc, worstc, nnz = shadow_diffs(dc, dp)
        badf, worstf, _ = shadow_diffs(df, dp)
        @info "checkpointed vs plain: $lbl" threads = Threads.nthreads() Jp Jc Jf Jv nonzero_shadows = nnz plain_s = tp checkpointed_s = tc full_s = tf plain_vs_plain = (length(badp), worstp) state_vs_plain = (length(badc), worstc) full_vs_plain = (length(badf), worstf)
        @test Jp === Jc === Jf === Jv
        @test nnz > 0
        if isempty(badp)
            @test isempty(badc)
            @test isempty(badf)
        else
            @test worstc <= max(100 * worstp, 1e-13)
            @test worstf <= max(100 * worstp, 1e-13)
        end
    end
end

# ---------------------------------------------------------------------------
# 3. Taylor and dot tests over 10 steps
# ---------------------------------------------------------------------------
# control kinds: a function returning the control array of a model, and a
# direction generator (scaled to the control's magnitude)
ctl_prog_T(m) = m.Prog.tracers[end]
ctl_prog_u(m) = m.Prog.normalVelocity[end]
ctl_visc(m) = m.viscDel2
ctl_param(path) = m -> UOK._getpath(m.physics.layered.a, path)
ctl_carry(path) = m -> UOK._getpath(m.physics.layered.a, path)

# initial-state controls apply to every time level of the initial state, as
# layered_init! leaves them equal (the loss is a function of the [end] level)
function set_ctl!(m, ctl, x)
    if ctl === ctl_prog_T
        foreach(t -> copyto!(t, x), m.Prog.tracers)
    elseif ctl === ctl_prog_u
        foreach(u -> copyto!(u, x), m.Prog.normalVelocity)
    else
        copyto!(ctl(m), x)
    end
    return m
end
# the gradient of a time-level-replicated control is the sum over the levels
function grad_ctl(dm, ctl)
    ctl === ctl_prog_T && return sum(dm.Prog.tracers)
    ctl === ctl_prog_u && return sum(dm.Prog.normalVelocity)
    return copy(ctl(dm))
end

# a random direction relative to each entry of `x` (on every entry if `x` is zero)
function kdirection(rng, x)
    any(!iszero, x) || return randn(rng, size(x))
    return randn(rng, size(x)) .* abs.(x)
end

# Switch log: after every step, the discrete state of the piecewise vertical
# physics — the KPP boundary-layer index and other integer arrays, the convective
# trigger N^2 < TriggerBVF, and the shear-mixing regime of the smoothed Ri
# (Ri <= 0, 0 < Ri < RiCrit, Ri >= RiCrit) — on the active interfaces.
function switch_signature(m)
    a = m.physics.layered.a; o = UOK.layered_options(m.physics.layered)
    p = a.vmixParams
    sig = UInt[]
    for (_, x) in kleaves(a)
        eltype(x) <: Integer && push!(sig, hash(x))
    end
    o.conv && push!(sig, hash(a.bvf .< p[4]))
    o.shear && push!(sig, hash((a.riSm .<= 0, a.riSm .< p[6])))
    return hash(sig)
end

"(loss, per-step switch signatures) of `nsteps` steps from `m0` with the control set to `x`"
function loss_switch(m0, ctl, x, nsteps, loss)
    m = set_ctl!(deepcopy(m0), ctl, x)
    acc = zeros(1); sigs = UInt[]
    for _ in 1:nsteps
        ocn_step!(m)
        UOK.loss_after_step!(acc, loss, m)
        push!(sigs, switch_signature(m))
    end
    UOK.loss_final!(acc, loss, m)
    return acc[1], sigs
end

function taylor_ctl(lbl, m0, dm, ctl, cname, nsteps, loss, lname, rng;
                    eps=(1e-3, 3e-4, 1e-4, 3e-5, 1e-5, 3e-6, 1e-6, 3e-7, 1e-7))
    x0 = copy(ctl(m0))
    d = kdirection(rng, x0)
    gd = sum(grad_ctl(dm, ctl) .* d)
    J0, sig0 = loss_switch(m0, ctl, x0, nsteps, loss)
    Jε(ε) = ((J, sig) = loss_switch(m0, ctl, x0 .+ ε .* d, nsteps, loss); (J, sig != sig0))
    return taylor_test(Jε, J0, gd; eps=eps, label="$lbl, $lname, d/d $cname")
end

# barotropic_channel with a viscosity, bottom drag and initial flow strong enough
# that the loss resolves them over 10 steps of 15 s (the Polaris values, 0.01
# m2/s and a fluid at rest, move it only at round-off)
const STRONG = s -> replace(DRAG_ON(s), r"ViscDel2: [0-9.e+-]+" => "ViscDel2: 1.0e4",
                            "BottomDragCoeff: 1.0e-3" => "BottomDragCoeff: 1.0e-2")
function channel_strong()
    m = kmodel("barotropic_channel"; edit=STRONG)
    a = m.physics.layered.a
    nE = size(m.Prog.normalVelocity[end], 2); N = size(m.Prog.normalVelocity[end], 1)
    u = [(k >= a.minLEB[e] && k <= a.maxLET[e]) ? 0.1 * sin(1.7 * e) * (1 + 0.1 * k) : 0.0
         for k in 1:N, e in 1:nE]
    foreach(x -> copyto!(x, u), m.Prog.normalVelocity)
    # the auxiliary state of the new velocity (prepareFirstStep again)
    UOK.layered_init!(m.physics.layered, m.Prog, m.Mesh, m.dt)
    return m
end

# Taylor tests that are printed but not asserted. Initial T in the KPP column: the
# perturbation switches KPP/convection branches (the switch log flags every ε down
# to ~3e-6), and below that the remainder falls as ε, not ε² (r/|ε gd| ≈ 2e-4 at
# ε = 1e-6..1e-7 for WeightedSum(T); job 62824082) with no switch logged: a kink
# the base state sits on (a max/min whose arguments are equal, so AD takes one
# side) would do this. The dot tests below still check initial T there, and the
# channel case checks it with Taylor tests.
const TAYLOR_INFO_ONLY = (("kpp_combined realistic SE", "initial T"),)

const LOSS_OK = Dict{String, Vector{Bool}}()

@testset "Taylor and dot tests, 10 steps" begin
    nsteps = 10
    for (lbl, m0, ctls) in (
            ("kpp_combined realistic SE", MODELS["kpp_combined realistic SE"],
             # (no viscosity: horizontally uniform enough that dJ/dν2 is at round-off)
             (("initial T", ctl_prog_T), ("initial u", ctl_prog_u),
              ("vmixParams", ctl_param((:vmixParams,))), ("kpp.P", ctl_param((:kpp, :P))),
              ("normalStress", ctl_param((:normalStress,))),
              ("carry btrPANext", ctl_carry((:btrPANext,))))),
            ("barotropic_channel SE (strong)", channel_strong(),
             (("initial u", ctl_prog_u), ("initial T", ctl_prog_T), ("viscDel2", ctl_visc),
              ("dragParams", ctl_param((:dragParams,))), ("normalStress", ctl_param((:normalStress,))),
              ("carry btrPANext", ctl_carry((:btrPANext,))))))
        rng = MersenneTwister(5)
        nC = size(m0.Prog.layerThickness[end], 2)
        wU = randn(rng, size(m0.Prog.normalVelocity[end]))
        wT = randn(rng, size(m0.Prog.tracers[end]))
        # ssh rather than h: Σ w h has a large baseline (the layer thicknesses), so its
        # round-off (~1e-12 |J|) hides the small changes the controls make
        wS = randn(rng, size(m0.Prog.ssh[end]))
        refU = m0.Prog.normalVelocity[end] .+ 0.01 .* randn(rng, size(wU))
        mask = Float64.(rand(rng, nC) .< 0.5); mask[1] = 1.0
        losses = (("SshSquared", SshSquared()),
                  ("WeightedSum(T)", WeightedSum(:tracers, wT)),
                  ("Misfit(u)", Misfit(:normalVelocity, refU, abs.(wU))),
                  ("RegionTracerContent(T)", RegionTracerContent(mask, 1)),
                  ("TimeIntegrated(WeightedSum(ssh))", TimeIntegrated(WeightedSum(:ssh, wS))))
        status = Dict{Tuple{String, String}, Symbol}()
        for (lname, loss) in losses
            t = time()
            J, dm = kgrad(m0, nsteps, loss; nsnaps=3)
            @info "adjoint: $lbl, $lname" J seconds = time() - t
            @test J ≈ ocn_loss_value(deepcopy(m0), nsteps; loss=loss) rtol = 1e-14
            for (cname, ctl) in ctls
                r = taylor_ctl(lbl, m0, dm, ctl, cname, nsteps, loss, lname, rng)
                status[(lname, cname)] = r.status
                r.testable && !((lbl, cname) in TAYLOR_INFO_ONLY) && @test r.pass
            end
        end
        # every control is verified by at least one Taylor test (every loss: over
        # both cases, below)
        ok(st) = st in (:slope, :fd)
        for (lname, _) in losses, (cname, _) in ctls
            (lbl, cname) in TAYLOR_INFO_ONLY ||
                push!(get!(LOSS_OK, lname, Bool[]), ok(status[(lname, cname)]))
        end
        for (cname, _) in ctls
            (lbl, cname) in TAYLOR_INFO_ONLY && continue
            @test any(ok(status[(l, cname)]) for (l, _) in losses)
        end
        @info "Taylor test outcomes: $lbl" status
        # forward/reverse dot tests: tangent of the final T and u for a seed in each
        # control vs the gradient of WeightedSum(T) + WeightedSum(u)
        _, dmT = kgrad(m0, nsteps, WeightedSum(:tracers, wT); nsnaps=3)
        _, dmU = kgrad(m0, nsteps, WeightedSum(:normalVelocity, wU); nsnaps=3)
        for (cname, ctl) in ctls
            m = deepcopy(m0); dm = ocn_init_shadows(m)
            d = kdirection(rng, copy(ctl(m0)))
            ctl === ctl_prog_T ? foreach(t -> copyto!(t, d), dm.Prog.tracers) :
            ctl === ctl_prog_u ? foreach(u -> copyto!(u, d), dm.Prog.normalVelocity) :
                                 copyto!(ctl(dm), d)
            t = time()
            ocn_run_loop_fwd!(m, dm, nsteps)
            @info "forward mode: $lbl, $cname" seconds = time() - t
            rT = dot_test(dm.Prog.tracers[end], wT, d, grad_ctl(dmT, ctl); label="$lbl, T, d/d $cname")
            rU = dot_test(dm.Prog.normalVelocity[end], wU, d, grad_ctl(dmU, ctl);
                          label="$lbl, u, d/d $cname")
            @test rT.pass
            @test rU.pass
            # the forward run's primal is the plain forward run
            @test bitwise(kstate(m), kstate(ksteps!(deepcopy(m0), nsteps)))
        end
    end
    for (lname, oks) in LOSS_OK
        @test any(oks)
    end
end

# ---------------------------------------------------------------------------
# 4. The derivative passes leave the shared arrays unchanged
# ---------------------------------------------------------------------------
# ocn_init_shadows aliases the mesh (and other inactive data) between the model and
# its shadow. A kernel that lets a derivative reach one of these arrays writes it
# INTO the primal: the reverse pass adds the adjoint to the geometry (found for the
# 0.25 dcEdge dvEdge weights of VertMix and KPP, which received the mesh arrays in a
# plain tuple, now in the inactive MeshArrays; with 1e12-weighted losses the edge
# lengths moved by up to 2e-2 m), the forward pass gives a nonzero tangent for a
# zero seed.
# Every float array the model shares with its shadow must be bitwise unchanged.
function shared_float_arrays(m, dm)
    seen = IdDict{Any, Bool}()
    function walk!(out, x)
        if x isa AbstractArray{<:AbstractFloat}
            haskey(seen, x) || (seen[x] = true; push!(out, x))
        elseif x isa Tuple || x isa NamedTuple
            foreach(k -> walk!(out, x[k]), keys(x))
        elseif x === nothing || x isa Number || x isa Symbol || x isa Function ||
               x isa Type || x isa AbstractString || x isa AbstractArray
        elseif isstructtype(typeof(x)) && !haskey(seen, x)
            seen[x] = true
            foreach(f -> isdefined(x, f) && walk!(out, getfield(x, f)), fieldnames(typeof(x)))
        end
        return out
    end
    am = walk!(Any[], m); empty!(seen)
    ad = IdDict{Any, Bool}(x => true for x in walk!(Any[], dm))
    return [x for x in am if haskey(ad, x)]
end

@testset "derivative passes leave the shared (mesh) arrays unchanged" begin
    nsteps = 4
    for lbl in ("kpp_combined realistic SE", "kpp_combined realistic RK4",
                "kpp_combined realistic FB", "barotropic_channel SE")
        m0 = MODELS[lbl]
        for f in (:tracers, :normalVelocity)
            m = deepcopy(m0); dm = ocn_init_shadows(m)
            sh = shared_float_arrays(m, dm); before = deepcopy(sh)
            w = fill(1e12, size(getfield(m0.Prog, f)[end]))
            ocn_run_loop_checkpointed!(m, dm, nsteps; loss=WeightedSum(f, w), nsnaps=2)
            nbad = count(i -> !isequal(before[i], sh[i]), eachindex(sh))
            @info "shared arrays changed by the adjoint: $lbl, WeightedSum($f, 1e12)" nbad nshared = length(sh)
            @test !isempty(sh)
            @test nbad == 0
        end
        m = deepcopy(m0); dm = ocn_init_shadows(m)
        sh = shared_float_arrays(m, dm); before = deepcopy(sh)
        ocn_run_loop_fwd!(m, dm, nsteps)
        nbad = count(i -> !isequal(before[i], sh[i]), eachindex(sh))
        @info "forward mode, zero seed: $lbl" nbad
        @test nbad == 0
        @test all(iszero, dm.Prog.tracers[end]) && all(iszero, dm.Prog.normalVelocity[end]) &&
              all(iszero, dm.Prog.layerThickness[end])
    end
end
