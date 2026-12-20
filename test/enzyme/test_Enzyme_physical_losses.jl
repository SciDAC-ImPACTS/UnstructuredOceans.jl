# Physical loss functionals of whole-run adjoints (plan "ad-omega-configs",
# Phases 3-4): SectionTransport, BoundaryLayerDepth, BottomTracer, BottomDensity
# and RegionHeatContent, on the Polaris inputs in test/ocn/omega_layered
# (kpp_combined 16-cell columns, 40-cell planar barotropic_channel), 10 steps.
#
# 1. Primal values against a direct evaluation of each definition on the final
#    state (transport from u, h and dvEdge; the OSBL depth; the bottom-layer
#    tracer; 1/specific volume of the bottom layer; the partial-layer heat
#    content), and section_edges against a hand count.
# 2. Checkpointed adjoint value = primal value.
# 3. Taylor tests (ADCheck.taylor_test, with the KPP/convection/shear switch log)
#    of each loss for initial-state and parameter controls; every loss must be
#    verified (:slope or :fd) by at least one control.
# 4. Forward/reverse dot test of the linear losses (BottomTracer).
#
#   julia --project=<testenv> test/enzyme/test_Enzyme_physical_losses.jl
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

const DRAG_ON = s -> replace(s, "BottomDragTendency:\n      Enable: false" =>
                                 "BottomDragTendency:\n      Enable: true",
                             "BottomDragCoeff: 100.0" => "BottomDragCoeff: 1.0e-3")
const STRONG = s -> replace(DRAG_ON(s), r"ViscDel2: [0-9.e+-]+" => "ViscDel2: 1.0e4",
                            "BottomDragCoeff: 1.0e-3" => "BottomDragCoeff: 1.0e-2")

"The Polaris input `case` (yaml edited by `edit`) as an initialized OceanModel."
function kmodel(case; edit=identity, perturb=false)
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
            nC = size(Prog.tracers[end], 3)
            for lev in eachindex(Prog.tracers)
                Prog.tracers[lev][1, :, :] .+= 0.05 .* reshape(sin.(1.3 .* (1:nC)), 1, :)
            end
        end
        UOK.layered_init!(physics.layered, Prog, Setup.mesh, dt)
        return OceanModel(integ, Prog, Diag, Tend, Setup.mesh, dt; simTime=zeros(1),
                          viscDel2=copy(Setup.mesh.HorzMesh.Edges.momentumDel2), physics=physics)
    end
end

# barotropic_channel with a viscosity, drag and a sheared initial flow that the
# losses resolve over 10 steps (as in test_Enzyme_checkpointed.jl), and a
# temperature that varies in x and depth (the Polaris T is uniform)
function channel_strong()
    m = kmodel("barotropic_channel"; edit=STRONG)
    a = m.physics.layered.a
    nE = size(m.Prog.normalVelocity[end], 2); N = size(m.Prog.normalVelocity[end], 1)
    u = [(k >= a.minLEB[e] && k <= a.maxLET[e]) ? 0.1 * sin(1.7 * e) * (1 + 0.1 * k) + 0.05 : 0.0
         for k in 1:N, e in 1:nE]
    foreach(x -> copyto!(x, u), m.Prog.normalVelocity)
    x = m.Mesh.HorzMesh.PrimaryCells.xᶜ
    for t in m.Prog.tracers
        for c in axes(t, 3), k in axes(t, 2)
            t[1, k, c] += 2.0 * sin(2π * (x[c] - minimum(x)) / (maximum(x) - minimum(x) + 1)) - 0.1 * k
        end
    end
    UOK.layered_init!(m.physics.layered, m.Prog, m.Mesh, m.dt)
    return m
end

ksteps!(m, n) = (for _ in 1:n; ocn_step!(m); end; m)

function kgrad(m0, nsteps, loss; kw...)
    m = deepcopy(m0)
    dm = ocn_init_shadows(m)
    J = ocn_run_loop_checkpointed!(m, dm, nsteps; loss=loss, kw...)
    return J, dm
end

# controls (as in test_Enzyme_checkpointed.jl)
ctl_prog_T(m) = m.Prog.tracers[end]
ctl_prog_u(m) = m.Prog.normalVelocity[end]
ctl_param(path) = m -> UOK._getpath(m.physics.layered.a, path)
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
function grad_ctl(dm, ctl)
    ctl === ctl_prog_T && return sum(dm.Prog.tracers)
    ctl === ctl_prog_u && return sum(dm.Prog.normalVelocity)
    return copy(ctl(dm))
end
function kdirection(rng, x)
    any(!iszero, x) || return randn(rng, size(x))
    return randn(rng, size(x)) .* abs.(x)
end

# switch log of the piecewise vertical physics (KPP index and other integer
# arrays, convective trigger, shear regime), as in test_Enzyme_checkpointed.jl
function kleaves!(out, x)
    if x isa AbstractArray{<:Number}
        push!(out, x)
    elseif x isa NamedTuple || x isa Tuple
        foreach(k -> kleaves!(out, x[k]), keys(x))
    elseif x === nothing || x isa Number || x isa Symbol || x isa Function || x isa Type
    elseif isstructtype(typeof(x))
        foreach(f -> kleaves!(out, getfield(x, f)), fieldnames(typeof(x)))
    end
    return out
end
function switch_signature(m)
    a = m.physics.layered.a; o = UOK.layered_options(m.physics.layered)
    p = a.vmixParams
    sig = UInt[]
    for x in kleaves!(Any[], a)
        eltype(x) <: Integer && push!(sig, hash(x))
    end
    o.conv && push!(sig, hash(a.bvf .< p[4]))
    o.shear && push!(sig, hash((a.riSm .<= 0, a.riSm .< p[6])))
    return hash(sig)
end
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

# ---------------------------------------------------------------------------
const NSTEPS = 10
const KPP = kmodel("kpp_combined"; perturb=true)
const CHAN = channel_strong()

# losses of each case: (name, loss, direct evaluation on a final-state model)
function kpp_losses(m)
    nC = size(m.Prog.layerThickness[end], 2)
    area = copy(m.Mesh.HorzMesh.PrimaryCells.areaCell)
    wmean = fill(1.0 / nC, nC)
    rng = MersenneTwister(11)
    mask = Float64.(rand(rng, nC) .< 0.5); mask[1] = 1.0
    h = m.Prog.layerThickness[end][:, 1]
    zmax = sum(h[1:5]) + 0.37 * h[6]              # inside layer 6
    rhocp = OmegaConstants.RhoSw * OmegaConstants.Cp0Sw
    return (
        ("BoundaryLayerDepth", BoundaryLayerDepth(wmean),
         mf -> sum(wmean .* mf.physics.layered.a.kpp.osbl)),
        ("RegionHeatContent(zmax)", RegionHeatContent(area .* mask, zmax),
         mf -> heat_direct(mf, area .* mask, zmax, rhocp)),
        ("BottomTracer(S)", BottomTracer(wmean, 2),
         mf -> sum(wmean[c] * mf.Prog.tracers[end][2, mf.Mesh.VertMesh.maxLevelCell[c], c] for c in 1:nC)),
        ("BottomDensity", BottomDensity(wmean),
         mf -> sum(wmean[c] / mf.physics.layered.a.sv[mf.Mesh.VertMesh.maxLevelCell[c], c] for c in 1:nC)))
end

function heat_direct(mf, mask, zmax, rhocp)
    h = mf.Prog.layerThickness[end]; T = mf.Prog.tracers[end]; VM = mf.Mesh.VertMesh
    J = 0.0
    for c in axes(h, 2)
        d = 0.0; s = 0.0
        for k in VM.minLevelCell[c]:VM.maxLevelCell[c]
            s += clamp((zmax - d) / h[k, c], 0.0, 1.0) * h[k, c] * T[1, k, c]
            d += h[k, c]
        end
        J += mask[c] * s
    end
    return rhocp * J
end

"A meridional-like cut of the channel: cells west of the middle in x."
function channel_section(m)
    x = m.Mesh.HorzMesh.PrimaryCells.xᶜ
    inR = x .< (minimum(x) + maximum(x)) / 2
    return section_edges(m.Mesh, inR)
end

# (BottomDensity is tested on kpp_combined only: the channel's EOS is constant)
function chan_losses(m)
    nC = size(m.Prog.layerThickness[end], 2)
    edges, signs = channel_section(m)
    area = copy(m.Mesh.HorzMesh.PrimaryCells.areaCell)
    E = m.Mesh.HorzMesh.Edges; VM = m.Mesh.VertMesh
    function transport_direct(mf)
        u = mf.Prog.normalVelocity[end]; h = mf.Prog.layerThickness[end]
        J = 0.0
        for (j, e) in enumerate(edges)
            c1, c2 = E.cellsOnEdge[1, e], E.cellsOnEdge[2, e]
            for k in max(VM.minLevelCell[c1], VM.minLevelCell[c2]):min(VM.maxLevelCell[c1], VM.maxLevelCell[c2])
                J += signs[j] * E.dvEdge[e] * 0.5 * (h[k, c1] + h[k, c2]) * u[k, e]
            end
        end
        return J
    end
    rhocp = OmegaConstants.RhoSw * OmegaConstants.Cp0Sw
    return (
        ("SectionTransport", SectionTransport(edges, signs), transport_direct),
        ("RegionHeatContent(all)", RegionHeatContent(area, Inf),
         mf -> heat_direct(mf, area, Inf, rhocp)))
end

@testset "section_edges" begin
    m = CHAN
    edges, signs = channel_section(m)
    E = m.Mesh.HorzMesh.Edges
    x = m.Mesh.HorzMesh.PrimaryCells.xᶜ
    inR = x .< (minimum(x) + maximum(x)) / 2
    n = count(e -> E.cellsOnEdge[1, e] > 0 && E.cellsOnEdge[2, e] > 0 &&
                   inR[E.cellsOnEdge[1, e]] != inR[E.cellsOnEdge[2, e]], axes(E.cellsOnEdge, 2))
    @test length(edges) == n > 0
    @test all(s -> s == 1.0 || s == -1.0, signs)
    for (e, s) in zip(edges, signs)
        @test inR[E.cellsOnEdge[s > 0 ? 1 : 2, e]]
    end
    # region edges excluded by edge_mask
    e2, _ = section_edges(m.Mesh, inR; edge_mask=[e != edges[1] for e in axes(E.cellsOnEdge, 2)])
    @test length(e2) == length(edges) - 1
    @test_throws DimensionMismatch SectionTransport(edges, signs[1:end-1])
end

# The shadow model aliases the (inactive) mesh: a loss kernel that let an adjoint reach a
# mesh array would add it INTO the primal geometry (SectionTransport reads dvEdge, hence
# MeshArrays). Every mesh, parameter and static array must be bitwise unchanged by the
# adjoint run of each new loss (checked below). The general guard for the model's own
# kernels is testset 4 of test_Enzyme_checkpointed.jl.
function float_leaves!(out, x, seen=IdDict())
    if x isa AbstractArray{<:AbstractFloat}
        push!(out, x)
    elseif x isa NamedTuple || x isa Tuple
        foreach(k -> float_leaves!(out, x[k], seen), keys(x))
    elseif x === nothing || x isa Number || x isa Symbol || x isa Function || x isa Type ||
           x isa AbstractString || x isa AbstractArray
    elseif isstructtype(typeof(x))
        haskey(seen, x) && return out
        seen[x] = true
        foreach(f -> float_leaves!(out, getfield(x, f), seen), fieldnames(typeof(x)))
    end
    return out
end
constant_arrays(m) = float_leaves!(Any[], (m.Mesh, layered_params(m.physics.layered),
    map(p -> UOK._getpath(m.physics.layered.a, p), layered_static_paths(m.physics.layered))))

@testset "physical losses: primal and adjoint value" begin
    for (lbl, m0, losses) in (("kpp_combined", KPP, kpp_losses(KPP)),
                              ("barotropic_channel", CHAN, chan_losses(CHAN)))
        mf = ksteps!(deepcopy(m0), NSTEPS)
        for (lname, loss, direct) in losses
            J = ocn_loss_value(deepcopy(m0), NSTEPS; loss=loss)
            Jd = direct(mf)
            @info "primal: $lbl, $lname" J Jd
            @test isfinite(J)
            @test J ≈ Jd rtol = 1e-13
            m = deepcopy(m0)
            before = deepcopy(constant_arrays(m))
            Ja = ocn_run_loop_checkpointed!(m, ocn_init_shadows(m), NSTEPS; loss=loss, nsnaps=3)
            @test Ja === J
            # no adjoint reached the mesh or the parameters (the loss kernels too)
            after = constant_arrays(m)
            @test all(i -> isequal(before[i], after[i]), eachindex(before))
        end
    end
    # RegionHeatContent(Inf) = ρ0 cp RegionTracerContent
    area = copy(CHAN.Mesh.HorzMesh.PrimaryCells.areaCell)
    @test ocn_loss_value(deepcopy(CHAN), 2; loss=RegionHeatContent(area, Inf; rho_cp=1.0)) ≈
          ocn_loss_value(deepcopy(CHAN), 2; loss=RegionTracerContent(area, 1)) rtol = 1e-14
    # the multilayer-only losses refuse the shallow-water path cleanly
    @test_throws ArgumentError UOK._layered_a((; physics=(;)), "x")
end

const LOSS_OK = Dict{String, Vector{Bool}}()

@testset "physical losses: Taylor tests, $NSTEPS steps" begin
    for (lbl, m0, losses, ctls) in (
            ("kpp_combined", KPP, kpp_losses(KPP),
             (("initial T", ctl_prog_T), ("sflux", ctl_param((:sflux,))),
              ("normalStress", ctl_param((:normalStress,))), ("kpp.P", ctl_param((:kpp, :P))),
              ("vmixParams", ctl_param((:vmixParams,))))),
            ("barotropic_channel", CHAN, chan_losses(CHAN),
             (("initial u", ctl_prog_u), ("initial T", ctl_prog_T),
              ("normalStress", ctl_param((:normalStress,))), ("dragParams", ctl_param((:dragParams,))))))
        rng = MersenneTwister(7)
        for (lname, loss, _) in losses
            t = time()
            J, dm = kgrad(m0, NSTEPS, loss; nsnaps=3)
            @info "adjoint: $lbl, $lname" J seconds = time() - t
            st = Symbol[]
            for (cname, ctl) in ctls
                r = taylor_ctl(lbl, m0, dm, ctl, cname, NSTEPS, loss, lname, rng)
                push!(st, r.status)
                r.testable && @test r.pass
            end
            push!(get!(LOSS_OK, "$lbl $lname", Bool[]), any(s -> s in (:slope, :fd), st))
            @info "Taylor outcomes: $lbl, $lname" statuses = Dict(zip(first.(ctls), st))
        end
    end
    for (lname, oks) in LOSS_OK
        @info "loss verified by a Taylor test: $lname" any(oks)
        @test any(oks)
    end
end

@testset "BottomTracer: forward/reverse dot test" begin
    m0 = KPP
    rng = MersenneTwister(13)
    nC = size(m0.Prog.layerThickness[end], 2)
    w = randn(rng, nC)
    loss = BottomTracer(w, 1)
    _, dmr = kgrad(m0, NSTEPS, loss; nsnaps=3)
    for (cname, ctl) in (("initial T", ctl_prog_T), ("sflux", ctl_param((:sflux,))))
        m = deepcopy(m0); dm = ocn_init_shadows(m)
        d = kdirection(rng, copy(ctl(m0)))
        ctl === ctl_prog_T ? foreach(t -> copyto!(t, d), dm.Prog.tracers) : copyto!(ctl(dm), d)
        ocn_run_loop_fwd!(m, dm, NSTEPS)
        # tangent of the loss = Σ_c w_c Ṫ[1, kmax(c), c]
        Tdot = dm.Prog.tracers[end]; kmax = m.Mesh.VertMesh.maxLevelCell
        ydot = [Tdot[1, kmax[c], c] for c in 1:nC]
        r = dot_test(ydot, w, d, grad_ctl(dmr, ctl); label="kpp_combined, BottomTracer(T), d/d $cname")
        @test r.pass
    end
end
