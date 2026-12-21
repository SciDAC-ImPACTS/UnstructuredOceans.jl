# Checkpointed adjoints of the tracer-transport (Milestone 2) configurations
# (plan "ad-omega-configs", Phase 2), on small inputs in test/enzyme/polaris_tracers:
#   sphere_2000km  the icosahedral 2000 km mesh of test/enzyme/polaris_sw/geo_2000km
#                  (162 cells) with a cosine_bell/sphere_transport-like state made
#                  by polaris_tracers/make_sphere_2000km.jl: one 300 m layer,
#                  solid-body rotation about a tilted axis, Debug1 a cosine bell on
#                  0, Debug2 = 0.1 + 0.9 x cosine bell, Debug3 = -0.8 Debug2² + 0.9
#                  (the correlated pair); omega_fct.yml = sphere_transport
#                  rotation_2d (RK4, order 3 + FCT, PrescribeVelocityType Init),
#                  omega_order2.yml (order 2, no limiter), omega_nondiv.yml
#                  (nondivergent_2d's analytic flow), all with dt = 2 h;
#   mgr_25m        merry_go_round from the Polaris init step run at 25 m (the 5 m
#                  step with its resolution changed; 10 layers); omega_default.yml
#                  (order 3 + FCT, horizontal and vertical), omega_order2.yml
#                  (order 2, no limiter), from the Polaris 5 m forward steps with
#                  the Polaris time step for 25 m.
# For each: exposing the controls and logging the limiter switches leave the run
# bitwise unchanged; checkpointed reverse mode equals plain reverse mode (bitwise
# with one thread); Taylor tests of the initial tracer (and of the initial velocity
# where it transports the tracer) for the region-content and misfit losses, with
# the FCT switch log; forward/reverse dot tests; the correlated-tracers loss and
# control; for the order-2 schemes the primal dot test <A x, y> = <x, Aᵀ y> and
# the backward-transport check of the adjoint.
#
#   julia --project=<testenv> test/enzyme/test_Enzyme_polaris_tracers.jl
using Test
using Random
using Printf
using Enzyme
using Checkpointing
using UnstructuredOceans

const TRDATA = joinpath(@__DIR__, "polaris_tracers")
Base.include(@__MODULE__, joinpath(@__DIR__, "..", "..", "scripts", "ad", "ADTracers.jl"))
using .ADTracers
using .ADTracers.ADPolaris
using .ADTracers.ADPolaris.ADCheck

# (label, input dir, yaml, steps, tracer)
const TRCONFIGS = (
    ("sphere rotation FCT", "sphere_2000km", "omega_fct.yml", 12, "Debug2"),
    ("sphere rotation order 2", "sphere_2000km", "omega_order2.yml", 12, "Debug2"),
    ("sphere nondivergent FCT", "sphere_2000km", "omega_nondiv.yml", 12, "Debug2"),
    ("merry_go_round default", "mgr_25m", "omega_default.yml", 12, "Debug1"),
    ("merry_go_round order 2", "mgr_25m", "omega_order2.yml", 12, "Debug1"))

function trcase(dir, yml)
    tmp = mktempdir()
    for f in readdir(joinpath(TRDATA, dir))
        endswith(f, ".nc") && cp(joinpath(TRDATA, dir, f), joinpath(tmp, f))
    end
    cp(joinpath(TRDATA, dir, yml), joinpath(tmp, "omega.yml"))
    return tmp
end

prog_state(m) = vcat([vec(Array(a)) for a in (m.Prog.ssh..., m.Prog.normalVelocity...,
                                              m.Prog.layerThickness..., m.Prog.tracers...)]...,
                     Array(m.simTime))
bitwise(a, b) = length(a) == length(b) && all(i -> a[i] === b[i], eachindex(a))

const OUTCOMES = Dict{String, Any}()

for (lbl, dir, yml, nsteps, trname) in TRCONFIGS
    # UO_TR_ONLY=<substring>: run only the matching configurations
    occursin(get(ENV, "UO_TR_ONLY", ""), lbl) || continue
    @testset "Polaris tracers: $lbl" begin
        tmp = trcase(dir, yml)
        m0, names = build_tracers(tmp)
        l = tracer_index(names, trname)
        fct = has_fct(m0)
        nV = m0.Mesh.VertMesh.nVertLevels
        @info "$lbl" nCells = m0.Mesh.HorzMesh.PrimaryCells.nCells nV fct horizontal = m0.physics.tracerHorzAdv vertical = m0.physics.tracerVertAdv velocity = prescribed_velocity(m0)

        # forward: exposing the controls and the switch log do not change the run
        plain = cd(() -> first(ocn_build_model("omega.yml")), tmp)
        ma = deepcopy(m0); mb = deepcopy(plain); mc = with_switch_log(deepcopy(m0))
        for _ in 1:nsteps
            ocn_step!(ma); ocn_step!(mb); ocn_step!(mc)
        end
        @test bitwise(prog_state(ma), prog_state(mb))
        @test bitwise(prog_state(ma), prog_state(mc))
        @test !any(isnan, prog_state(ma))

        x, _, _, sphere, Rs = cell_coords(m0)
        rad = sphere ? 0.35 * Rs : 0.125 * (maximum(x) - minimum(x))
        a, b, res = corr_relation(m0, l, 5)
        corr = (res < 1e-12 && abs(a) > 1e-3) ? (l, 5, a, b) : nothing
        # base state exactly on the relation: the tied control sets both tracers,
        # and its J(0) must reproduce the recorded base run (no switch)
        if corr !== nothing
            cc0 = CorrControl("tied", l, 5, a, b, control_value(m0, tracer_control(l)))
            m0 = set_control!(m0, cc0, cc0.x0)
        end
        losses, _ = tracer_losses(m0, nsteps, l; region_radius=rad, corr=corr)

        # checkpointed vs plain reverse mode, every shadow array
        lname, loss = losses[1]
        Jp, dp, _ = run_adjoint(m0, nsteps, loss; checkpointing=false)
        _, dp2, _ = run_adjoint(m0, nsteps, loss; checkpointing=false)
        Jc, dc, _ = run_adjoint(m0, nsteps, loss; nsnaps=3)
        badp, worstp, _ = bitwise_shadows(dp2, dp)
        badc, worstc, nnz = bitwise_shadows(dc, dp)
        @info "checkpointed vs plain: $lbl" threads = Threads.nthreads() Jp Jc plain_vs_plain = (length(badp), worstp) ckpt_vs_plain = (length(badc), worstc) nonzero = nnz
        @test Jp === Jc
        @test nnz > 0
        if isempty(badp)
            @test isempty(badc)
        else
            @test worstc <= max(100 * worstp, 1e-13)
        end
        @test Jc ≈ ocn_loss_value(deepcopy(m0), nsteps; loss=loss) rtol = 1e-14

        # Taylor tests: every loss x control, a random and a limiter-preserving
        # direction; with FCT the perturbed runs carry the switch log
        ctls = tracer_controls(m0, l)
        corr === nothing || push!(ctls, CorrControl("tied", l, 5, a, b, control_value(m0, tracer_control(l))))
        status = Dict{Tuple{String, String, String}, Symbol}()
        nswitched = 0
        for (il, (ln, lo)) in enumerate(losses)
            J, dm, _ = run_adjoint(m0, nsteps, lo; nsnaps=3)
            for (ic, c) in enumerate(ctls)
                c isa CorrControl && ln != "CorrMix" && continue
                for (id, dk) in enumerate(("random", "shape"))
                    rng = MersenneTwister(100il + 10ic + id)
                    d = dk == "shape" ? shape_direction(rng, m0, c) : direction(rng, m0, c)
                    cnt = Any[]
                    Jfun = fct ? switch_J(first(record_switches!(m0, nsteps, lo,
                                                c isa CorrControl ? [c.la, c.lb] : [l])),
                                          nsteps, lo; counts=cnt) :
                                 (m -> ocn_loss_value(m, nsteps; loss=lo))
                    r = taylor_control(m0, dm, c, nsteps, lo, rng; label="$lbl, $ln, $dk", d=d, Jfun=Jfun)
                    status[(ln, c.name, dk)] = r.status
                    fct && (nswitched += count(q -> q[1] > 0, cnt))
                    r.testable && @test r.pass
                    # J(0) reproduces the recorded base run: no switch
                    fct && @test cnt[1][1] == 0
                end
            end
        end
        for c in ctls
            @test any(s in (:slope, :fd) for ((ln, cn, _), s) in status if cn == c.name)
        end
        OUTCOMES[lbl] = (status=status, switched_runs=nswitched)

        # forward/reverse dot tests
        rng = MersenneTwister(7)
        w = randn(rng, size(m0.Prog.tracers[end]))
        _, dmW, _ = run_adjoint(m0, nsteps, WeightedSum(:tracers, w); nsnaps=3)
        for (ic, c) in enumerate(ctls)
            c isa CorrControl && continue
            r = dot_tracer(m0, c, nsteps, w, control_grad(dmW, c), direction(MersenneTwister(50 + ic), m0, c);
                           label=lbl)
            @test r.pass
        end

        # analytic prescribed velocity: the initial velocity has no effect
        if prescribed_velocity(m0) in (UnstructuredOceans.PrescribeNonDivergent, UnstructuredOceans.PrescribeDivergent)
            @test all(iszero, control_grad(dmW, ADPolaris.CTL_U))
        end

        # linear schemes: the primal map is linear, <A x, y> = <x, Aᵀ y>; and the
        # adjoint resembles the backward transport of the region
        if !fct
            y = randn(rng, nV, size(w, 3))
            wy = zeros(size(w)); wy[l, :, :] .= y
            _, dmY, _ = run_adjoint(m0, nsteps, WeightedSum(:tracers, wy); nsnaps=3)
            r = linear_dot(m0, l, nsteps, y, control_grad(dmY, tracer_control(l)), randn(rng, nV, size(w, 3));
                           label=lbl)
            @test r.pass
            mf = final_state(m0, nsteps)
            ic = argmax(vec(maximum(host(mf.Prog.tracers[end])[l, :, :]; dims=1)))
            xs, ys, zs, _, _ = cell_coords(m0)
            ind = region_indicator(m0, [xs[ic], ys[ic], zs[ic]]; radius=rad, smooth=true)
            bt = backward_transport_check(m0, nsteps, l, ind; label=lbl)
            OUTCOMES[lbl] = merge(OUTCOMES[lbl], (backward_rel2=bt.rel2, transport=bt.move))
            @test bt.rel2 < 0.5 * bt.move
        end
    end
end
@info "Taylor outcomes" OUTCOMES
