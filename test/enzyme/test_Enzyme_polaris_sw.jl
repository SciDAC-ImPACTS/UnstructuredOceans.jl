# Checkpointed adjoints of the shallow-water (Milestone 1) Polaris configurations
# (plan "ad-omega-configs", Phase 1), on small Polaris inputs in
# test/enzyme/polaris_sw:
#   ms_1000km   manufactured_solution, 1000 km planar periodic mesh (Polaris
#               convergence_both init with base_resolution 1000), with the four
#               Polaris variants' omega.yml (default = UnsplitRK2, del2, del4, rk4;
#               dt scaled from the 200 km steps by the Polaris dt per km);
#   geo_2000km  spherical/icos/geostrophic, icosahedral 2000 km mesh (RK4);
#   gyre_100km  planar/barotropic_gyre munk/free-slip, 100 km (SplitExplicitRK2,
#               one layer, wind forcing; Polaris dt rule).
# For each: the forward run with the parameters exposed as controls
# (ocn_expose_controls) is bitwise the plain one; checkpointed reverse mode equals
# plain reverse mode (bitwise with one thread); Taylor tests of every control
# (initial h and u, viscDel2, viscDel4, windStress, manufactured) for two
# losses; forward/reverse dot tests.
#
#   julia --project=<testenv> test/enzyme/test_Enzyme_polaris_sw.jl
using Test
using Random
using Printf
using Enzyme
using Checkpointing
using UnstructuredOceans

const UOK = UnstructuredOceans
const SWDATA = joinpath(@__DIR__, "polaris_sw")
Base.include(@__MODULE__, joinpath(@__DIR__, "..", "..", "scripts", "ad", "ADPolaris.jl"))
using .ADPolaris
using .ADPolaris.ADCheck

# (label, input dir, yaml, steps)
const SWCONFIGS = (
    ("manufactured_solution default", "ms_1000km", "omega_default.yml", 20),
    ("manufactured_solution del2", "ms_1000km", "omega_del2.yml", 20),
    ("manufactured_solution del4", "ms_1000km", "omega_del4.yml", 20),
    ("manufactured_solution rk4", "ms_1000km", "omega_rk4.yml", 20),
    ("geostrophic", "geo_2000km", "omega.yml", 30),
    ("barotropic_gyre", "gyre_100km", "omega.yml", 20))

function swmodel(dir, yml)
    tmp = mktempdir()
    for f in readdir(joinpath(SWDATA, dir))
        endswith(f, ".yml") || cp(joinpath(SWDATA, dir, f), joinpath(tmp, f))
    end
    cp(joinpath(SWDATA, dir, yml), joinpath(tmp, "omega.yml"))
    return tmp
end

prog_state(m) = vcat([vec(Array(a)) for a in (m.Prog.ssh..., m.Prog.normalVelocity...,
                                              m.Prog.layerThickness...,
                                              m.Prog.normalBarotropicVelocity...)]...,
                     Array(m.simTime))
bitwise(a, b) = length(a) == length(b) && all(i -> a[i] === b[i], eachindex(a))

const OUTCOMES = Dict{String, Any}()

for (lbl, dir, yml, nsteps) in SWCONFIGS
    @testset "Polaris shallow water: $lbl" begin
        tmp = swmodel(dir, yml)
        m0 = build(tmp)
        ctls = sw_controls(m0)
        @info "$lbl" integrator = typeof(m0).parameters[1] nCells = m0.Mesh.HorzMesh.PrimaryCells.nCells controls = keys(ocn_controls(m0))

        # forward: exposing the parameters does not change the run
        plain = cd(() -> first(ocn_build_model("omega.yml")), tmp)
        ma = deepcopy(m0); mb = deepcopy(plain)
        for _ in 1:nsteps
            ocn_step!(ma); ocn_step!(mb)
        end
        @test bitwise(prog_state(ma), prog_state(mb))
        @test !any(isnan, prog_state(ma))

        losses = sw_losses(m0, nsteps)
        # checkpointed vs plain reverse mode, every shadow array
        lname, loss = losses[end]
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

        # Taylor tests: every control, SshSquared and the regional loss
        status = Dict{Tuple{String, String}, Symbol}()
        for (il, (ln, lo)) in enumerate(losses[[1, 4]])
            J, dm, _ = run_adjoint(m0, nsteps, lo; nsnaps=3)
            for (ic, c) in enumerate(ctls)
                r = taylor_control(m0, dm, c, nsteps, lo, MersenneTwister(100il + ic);
                                   label="$lbl, $ln")
                status[(ln, c.name)] = r.status
                r.testable && @test r.pass
            end
        end
        for c in ctls
            @test any(status[(ln, c.name)] in (:slope, :fd) for (ln, _) in losses[[1, 4]])
        end
        OUTCOMES[lbl] = status

        # forward/reverse dot tests
        rng = MersenneTwister(7)
        nC = m0.Mesh.HorzMesh.PrimaryCells.nCells
        wS = randn(rng, nC); wU = randn(rng, size(m0.Prog.normalVelocity[end]))
        _, dmS, _ = run_adjoint(m0, nsteps, WeightedSum(:ssh, wS); nsnaps=3)
        _, dmU, _ = run_adjoint(m0, nsteps, WeightedSum(:normalVelocity, wU); nsnaps=3)
        for (ic, c) in enumerate(ctls)
            rS, rU, _ = dot_control(m0, c, nsteps, control_grad(dmS, c), control_grad(dmU, c),
                                    wS, wU, MersenneTwister(50 + ic); label=lbl)
            @test rS.pass
            @test rU.pass
        end
    end
end
@info "Taylor outcomes" OUTCOMES
