# Regression test: reverse-mode AD must not modify the model's viscosity.
#
# Mesh types are Enzyme `inactive_type`s (UnstructuredOceansEnzymeExt), so the
# shadow of the mesh is the mesh itself. When the steppers defaulted to
# `viscDel2 = Mesh.HorzMesh.Edges.momentumDel2`, the reverse sweep accumulated
# dLoss/dν₂ INTO `momentumDel2`: the viscosity changed after every reverse call, and
# the forward steps Revolve recomputes used the corrupted value. This test checks,
# on CPU and for a few steps:
#   1. `ocn_run_loop_checkpointed!` leaves `momentumDel2` bitwise unchanged, for
#      ν₂ = 0 and ν₂ ≠ 0, and returns the same loss as a plain forward run;
#   2. with a caller-supplied `viscDel2` pair on the models, the shadow receives
#      dLoss/dν₂, which matches a central finite difference.

using Test
import KernelAbstractions as KA
using Enzyme
using Checkpointing
using UnstructuredOceans
using Dates

const VISC_NSTEPS = 6
const VISC_NSNAPS = 2      # fewer snapshots than steps, so Revolve recomputes steps
# Smallest gyre case (1020 cells), as in test_Enzyme_model_gradient.jl.
const VISC_CASE_DIR = normpath(joinpath(@__DIR__, "..", "..",
                                        "examples", "barotropic_gyre", "40km"))

# Loss Σ ssh[end]², summed in the same order as UnstructuredOceans.sum_array.
ssh_loss(Prog) = foldl((a, x) -> a + x * x, vec(Array(Prog.ssh[end])); init = 0.0)

@testset "reverse-mode AD leaves the mesh viscosity unchanged" begin
    backend = KA.CPU()
    Setup, Diag, Tend, Prog = cd(VISC_CASE_DIR) do
        ocn_init("config.yml"; backend)
    end
    Mesh = Setup.mesh
    timestep = KA.zeros(backend, Float64, 1)
    timestep[1] = Float64(Dates.value(Second(Setup.timeManager.timeStep)))
    ti = UnstructuredOceans.config_get(Setup.config.namelist, "time_integration")
    integrator = parse_integrator(UnstructuredOceans.config_get(ti, "config_time_integrator"))

    # The gyre starts at rest, where viscosity has nothing to act on. Add a smooth,
    # deterministic velocity so the Del2 term (and dLoss/dν₂) is clearly nonzero.
    nEdges = Mesh.HorzMesh.Edges.nEdges
    for nv in Prog.normalVelocity
        nv .+= 0.1 .* sin.(0.37 .* (1:nEdges))'
    end
    snap = (; ssh = map(copy, Prog.ssh), normalVelocity = map(copy, Prog.normalVelocity),
              layerThickness = map(copy, Prog.layerThickness))
    function restore!()
        foreach(copyto!, Prog.ssh, snap.ssh)
        foreach(copyto!, Prog.normalVelocity, snap.normalVelocity)
        foreach(copyto!, Prog.layerThickness, snap.layerThickness)
        return nothing
    end
    shadow(; viscDel2 = nothing) =
        OceanModel(integrator, Enzyme.make_zero(Prog), Enzyme.make_zero(Diag),
                   Enzyme.make_zero(Tend), Mesh, Enzyme.make_zero(timestep); viscDel2)

    # Plain forward run with viscosity ν (no AD), returning Σ ssh[end]².
    function primal_loss(ν)
        restore!()
        ocn_run_loop_fwd!([ν], timestep, Prog, Diag, Tend, Mesh, integrator, VISC_NSTEPS)
        return ssh_loss(Prog)
    end

    meshν = Mesh.HorzMesh.Edges.momentumDel2
    ν_config = meshν[1]
    for ν in (0.0, 1000.0)
        meshν[1] = ν
        bits0 = reinterpret(UInt64, copy(meshν))
        L0 = primal_loss(ν)

        # (1) default: the models carry no viscosity of their own.
        restore!()
        model = OceanModel(integrator, Prog, Diag, Tend, Mesh, timestep)
        L_ad = ocn_run_loop_checkpointed!(model, shadow(), VISC_NSTEPS;
                                          nsnaps = VISC_NSNAPS)
        @info "default viscosity" ν momentumDel2_after = meshν[1] L0 L_ad
        @test reinterpret(UInt64, meshν) == bits0
        @test isapprox(L_ad, L0; rtol = 1e-13)

        # A second call in the same process must see the same viscosity and loss.
        restore!()
        L_ad2 = ocn_run_loop_checkpointed!(model, shadow(), VISC_NSTEPS;
                                           nsnaps = VISC_NSNAPS)
        @test reinterpret(UInt64, meshν) == bits0
        @test L_ad2 == L_ad

        # (2) caller-supplied pair: the shadow receives dLoss/dν₂.
        restore!()
        νarr, dνarr = [ν], [0.0]
        model  = OceanModel(integrator, Prog, Diag, Tend, Mesh, timestep; viscDel2 = νarr)
        dmodel = shadow(; viscDel2 = dνarr)
        L_pair = ocn_run_loop_checkpointed!(model, dmodel, VISC_NSTEPS;
                                            nsnaps = VISC_NSNAPS)
        ad = dνarr[1]
        ϵ  = 1.0
        fd = (primal_loss(ν + ϵ) - primal_loss(ν - ϵ)) / (2ϵ)
        @info "dLoss/dν₂" ν ad fd relerr = abs(ad - fd) / abs(fd)
        @test reinterpret(UInt64, meshν) == bits0
        @test νarr == [ν]
        @test isapprox(L_pair, L0; rtol = 1e-13)
        @test abs(fd) > 0
        @test isapprox(ad, fd; rtol = 1e-6)
    end
    meshν[1] = ν_config
    restore!()
end
