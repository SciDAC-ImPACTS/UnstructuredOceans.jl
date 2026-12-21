module UnstructuredOceansCheckpointingExt

# Checkpointed reverse-mode AD of UnstructuredOceans's forward model. This extension loads only
# when BOTH Checkpointing and Enzyme are present (see Project.toml [extensions]).
# The general Enzyme AD guards (inactive_type declarations for mesh/clock/alarm
# types) live in UnstructuredOceansEnzymeExt, which is already loaded whenever Enzyme is, so they
# are in effect here too.

using UnstructuredOceans
using Enzyme
using Checkpointing
import KernelAbstractions as KA
import UnstructuredOceans: OceanModel

# Checkpointed forward loss. See the stub + rationale in src/forward/run_loop.jl:
# differentiating the whole multi-timestep loop in one `autodiff` call keeps every
# step's Enzyme tape resident in the CUDA in-kernel malloc heap and overflows it
# past a handful of steps. The `@ad_checkpoint` macro (Checkpointing.jl) instead
# stores a logarithmic number of state checkpoints and, on the reverse sweep,
# differentiates a SINGLE `ocn_step!` at a time, so each Enzyme tape is freed
# between steps. The loop body touches only `model`, so the closure Checkpointing
# builds captures exactly that one struct (no stray scalar capture).
#
# The loss is sumGPU[1] = Σ ssh[end]², accumulated by UnstructuredOceans.sum_array after the loop.
# We do NOT differentiate a GPU `sum` reduction (Enzyme has no rule for CUDA's
# mapreduce and errors on it); instead the loss is written by a KA kernel — which
# Enzyme differentiates like every other kernel in `ocn_timestep` — and the reverse
# sweep is seeded by setting the kernel's output shadow `d_sumGPU = 1` (see the
# driver). `ocn_loss` therefore returns `nothing`; the cotangent enters through
# `sumGPU` and Checkpointing carries it back to the initial state in `d_model.Prog`.
function UnstructuredOceans.ocn_loss(model::OceanModel, sumGPU, scheme::Checkpointing.Scheme, nsteps::Int)
    @ad_checkpoint scheme for i = 1:nsteps
        UnstructuredOceans.ocn_step!(model)
    end
    backend = KA.get_backend(model.Prog.ssh[end])
    n = length(model.Prog.ssh[end])
    sumKernel! = UnstructuredOceans.sum_array(backend, 1)
    sumKernel!(sumGPU, model.Prog.ssh[end], n, ndrange = 1)
    return nothing
end

# Run the checkpointed adjoint: advance `model` `nsteps` steps and accumulate the
# gradient of Σ ssh[end]² w.r.t. the initial state into `d_model`. `d_model` must
# be a zeroed shadow of `model` (its `Mesh` may alias the primal, as mesh geometry
# is inactive). `nsnaps` is the number of Revolve checkpoints to retain. Returns
# the scalar loss. The reverse sweep is seeded analytically by `d_sumGPU = 1`: the
# adjoint of sumGPU[1] = Σ ssh² is d_ssh = 2*ssh, applied by the kernel's reverse.
#
# The Laplacian viscosity defaults to `Mesh.HorzMesh.Edges.momentumDel2`. Mesh
# types are inactive (UnstructuredOceansEnzymeExt), so the mesh's shadow is the
# mesh itself and the viscosity adjoint would be accumulated INTO the primal
# viscosity (corrupting it for the steps Revolve recomputes later and for every
# later run in the same process). Always pass `viscDel2` explicitly with a
# separate shadow: the caller's pair if both models carry distinct arrays (so
# d_model.viscDel2 receives dLoss/dν₂), otherwise a copy of the mesh viscosity
# with a zero shadow that is discarded.
function _with_viscosity_shadow(model::OceanModel{TS}, d_model::OceanModel) where {TS}
    ν, dν = model.viscDel2, d_model.viscDel2
    if ν !== nothing && dν !== nothing && dν !== ν
        return model, d_model
    end
    ν0 = copy(ν === nothing ? model.Mesh.HorzMesh.Edges.momentumDel2 : ν)
    mk(M, ν_) = OceanModel(TS, M.Prog, M.Diag, M.Tend, M.Mesh, M.dt; viscDel2 = ν_,
                           simTime = M.simTime, physics = M.physics)
    return mk(model, ν0), mk(d_model, zero(ν0))
end

function UnstructuredOceans.ocn_run_loop_checkpointed!(model::OceanModel, d_model::OceanModel,
                                         nsteps::Int; mode = Enzyme.Reverse, nsnaps::Int = 4, verbose::Int = 0)
    backend  = KA.get_backend(model.Prog.ssh[end])
    UnstructuredOceans.ensure_ad_device_heap!(backend)   # GPU tape heap; no-op on CPU
    sumGPU   = KA.zeros(backend, Float64, 1)
    d_sumGPU = KA.ones(backend, Float64, 1)   # seed d(loss)/d(loss) = 1
    scheme   = Revolve(nsnaps; verbose = verbose)
    m, dm    = _with_viscosity_shadow(model, d_model)
    autodiff(mode, UnstructuredOceans.ocn_loss, Const,
             Duplicated(m, dm),
             Duplicated(sumGPU, d_sumGPU),
             Const(scheme),
             Const(nsteps))
    return Array(sumGPU)[1]
end

end # module UnstructuredOceansCheckpointingExt
