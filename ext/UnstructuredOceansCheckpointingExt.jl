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
import UnstructuredOceans: OceanModel, AbstractLoss, SshSquared, TimeIntegrated, ocn_checkpoint_copy,
                           ocn_loss!, loss_final!

# Differentiating the whole multi-timestep loop in one `autodiff` call keeps every
# step's Enzyme tape resident (on a GPU in the CUDA in-kernel malloc heap, which
# overflows past a handful of steps). The `@ad_checkpoint` macro (Checkpointing.jl)
# instead stores a logarithmic number of state checkpoints and, on the reverse
# sweep, differentiates a SINGLE step at a time, so each Enzyme tape is freed
# between steps.
#
# What Checkpointing.jl 0.12 stores: its Enzyme rule for `checkpoint_for` keeps
# `deepcopy(body)` of the loop-body closure before the loop, and Revolve stores
# `deepcopy(body)` at every checkpoint and restores with another deepcopy. The
# closure captures one `_Ckpt` (the model, the per-step loss part and the accumulator), so
# by default every checkpoint would be a deep copy of the whole model: mesh, Diag,
# Tend, parameters and scratch arrays included. That is correct but costs a full
# model per checkpoint. `_Ckpt{:state}` overrides `deepcopy` to copy only the
# state a step needs (`ocn_checkpoint_copy`: Prog, simTime and the carry-over
# arrays of the multilayer state) and to share the rest; `_Ckpt{:full}` keeps the
# deep copy. The shadow closure is never copied: all steps accumulate into the
# same shadow model.
#
# The loop body (the closure Revolve differentiates one step at a time with its own
# `autodiff`) captures a `_Ckpt` of the model, the per-step part of the loss and the
# loss accumulator only. The per-step part is `nothing` for every loss evaluated on
# the final state alone (SshSquared, WeightedSum, Misfit, RegionTracerContent), so
# the body's type, and with it Enzyme's compiled step adjoint, is the same for all of
# them: a new loss of that kind reuses the step adjoint compiled for the first one
# (only the small outer function with the final loss is compiled again). A
# TimeIntegrated loss carries its inner loss in the body, so it is one more step
# specialisation per inner loss type. The weights of a loss are run-time data in any
# case (the same type for different weights).
mutable struct _Ckpt{S, M, L, A}
    model::M
    lstep::L    # loss_after_step part: `nothing`, or the inner loss of a TimeIntegrated loss
    acc::A      # 1-element loss accumulator (its shadow is the seed dJ/dJ = 1)
end
_Ckpt{S}(model, lstep, acc) where {S} =
    _Ckpt{S, typeof(model), typeof(lstep), typeof(acc)}(model, lstep, acc)

# the per-step part of a loss and of its shadow
_step_loss(::AbstractLoss) = nothing
_step_loss(loss::TimeIntegrated) = loss.loss

function Base.deepcopy_internal(x::_Ckpt{:state}, d::IdDict)
    haskey(d, x) && return d[x]
    # the loss parameters (weights, reference, mask) are never written; the
    # accumulator is copied so that steps recomputed by Revolve do not add to the
    # live loss value
    y = _Ckpt{:state}(ocn_checkpoint_copy(x.model), x.lstep, copy(x.acc))
    d[x] = y
    return y
end

_ckpt_step!(ck::_Ckpt{S, M, Nothing}) where {S, M} = (UnstructuredOceans.ocn_step!(ck.model); nothing)
_ckpt_step!(ck::_Ckpt) = (UnstructuredOceans.ocn_step!(ck.model);
                          ocn_loss!(ck.acc, ck.lstep, ck.model); nothing)

function _ckpt_loss(ck::_Ckpt, loss::AbstractLoss, scheme::Checkpointing.Scheme, nsteps::Int)
    @ad_checkpoint scheme for i = 1:nsteps
        _ckpt_step!(ck)
    end
    loss_final!(ck.acc, loss, ck.model)
    return nothing
end

# the same loss without checkpointing (one tape for all steps): the reference the
# checkpointed gradient is compared with bitwise in the tests
function _plain_loss(ck::_Ckpt, loss::AbstractLoss, nsteps::Int)
    for i = 1:nsteps
        _ckpt_step!(ck)
    end
    loss_final!(ck.acc, loss, ck.model)
    return nothing
end

# Historical entry point: J = Σ ssh[end]² into sumGPU[1] (seed d_sumGPU = 1).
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

# A shadow that shares arrays with its primal would accumulate adjoints into the
# primal state (and, for the multilayer scratch, read them back as primal values).
function _check_shadow(model::OceanModel, d_model::OceanModel)
    for f in (:Prog, :Diag, :Tend)
        getfield(model, f) === getfield(d_model, f) &&
            throw(ArgumentError("d_model.$f aliases model.$f; build the shadow with ocn_init_shadows(model)"))
    end
    if haskey(model.physics, :layered)
        (haskey(d_model.physics, :layered) && d_model.physics.layered.a !== model.physics.layered.a) ||
            throw(ArgumentError("d_model.physics.layered must be a separate zero shadow of " *
                                "model.physics.layered; build the shadow with ocn_init_shadows(model)"))
    end
    if haskey(model.physics, :controls)
        dc = get(d_model.physics, :controls, nothing)
        (dc !== nothing && all(k -> haskey(dc, k) && getfield(dc, k) !== getfield(model.physics.controls, k),
                               keys(model.physics.controls))) ||
            throw(ArgumentError("d_model.physics.controls must hold separate zero shadows of " *
                                "model.physics.controls; build the shadow with ocn_init_shadows(model)"))
    end
    return nothing
end

function UnstructuredOceans.ocn_run_loop_checkpointed!(model::OceanModel, d_model::OceanModel,
                                                       nsteps::Int; loss::AbstractLoss = SshSquared(),
                                                       d_loss = nothing, mode = Enzyme.Reverse,
                                                       nsnaps::Int = 4, verbose::Int = 0,
                                                       snapshot::Symbol = :state,
                                                       checkpointing::Bool = true)
    snapshot in (:state, :full) || throw(ArgumentError("snapshot must be :state or :full"))
    _check_shadow(model, d_model)
    backend = KA.get_backend(model.Prog.ssh[end])
    UnstructuredOceans.ensure_ad_device_heap!(backend)   # GPU tape heap; no-op on CPU
    acc     = KA.zeros(backend, Float64, 1)
    d_acc   = KA.ones(backend, Float64, 1)    # seed dJ/dJ = 1
    m, dm   = _with_viscosity_shadow(model, d_model)
    dl      = d_loss === nothing ? Enzyme.make_zero(loss) : d_loss
    (d_loss === nothing || d_loss !== loss) ||
        throw(ArgumentError("d_loss must not alias loss"))
    ck  = _Ckpt{snapshot}(m, _step_loss(loss), acc)
    dck = _Ckpt{snapshot}(dm, _step_loss(dl), d_acc)
    # the loss is its own argument (not part of the loop body), see _Ckpt
    aloss = Enzyme.Compiler.guaranteed_const(typeof(loss)) ? Const(loss) : Duplicated(loss, dl)
    if checkpointing
        scheme = Revolve(nsnaps; verbose = verbose)
        autodiff(mode, _ckpt_loss, Const, Duplicated(ck, dck), aloss, Const(scheme), Const(nsteps))
    else
        autodiff(mode, _plain_loss, Const, Duplicated(ck, dck), aloss, Const(nsteps))
    end
    return Array(acc)[1]
end

end # module UnstructuredOceansCheckpointingExt
