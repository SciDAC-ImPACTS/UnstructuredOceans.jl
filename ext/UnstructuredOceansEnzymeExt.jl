module UnstructuredOceansEnzymeExt

using UnstructuredOceans
using Enzyme
import KernelAbstractions as KA
import UnstructuredOceans: MPASMesh, Clock, OneTimeAlarm, PeriodicAlarm

# These `inactive_type` declarations tell Enzyme that the listed types carry no
# differentiable data. They are general AD-correctness guards (not specific to any
# one example) and must be in scope whenever UnstructuredOceans's forward model is differentiated.
# Shipping them in this package extension means any user who loads both UnstructuredOceans and
# Enzyme gets them automatically, instead of each script having to re-declare them.

# KA Kernel objects (backend + function ref) are not differentiable; marking them
# inactive forces Enzyme to treat kernel locals as Const, which is required for
# KA's own augmented_primal/reverse rules (func::Const{<:Kernel}) to fire instead
# of Enzyme tracing into CUDA kernel compilation code that involves Module types.
Enzyme.EnzymeRules.inactive_type(::Type{<:KA.Kernel}) = true

# Stop-gradient of the FCT limiter's tie rules (TracerTendency.fct_redirect, fct_factor)
Enzyme.EnzymeRules.inactive(::typeof(UnstructuredOceans.TracerTendency.fct_nodiff), args...) = true
# Stop-gradient of mesh-geometry weights in the column physics (see UnstructuredOceans.mesh_nodiff)
Enzyme.EnzymeRules.inactive(::typeof(UnstructuredOceans.mesh_nodiff), args...) = true
# Groups of mesh arrays handed to the column physics (see UnstructuredOceans.MeshArrays)
Enzyme.EnzymeRules.inactive_type(::Type{<:UnstructuredOceans.MeshArrays}) = true

# Mesh geometry is never differentiable. These inactive_type declarations cover
# the full type hierarchy so Enzyme's static analysis never treats mesh-derived
# CuArrays as potentially-active. Without this, two failure modes occur:
#   1. EnzymeRuntimeActivityError: Enzyme sees a Const mutable struct's CuArray
#      heap pointer stored to the callee's stack (!enzymejl_byref_MUT_REF).
#   2. GPU segfault at synchronize: runtime activity analysis incorrectly activates
#      mesh CuArrays (read-only in the kernels); reverse kernels then try to write
#      gradients to them.
Enzyme.EnzymeRules.inactive_type(::Type{<:MPASMesh.Mesh})         = true
Enzyme.EnzymeRules.inactive_type(::Type{<:MPASMesh.HorzMesh})     = true
Enzyme.EnzymeRules.inactive_type(::Type{<:MPASMesh.VerticalMesh}) = true
Enzyme.EnzymeRules.inactive_type(::Type{<:MPASMesh.PrimaryCells}) = true
Enzyme.EnzymeRules.inactive_type(::Type{<:MPASMesh.DualCells})    = true
Enzyme.EnzymeRules.inactive_type(::Type{<:MPASMesh.Edges})        = true
Enzyme.EnzymeRules.inactive_type(::Type{<:MPASMesh.ActiveLevels}) = true
Enzyme.EnzymeRules.inactive_type(::Type{<:MPASMesh.Constants})    = true
Enzyme.EnzymeRules.inactive_type(::Type{<:MPASMesh.ForcingVars})  = true

# Clock and alarm types contain DateTime / Dict / Period fields that are not
# differentiable.  Enzyme.make_zero produces invalid shadows for them and can
# corrupt the backward tape, triggering GPU segfaults.  Mark the whole type
# hierarchy inactive; clock/alarms are pure loop-control, not model state.
Enzyme.EnzymeRules.inactive_type(::Type{<:Clock})         = true
Enzyme.EnzymeRules.inactive_type(::Type{<:OneTimeAlarm})  = true
Enzyme.EnzymeRules.inactive_type(::Type{<:PeriodicAlarm}) = true

# ---------------------------------------------------------------------------
# Why no kernel argument is declared `@Const` (do not add it back)
# ---------------------------------------------------------------------------
# On CUDA, KernelAbstractions turns an `@Const(x)` argument into
# `Base.Experimental.Const` (ldg / `!invariant.load`). In reverse mode the
# KernelAbstractions Enzyme rule for GPU kernels (KA 0.9.48, Enzyme 0.13) does not
# store the values a kernel read from an `@Const` argument in the tape: the reverse
# kernel loads them again from device memory. If a later kernel launch overwrote
# the array in the meantime, the reverse kernel gets the new values and the
# gradient is wrong, with no error. The CPU backend is not affected (`@Const` is a
# no-op there). The model reuses scratch arrays all through a step (barotropic
# subcycle buffers, KPP and vertical-mixing work arrays, RK stages), so with
# `@Const` the GPU adjoints of the multilayer model were 1e-7 to 2x off while the
# CPU adjoints matched finite differences. Minimal reproducer (CUDA, reverse mode):
#
#     @kernel square!(y, @Const(x))     -> y[i] = x[i]^2
#     @kernel overwrite!(x, @Const(z))  -> x[i] = z[i]
#     f!(y, x, z) = (square!(...)(y, x); overwrite!(...)(x, z))
#     autodiff(Reverse, f!, Const, Duplicated(y, 1), Duplicated(x, 0), Duplicated(z, 0))
#
# gives dx = 2z on CUDA instead of 2x (CPU correct); without `@Const` both are
# correct. So no kernel in this package uses `@Const`. Without it the tape holds
# every value a kernel read and is larger: the GPU in-kernel malloc heap must be
# sized (`set_ad_device_heap!`, `ensure_ad_device_heap!`), otherwise the
# augmented-forward kernels fault with an illegal address. Removing `@Const` did not
# slow down the forward model on an A100.

# ---------------------------------------------------------------------------
# Shadows and forward mode of a whole model (src/forward/ad_support.jl)
# ---------------------------------------------------------------------------
import UnstructuredOceans: OceanModel

# Zero shadow of an OceanModel: separate zero arrays for Prog, Diag, Tend, dt,
# simTime, viscDel2 and every array of `physics` (the multilayer carry-over
# state, parameters and scratch each get their own shadow, so no adjoint is ever
# accumulated into a primal array); the mesh is aliased (inactive). Integer
# arrays (layer indices) are inactive and alias their primal (Enzyme.make_zero).
function UnstructuredOceans.ocn_init_shadows(model::OceanModel{TS}) where {TS}
    z(x) = x === nothing ? nothing : Enzyme.make_zero(x)
    return OceanModel(TS, z(model.Prog), z(model.Diag), z(model.Tend), model.Mesh, z(model.dt);
                      viscDel2=z(model.viscDel2), simTime=z(model.simTime),
                      physics=Enzyme.make_zero(model.physics))
end

# Forward-mode tangent of `nsteps` steps: d_model holds the seed on entry (e.g.
# a parameter entry of layered_params(d_model.physics.layered) set to 1) and the
# tangent of the final state on return.
function UnstructuredOceans.ocn_run_loop_fwd!(model::OceanModel, d_model::OceanModel, nsteps::Int)
    autodiff(Forward, UnstructuredOceans.ocn_run_loop_fwd!, Const, Duplicated(model, d_model),
             Const(nsteps))
    return nothing
end

# The C library pow (CLibm.c_pow, a ccall that Enzyme cannot see into) used by the
# CPU kernels for bitwise agreement with Omega: d/dx x^y = y x^(y-1),
# d/dy x^y = x^y log(x) (taken as 0 at x = 0, its limit for y > 0, instead of
# 0 * -Inf = NaN). On GPUs libm_pow is overlaid with the device pow and this rule
# is not used.
Enzyme.EnzymeRules.@easy_rule(UnstructuredOceans.CLibm.c_pow(x::Float64, y::Float64),
    @setup(),
    (y * UnstructuredOceans.CLibm.c_pow(x, y - 1.0), x == 0.0 ? 0.0 : Ω * log(x)))

end # module UnstructuredOceansEnzymeExt
