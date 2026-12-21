module UnstructuredOceansCUDAEnzymeExt

# Enzyme reverse-mode rules for KernelAbstractions kernels on CUDA, with less host work
# per launch than KA's generic GPU rules (KA 0.9.48, ext/EnzymeCore08Ext.jl), which this
# module replaces for `Kernel{CUDABackend}` (more specific methods; KA's rules are still
# used for every other backend).
#
# Same device code as KA's rules: the augmented forward and reverse kernels are KA's own
# `gpu_aug_fwd` / `gpu_rev` with KA's tape type, so the gradients are unchanged. What
# differs is host-side only:
#
# 1. Tape type cache. KA's `augmented_primal` calls `EnzymeCore.tape_type(job, ...)` on
#    every launch. That builds a GPU interpreter, a method instance and a compiler job and
#    hashes them for Enzyme's own cache (a few ms per launch; perf_3d: about 5.8 ms of host
#    time per kernel launch on the 16-column kpp_ss case, which made that adjoint host
#    bound). Here the tape type is cached by the launch's types (mode, kernel function,
#    context, device argument types): one `Dict` lookup per launch after the first.
# 2. No host synchronisation after each reverse kernel. KA's `reverse` calls
#    `synchronize(backend)` after every reverse launch, so the host waits for every kernel
#    of the reverse sweep and cannot queue the next launch meanwhile. All launches, tape
#    allocations and frees go to the task's stream in program order, so nothing needs the
#    wait: a host read of device memory synchronises as before.
# 3. The tape is freed as soon as its reverse kernel is queued (`CUDA.unsafe_free!`, a
#    stream-ordered free). KA never frees it: it stays in the CUDA pool until Julia's GC
#    finalizes it (perf_sw fix C; ka_tape_mwe/ISSUE.md).
#
# `ka_rules_fast!(false)` switches back to KA's rules (plus the tape free of 3), for
# comparisons; the default is on.
#
# At the end: a corrected Enzyme *forward*-mode rule for derived CuArrays (contiguous views,
# reshapes), whose shadow CUDA.jl builds on the primal memory.

using CUDA
using CUDA: CUDABackend
using Enzyme
import Enzyme: EnzymeCore
import Enzyme.EnzymeRules: augmented_primal, reverse, RevConfig, overwritten, AugmentedReturn, FwdConfig
import KernelAbstractions as KA
import UnstructuredOceans

const _KA_AUG_SIG = Tuple{RevConfig, EnzymeCore.Const{<:KA.Kernel}, Type{EnzymeCore.Const{Nothing}},
                          Vararg{Any}}
const _KA_REVERSE_SIG = Tuple{RevConfig, EnzymeCore.Const{<:KA.Kernel},
                              Type{<:EnzymeCore.Annotation}, Any, Vararg{Any}}

const FAST = Ref(true)
"""
    ka_rules_fast!(on::Bool)

Use this module's CUDA kernel rules (`true`, default) or KernelAbstractions' own rules
(`false`) for Enzyme reverse mode. Gradients are the same either way.
"""
ka_rules_fast!(on::Bool) = (FAST[] = on; nothing)

# KA's Enzyme extension (gpu_aug_fwd, gpu_rev, the KA device functions this module launches)
const KAE = Ref{Module}()
function __init__()
    m = Base.get_extension(KA, :EnzymeExt)
    m === nothing && error("UnstructuredOceansCUDAEnzymeExt: KernelAbstractions' Enzyme extension is not loaded")
    KAE[] = m
    return nothing
end

# tape type per (Mode, FT, ctxTy, device argument types). Unlike Enzyme's own tape cache
# (keyed by the compiler job, which includes the world age, so that every method definition,
# including those made while compiling, invalidates it and the next adjoint re-derives every
# kernel's tape type), this one is keyed by types only. Redefining a kernel (or a function it
# calls) in a running session therefore needs `ka_rules_clear!()`.
const TAPE_TYPES = Dict{Any, Any}()
const TAPE_LOCK = ReentrantLock()
"Empty the tape type cache of the CUDA kernel rules (after redefining a kernel)."
ka_rules_clear!() = (lock(() -> empty!(TAPE_TYPES), TAPE_LOCK); nothing)

function _tape_type(kernel, Mode, FT, ctxTy, args::Vararg{Any, N}) where {N}
    dev_TT = map(a -> Core.Typeof(KA.argconvert(kernel, a)), args)
    key = Tuple{typeof(Mode), FT, ctxTy, dev_TT...}
    lock(TAPE_LOCK)
    try
        T = get(TAPE_TYPES, key, nothing)
        if T === nothing
            job = EnzymeCore.compiler_job_from_backend(KA.backend(kernel), typeof(() -> return), Tuple{})
            T = EnzymeCore.tape_type(job, Mode, FT, EnzymeCore.Const{Nothing}, EnzymeCore.Const{ctxTy}, dev_TT...)
            TAPE_TYPES[key] = T
        end
        return T
    finally
        unlock(TAPE_LOCK)
    end
end

_split_mode(config, ::Val{MB}) where {MB} =
    Enzyme.EnzymeRules.set_config(EnzymeCore.ReverseSplitModified(EnzymeCore.ReverseSplitWithPrimal, Val(MB)), config)

function augmented_primal(config::RevConfig, func::EnzymeCore.Const{<:KA.Kernel{<:CUDABackend}},
                          RT::Type{EnzymeCore.Const{Nothing}}, args::Vararg{Any, N};
                          ndrange = nothing, workgroupsize = nothing) where {N}
    FAST[] || return invoke(augmented_primal, _KA_AUG_SIG, config, func, RT, args...;
                            ndrange, workgroupsize)
    kernel = func.val
    f = kernel.f
    for a in args
        a isa EnzymeCore.Active && error("Active kernel arguments not supported on GPU")
    end
    ndrange, workgroupsize, iterspace, dynamic = KA.launch_config(kernel, ndrange, workgroupsize)
    ctx = KA.mkcontext(kernel, ndrange, iterspace)
    ctxTy = Core.Typeof(ctx)
    MB = (overwritten(config)[1], false, overwritten(config)[2:end]...)
    Mode = _split_mode(config, Val(MB))
    FT = EnzymeCore.Const{Core.Typeof(f)}
    TapeType = _tape_type(kernel, Mode, FT, ctxTy, args...)
    n = ndrange === nothing ? length(KA.blocks(iterspace)) * length(KA.workitems(iterspace)) : prod(ndrange)
    subtape = KA.allocate(KA.backend(kernel), TapeType, n)
    aug_kernel = similar(kernel, KAE[].gpu_aug_fwd)
    aug_kernel(f, Mode, subtape, Val(TapeType), args...; ndrange, workgroupsize)
    arg_refs = ntuple(_ -> nothing, Val(N))
    return AugmentedReturn{Nothing, Nothing, Any}(nothing, nothing, (subtape, arg_refs, TapeType))
end

function reverse(config::RevConfig, func::EnzymeCore.Const{<:KA.Kernel{<:CUDABackend}},
                 RT::Type{<:EnzymeCore.Annotation}, tape, args::Vararg{Any, N};
                 ndrange = nothing, workgroupsize = nothing) where {N}
    subtape, arg_refs, TapeType = tape
    if !FAST[]
        res = invoke(reverse, _KA_REVERSE_SIG, config, func, RT, tape, args...;
                     ndrange, workgroupsize)
        subtape isa CuArray && CUDA.unsafe_free!(subtape)
        return res
    end
    kernel = func.val
    f = kernel.f
    MB = (overwritten(config)[1], false, overwritten(config)[2:end]...)
    Mode = _split_mode(config, Val(MB))
    rev_kernel = similar(kernel, KAE[].gpu_rev)
    rev_kernel(f, Mode, subtape, Val(TapeType), args...; ndrange, workgroupsize)
    subtape isa CuArray && CUDA.unsafe_free!(subtape)   # stream-ordered: after the reverse kernel
    return ntuple(_ -> nothing, Val(N))
end

# ---------------------------------------------------------------------------
# Forward mode: shadow of a derived CuArray
# ---------------------------------------------------------------------------
# A contiguous `view` or a `reshape` of a CuArray is a new CuArray on the same memory
# (GPUArrays.derive -> `CuArray{T,N}(copy(a.data), dims; maxsize, offset)`). CUDA.jl's
# Enzyme forward rule for that constructor (CUDACore 6.4.2, ext/EnzymeCoreExt.jl,
# `forward(config, ::Const{Type{<:CuArray}}, RT, uval::Annotation{<:DataRef}, ...)`)
# builds the shadow on the primal's DataRef (`uval.val`), so the shadow of the derived
# array *is* the primal memory: the tangent of anything computed from it picks up the
# primal values (`y = x + view(K, 1:1)[1] t` with all shadows zero gives dy = K[1] t).
# Its reverse-mode rule (augmented_primal) uses `uval.dval` and is correct. The RK4
# stepper reads its coefficients through `view(P.coef, j:j)`, so GPU forward-mode
# tangents of RungeKutta4 runs were wrong (release/fix REPORT, P1; MWE
# release/fix/scripts/mwe_view2.jl). This more specific method (a `Duplicated` DataRef,
# width 1) builds the shadow on the shadow's DataRef, as the reverse rule does. It can
# be removed once CUDA.jl's forward rule uses `uval.dval`.
const _DataRef = CUDA.CUDACore.DataRef

function EnzymeCore.EnzymeRules.forward(config::EnzymeCore.EnzymeRules.FwdConfigWidth{1},
                                        ofn::EnzymeCore.Const{Type{CT}}, ::Type{RT},
                                        uval::EnzymeCore.Duplicated{DR}, args...;
                                        kwargs...) where {CT <: CuArray, DR <: _DataRef, RT}
    primargs = map(a -> a.val, args)
    if EnzymeCore.EnzymeRules.needs_primal(config) && EnzymeCore.EnzymeRules.needs_shadow(config)
        return EnzymeCore.Duplicated(ofn.val(uval.val, primargs...; kwargs...),
                                     ofn.val(uval.dval, primargs...; kwargs...))
    elseif EnzymeCore.EnzymeRules.needs_shadow(config)
        return ofn.val(uval.dval, primargs...; kwargs...)
    elseif EnzymeCore.EnzymeRules.needs_primal(config)
        return ofn.val(uval.val, primargs...; kwargs...)
    end
    return nothing
end

# ---------------------------------------------------------------------------------------------
# ka_launch! (src/base/cpu_twin.jl): the launches of the GPU code. Enzyme compiles each
# differentiated call into a host thunk: one per dynamically dispatched launch (most launch
# sites: workgroup sizes and Val sizes are run-time values), and the step's thunk for the
# static ones. Inference and code generation of a call include the callee's primal body even
# when a rule replaces it, so a plain `kernel(args...)` launch costs every thunk KA's and CUDA's
# launch code for that kernel (~9 s per launch site on the overflow adjoint, ~0.1 s with the
# method below; `release/compile` REPORT). Under Enzyme (`within_autodiff()`, a constant true
# in Enzyme's interpreter and false otherwise) the primal hides the launch behind an inference
# barrier, and the rules call the kernel rules above through barriers: the launch code is
# compiled once per kernel signature by Julia's JIT. Outside Enzyme the launch is
# the direct call. Kernels, arguments, tapes and launch order are those of the rules above.
@inline function UnstructuredOceans.ka_launch!(kernel::KA.Kernel{<:CUDABackend}, args::Vararg{Any, N};
                                               ndrange = nothing, workgroupsize = nothing) where {N}
    if Enzyme.within_autodiff()
        Base.inferencebarrier(_launch_dyn)(kernel, ndrange, workgroupsize, args...)
    else
        kernel(args...; ndrange, workgroupsize)
    end
    return nothing
end
_launch_dyn(kernel, ndrange, workgroupsize, args...) = (kernel(args...; ndrange, workgroupsize); nothing)

# The rules of a ka_launch! call are those of the kernel call above (`augmented_primal` /
# `reverse` for `Const{<:KA.Kernel{<:CUDABackend}}`), called through an inference barrier with
# the kernel call's config: overwritten(config) of ka_launch!(kernel, args...) is
# (ka_launch!, kernel, args...), of kernel(args...) it is (kernel, args...).
_kernel_config(::RevConfig{NP, NS, W, OW, RA, SZ}) where {NP, NS, W, OW, RA, SZ} =
    RevConfig{NP, NS, W, Base.tail(OW), RA, SZ}()
# (positional, arguments as one tuple: the barrier's dynamic dispatch stays a plain
# 5-argument call, no keyword call or splat at run time)
_kl_aug(config, kernel, ndrange, workgroupsize, args) =
    augmented_primal(config, kernel, EnzymeCore.Const{Nothing}, args...; ndrange, workgroupsize).tape
_kl_rev(config, kernel, tape, ndrange, workgroupsize, args) =
    (reverse(config, kernel, EnzymeCore.Const{Nothing}, tape, args...; ndrange, workgroupsize); nothing)

function augmented_primal(config::RevConfig, ::EnzymeCore.Const{typeof(UnstructuredOceans.ka_launch!)},
                          ::Type{EnzymeCore.Const{Nothing}},
                          kernel::EnzymeCore.Const{<:KA.Kernel{<:CUDABackend}}, args::Vararg{Any, N};
                          ndrange = nothing, workgroupsize = nothing) where {N}
    tape = Base.inferencebarrier(_kl_aug)(_kernel_config(config), kernel, ndrange, workgroupsize, args)
    return AugmentedReturn{Nothing, Nothing, Any}(nothing, nothing, tape)
end

function reverse(config::RevConfig, ::EnzymeCore.Const{typeof(UnstructuredOceans.ka_launch!)},
                 ::Type{<:EnzymeCore.Annotation}, tape,
                 kernel::EnzymeCore.Const{<:KA.Kernel{<:CUDABackend}}, args::Vararg{Any, N};
                 ndrange = nothing, workgroupsize = nothing) where {N}
    Base.inferencebarrier(_kl_rev)(_kernel_config(config), kernel, tape, ndrange, workgroupsize, args)
    return ntuple(_ -> nothing, Val(N + 1))
end


# Forward mode: KernelAbstractions' forward rule of the kernel call, through a barrier.
_kl_fwd(config, kernel, ndrange, workgroupsize, args) =
    (Enzyme.EnzymeRules.forward(config, kernel, EnzymeCore.Const{Nothing}, args...; ndrange, workgroupsize); nothing)

function Enzyme.EnzymeRules.forward(config::FwdConfig, ::EnzymeCore.Const{typeof(UnstructuredOceans.ka_launch!)},
                                    ::Type{EnzymeCore.Const{Nothing}},
                                    kernel::EnzymeCore.Const{<:KA.Kernel{<:CUDABackend}}, args::Vararg{Any, N};
                                    ndrange = nothing, workgroupsize = nothing) where {N}
    Base.inferencebarrier(_kl_fwd)(config, kernel, ndrange, workgroupsize, args)
    return nothing
end

end # module UnstructuredOceansCUDAEnzymeExt
