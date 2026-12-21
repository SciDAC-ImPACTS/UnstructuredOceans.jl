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

using CUDA
using CUDA: CUDABackend
using Enzyme
import Enzyme: EnzymeCore
import Enzyme.EnzymeRules: augmented_primal, reverse, RevConfig, overwritten, AugmentedReturn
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

end # module UnstructuredOceansCUDAEnzymeExt
