module UnstructuredOceansCUDAEnzymeExt

# Free each GPU kernel's Enzyme tape as soon as its reverse kernel has run.
#
# KernelAbstractions' Enzyme rules (ext/EnzymeCore08Ext.jl) allocate a per-thread tape
# array (`subtape`) for every augmented forward kernel launch and pass it to the
# reverse kernel, but never free it: it is released only when Julia's GC finalizes
# the CuArray. Julia's GC does not see GPU memory, so in a checkpointed adjoint every
# reverse step leaves its tapes behind (744 MiB per step on the QU180 tracer case)
# and the CUDA memory pool grows to the device limit (out-of-memory at 32-48 steps, or
# a slow GC near the limit) although the live memory is only the Revolve checkpoints.
#
# This method is more specific than KA's `reverse(::RevConfig, ::Const{<:Kernel}, ...)`
# (CUDA kernels only), calls KA's rule unchanged through `invoke`, and then frees the
# tape. KA's rule synchronizes the backend after the reverse kernel, and the tape is
# used by nothing else, so the results are unchanged.

using CUDA
using CUDA: CUDABackend
using Enzyme
import Enzyme: EnzymeCore
import Enzyme.EnzymeRules: reverse, RevConfig
import KernelAbstractions as KA

const _KA_REVERSE_SIG = Tuple{RevConfig, EnzymeCore.Const{<:KA.Kernel},
                              Type{<:EnzymeCore.Annotation}, Any, Vararg{Any}}

function reverse(config::RevConfig, func::EnzymeCore.Const{<:KA.Kernel{<:CUDABackend}},
                 RT::Type{<:EnzymeCore.Annotation}, tape, args::Vararg{Any, N};
                 ndrange = nothing, workgroupsize = nothing) where {N}
    res = invoke(reverse, _KA_REVERSE_SIG, config, func, RT, tape, args...;
                 ndrange, workgroupsize)
    subtape = tape[1]
    subtape isa CuArray && CUDA.unsafe_free!(subtape)
    return res
end

end # module UnstructuredOceansCUDAEnzymeExt
