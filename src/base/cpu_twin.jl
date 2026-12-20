#=
CPU twin of the GPU-restructured layered code.

The layered Omega kernels were restructured for GPUs: one thread per (level, column) with
2-D launches, unrolled neighbour and level loops. On the CPU that shape is slower with
many threads (KernelAbstractions' CPU scheduling) and its Enzyme reverse kernels crash under
garbage collection with several threads. On the CPU the model therefore runs the code of the
files before the restructuring (`src/cpu_base/`: the 1-D-kernel versions of these files,
i.e. ad-pr-phase2 3e5ffa2 plus every later change of the non-restructured line: Omega parity,
parity2, the Omega develop re-sync, FCTDerivative): the CPU results are bitwise those of that
line by construction. Any change to one of the twin files must go into both copies.

`twin_include(parent, newfiles, basefiles)` evaluates the current files (the GPU code) and
their base copies side by side in the same module:

- every function, kernel and constant the base copies define is renamed `name_cpu`
  (struct definitions, exports and method extensions of other modules' functions that do not
  involve a renamed name are dropped: those come from the current files);
- every *host* function defined in both (one that launches kernels, or calls such a function)
  is renamed `name_gpu` in the current files, and `name` becomes a wrapper that calls
  `name_gpu` when its arguments hold device arrays and `name_cpu` otherwise. The choice is made
  at compile time from the argument types (`_twin_gpu`), so it costs nothing at run time and
  Enzyme differentiates straight through it.

Kernels and scalar helpers keep their names (the GPU versions); tests that launch a kernel
directly run the GPU-shaped kernel, also on the CPU.
=#

using GPUArraysCore: AbstractGPUArray

# ---------------------------------------------------------------------------
# backend choice from argument types
# ---------------------------------------------------------------------------
# :gpu / :cpu when the type decides it, :none when it holds no array, :unknown when
# it cannot be decided from the type (abstract field types)
function _twin_kind(T, depth)
    T isa Type || return :none
    T <: AbstractGPUArray && return :gpu
    T <: Array && return :cpu
    T <: AbstractRange && return :none
    if T <: SubArray || T <: Base.ReshapedArray || T <: PermutedDimsArray
        return _twin_kind(T.parameters[end - (T <: SubArray ? 2 : 0)], depth)
    end
    T <: Number && return :none
    T <: Union{AbstractString, Symbol, Function, Type, Val, Nothing, Missing} && return :none
    isconcretetype(T) || return :unknown
    depth >= 5 && return :none
    isstructtype(T) || return :none
    unknown = false
    for i in 1:fieldcount(T)
        k = _twin_kind(fieldtype(T, i), depth + 1)
        (k === :gpu || k === :cpu) && return k
        k === :unknown && (unknown = true)
    end
    return unknown ? :unknown : :none
end

# run-time fallback for arguments whose type does not decide it
function _twin_gpu_rt(x, depth=0)
    x isa AbstractGPUArray && return true
    x isa Array && return false
    x isa SubArray && return _twin_gpu_rt(parent(x), depth)
    depth >= 5 && return false
    if x isa Tuple || x isa NamedTuple
        for y in x
            r = _twin_gpu_rt(y, depth + 1)
            r === nothing || return r
        end
        return nothing
    end
    (x isa Number || x isa AbstractString || x isa Symbol || x isa Function) && return nothing
    isstructtype(typeof(x)) || return nothing
    for i in 1:nfields(x)
        isdefined(x, i) || continue
        r = _twin_gpu_rt(getfield(x, i), depth + 1)
        r === nothing || return r
    end
    return nothing
end

"`true` when the arguments hold device arrays (the first array found decides)."
@generated function _twin_gpu(args...)
    for T in args
        k = _twin_kind(T, 0)
        k === :gpu && return :(true)
        k === :cpu && return :(false)
        k === :unknown && return :(_twin_gpu_rt_args(args) === true)
    end
    return :(false)
end
function _twin_gpu_rt_args(args)
    for a in args
        r = _twin_gpu_rt(a)
        r === nothing || return r
    end
    return false
end

# ---------------------------------------------------------------------------
# kernel launches of the GPU copies (compile time of Enzyme adjoints)
# ---------------------------------------------------------------------------
"""
    ka_launch!(kernel, args...; ndrange, workgroupsize)

Launch a KernelAbstractions kernel: `kernel(args...; ndrange, workgroupsize)`. Every kernel
launch of the GPU copies of the twin files goes through it (`twin_include` rewrites them).
Here it is that call and nothing else; the CUDA+Enzyme extension adds a method for CUDA
kernels with Enzyme rules whose primal and rule bodies keep the launch code out of Enzyme's
compilation (see `ext/UnstructuredOceansCUDAEnzymeExt.jl`): Enzyme compiles every
differentiated launch into a host thunk, and without this each thunk infers, code-generates
and optimises KernelAbstractions' and CUDA's launch code for that kernel again (~9 s per
kernel launch site on the overflow adjoint). Same kernels, same arguments, same order.
"""
@inline ka_launch!(kernel, args::Vararg{Any, N}; kwargs...) where {N} = (kernel(args...; kwargs...); nothing)

# a call argument that is the keyword `ndrange` (`ndrange=x`, or `; ndrange` / `; ndrange=x`)
_has_ndrange(a) = (a isa Expr && a.head === :kw && a.args[1] === :ndrange) ||
                  (a isa Expr && a.head === :parameters &&
                   any(b -> b === :ndrange || _has_ndrange(b), a.args))
# `f(args...; ndrange=...)` -> `ka_launch!(f, args...; ndrange=...)` everywhere in `ex`
# (call expressions only: signatures of method definitions are left as they are)
function _launch_rewrite(ex, KL)
    ex isa Expr || return ex
    if (ex.head === :function || ex.head === :(=) || ex.head === :->) && length(ex.args) >= 2 &&
       (ex.head === :-> || _is_call_sig(ex.args[1]))
        return Expr(ex.head, ex.args[1], Any[_launch_rewrite(a, KL) for a in ex.args[2:end]]...)
    end
    args = Any[_launch_rewrite(a, KL) for a in ex.args]
    if ex.head === :call && length(args) >= 2 && args[1] !== KL && any(_has_ndrange, args[2:end])
        f = args[1]; rest = args[2:end]
        params = filter(a -> a isa Expr && a.head === :parameters, rest)
        pos = filter(a -> !(a isa Expr && a.head === :parameters), rest)
        return Expr(:call, KL, params..., f, pos...)
    end
    return Expr(ex.head, args...)
end

# ---------------------------------------------------------------------------
# AST helpers
# ---------------------------------------------------------------------------
_strip_lnn(ex) = ex isa LineNumberNode

# the defined name of a definition expression (bare Symbol), or nothing
function _def_name(ex)
    ex isa Expr || return nothing
    if ex.head === :macrocall                       # @inline / @kernel / docstring / @generated
        for a in reverse(ex.args)
            a isa Expr && return _def_name(a)
        end
        return nothing
    end
    if ex.head === :function || (ex.head === :(=) && _is_call_sig(ex.args[1]))
        return _sig_name(ex.args[1])
    end
    if ex.head === :const
        a = ex.args[1]
        a isa Expr && a.head === :(=) && a.args[1] isa Symbol && return a.args[1]
    end
    return nothing
end
_is_call_sig(s) = s isa Expr && (s.head === :call || (s.head === :where && _is_call_sig(s.args[1])) ||
                                 (s.head === :(::) && _is_call_sig(s.args[1])))
function _sig_name(s)
    s isa Symbol && return s
    s isa Expr || return nothing
    s.head === :where && return _sig_name(s.args[1])
    s.head === :(::) && length(s.args) == 2 && return _sig_name(s.args[1])
    s.head === :call && return s.args[1] isa Symbol ? s.args[1] : nothing
    return nothing
end
_is_kernel(ex) = ex isa Expr && ex.head === :macrocall &&
    (ex.args[1] === Symbol("@kernel") || (ex.args[1] isa Expr && ex.args[1].head === :. &&
                                          ex.args[1].args[end] == QuoteNode(Symbol("@kernel")))) ||
    (ex isa Expr && ex.head === :macrocall && any(a -> _is_kernel(a), ex.args))
_is_struct(ex) = ex isa Expr && (ex.head === :struct || ex.head === :abstract ||
                                 (ex.head === :macrocall && any(_is_struct, ex.args)))
# name of a struct / abstract type definition
function _struct_name(ex)
    ex isa Expr || return nothing
    if ex.head === :macrocall
        for a in ex.args
            n = _struct_name(a); n === nothing || return n
        end
        return nothing
    end
    ex.head === :struct || ex.head === :abstract || return nothing
    t = ex.head === :struct ? ex.args[2] : ex.args[1]
    while t isa Expr
        t = t.args[1]                          # Name{T} <: Super -> Name{T} -> Name
    end
    return t isa Symbol ? t : nothing
end
_is_export(ex) = ex isa Expr && (ex.head === :export || ex.head === :public)

# does `ex` mention any symbol of `S`
_mentions(ex, S) = ex isa Symbol ? ex in S :
                   ex isa Expr ? any(a -> _mentions(a, S), ex.args) : false

# rename bare symbols of `R` everywhere in `ex`
_rename(ex, R::Dict{Symbol, Symbol}) = ex isa Symbol ? get(R, ex, ex) :
    ex isa Expr ? Expr(ex.head, (_rename(a, R) for a in ex.args)...) : ex

# rename only the defined name of a definition expression
function _rename_def(ex, R)
    ex isa Expr || return ex
    if ex.head === :macrocall
        return Expr(:macrocall, (a isa Expr ? _rename_def(a, R) : a for a in ex.args)...)
    end
    if ex.head === :function || ex.head === :(=)
        return Expr(ex.head, _rename_sig(ex.args[1], R), ex.args[2:end]...)
    end
    return ex
end
function _rename_sig(s, R)
    s isa Symbol && return get(R, s, s)
    s isa Expr || return s
    if s.head === :call
        return Expr(:call, _rename_sig(s.args[1], R), s.args[2:end]...)
    elseif s.head === :where || s.head === :(::)
        return Expr(s.head, _rename_sig(s.args[1], R), s.args[2:end]...)
    end
    return s
end

# statements of a parsed file (and the module expression, if the file is one module)
function _file_stmts(path)
    top = Meta.parseall(read(path, String); filename=path)
    stmts = [a for a in top.args]
    body = filter(a -> !(a isa LineNumberNode), stmts)
    if length(body) == 1 && body[1] isa Expr
        b = body[1]
        if b.head === :module
            return b.args[3].args, b
        elseif b.head === :macrocall && b.args[end] isa Expr && b.args[end].head === :module
            return b.args[end].args[3].args, b          # documented module: "doc" module X
        end
    end
    return stmts, nothing
end

# names whose definitions launch kernels (directly or through another such function)
function _host_functions(defs::Vector{Pair{Symbol, Any}})
    launches(ex) = ex isa Expr && ((ex.head === :kw && ex.args[1] === :ndrange) ||
                                   (ex.head === :(=) && ex.args[1] === :ndrange) ||
                                   any(launches, ex.args))
    host = Set{Symbol}(n for (n, ex) in defs if launches(ex))
    changed = true
    while changed
        changed = false
        for (n, ex) in defs
            n in host && continue
            if _mentions(ex, host)
                push!(host, n); changed = true
            end
        end
    end
    return host
end

"""
    twin_include(parent::Module, newfiles, basefiles)

Evaluate `newfiles` (GPU code) and `basefiles` (their pre-restructuring CPU code) in
`parent`, or, when the files are one module each (`module X ... end`, one new and one base
file), in that module. See the comment at the top of `cpu_twin.jl`.
"""
function twin_include(parent::Module, newfiles::Vector{String}, basefiles::Vector{String})
    foreach(Base.include_dependency, vcat(newfiles, basefiles))
    news = [_file_stmts(f) for f in newfiles]
    bases = [_file_stmts(f) for f in basefiles]
    modex = news[1][2]
    newstmts = reduce(vcat, first.(news))
    basestmts = reduce(vcat, first.(bases))

    # names defined by the base copies (functions, kernels, constants): renamed name_cpu
    structs = Set{Symbol}()
    for ex in vcat(newstmts, basestmts)
        n = _struct_name(ex); n === nothing || push!(structs, n)
    end
    basenames = Set{Symbol}()
    for ex in basestmts
        _is_struct(ex) && continue
        n = _def_name(ex); (n === nothing || n in structs) || push!(basenames, n)
    end
    # host functions defined in both: wrapped
    newdefs = Pair{Symbol, Any}[]
    for ex in newstmts
        _is_kernel(ex) && continue
        n = _def_name(ex); n === nothing || push!(newdefs, n => ex)
    end
    basedefs = Pair{Symbol, Any}[]
    for ex in basestmts
        _is_kernel(ex) && continue
        n = _def_name(ex); n === nothing || push!(basedefs, n => ex)
    end
    host = setdiff(intersect(union(_host_functions(newdefs), _host_functions(basedefs)),
                             Set(first.(newdefs)), Set(first.(basedefs))), structs)

    Rcpu = Dict{Symbol, Symbol}(n => Symbol(n, :_cpu) for n in basenames)
    Rgpu = Dict{Symbol, Symbol}(n => Symbol(n, :_gpu) for n in host)

    out = Any[]
    KL = GlobalRef(@__MODULE__, :ka_launch!)
    for ex in newstmts
        n = _def_name(ex)
        ex = _is_kernel(ex) ? ex : _launch_rewrite(ex, KL)      # GPU copies: launches via ka_launch!
        push!(out, (n !== nothing && n in host) ? _rename_def(ex, Rgpu) : ex)
    end
    for ex in basestmts
        (ex isa LineNumberNode) && (push!(out, ex); continue)
        (_is_struct(ex) || _is_export(ex)) && continue
        n = _def_name(ex)
        n !== nothing && n in structs && continue          # constructors: from the new files
        if n === nothing && ex isa Expr && (ex.head === :function || ex.head === :(=) ||
                                            ex.head === :macrocall)
            # a method of another module's function: keep it only if it involves a renamed name
            _mentions(ex, basenames) || continue
        end
        push!(out, _rename(ex, Rcpu))
    end
    for n in sort!(collect(host))
        g = Symbol(n, :_gpu); c = Symbol(n, :_cpu)
        push!(out, :(@inline $n(args...; kwargs...) =
                         $(_twin_gpu)(args...) ? $g(args...; kwargs...) : $c(args...; kwargs...)))
    end

    if modex === nothing
        for ex in out
            Core.eval(parent, ex)
        end
    else
        if modex.head === :module
            m = Expr(:module, modex.args[1], modex.args[2], Expr(:block, out...))
        else
            mx = modex.args[end]
            m = Expr(:macrocall, modex.args[1:end-1]...,
                     Expr(:module, mx.args[1], mx.args[2], Expr(:block, out...)))
        end
        Core.eval(parent, m)
    end
    return sort!(collect(host))
end
