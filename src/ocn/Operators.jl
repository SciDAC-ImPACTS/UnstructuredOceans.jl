using KernelAbstractions

"""
    static_foreach(f, Val(N), args...)

Call `f(1, args...)`, ..., `f(N, args...)` as straight-line code (the loop is
unrolled when the function is generated, before any LLVM pass runs). For loops in
GPU kernels whose iterations need values in Enzyme's reverse pass: a loop that is
still a loop when Enzyme differentiates the kernel gets its per-iteration cache in a
buffer that every thread allocates with device `malloc` in the augmented forward
kernel, which made those kernels ~10^4 times slower than the primal kernel. A static
bound alone (`for i in 1:N` with `N` from a `Val`) does not prevent this unless LLVM
fully unrolls the loop first, which it does not do for longer loops or loops with an
inner loop. Unrolled, the cache is a few scalars in the per-thread tape.

`f` should be a top-level function that gets every array as an argument: a closure
that captures active and inactive arrays together fails in Enzyme (mismatched
activity of the closure's fields).
"""
@generated function static_foreach(f::F, ::Val{N}, args::Vararg{Any, M}) where {F, N, M}
    calls = [:(f($i, args...)) for i in 1:N]
    return quote
        Base.@_inline_meta
        $(calls...)
        return nothing
    end
end

"""
    static_reduce(f, init, Val(N), args...) -> acc

`acc = f(1, init, args...)`, then `acc = f(i, acc, args...)` for i = 2..N, as
straight-line code: a fold whose loop must not survive into Enzyme (see
[`static_foreach`](@ref)). Same order of operations as the loop.
"""
@generated function static_reduce(f::F, init, ::Val{N}, args::Vararg{Any, M}) where {F, N, M}
    steps = [:(acc = f($i, acc, args...)) for i in 1:N]
    return quote
        Base.@_inline_meta
        acc = init
        $(steps...)
        return acc
    end
end

"""
    maybe_static_reduce(f, init, Val(N), Val(unroll), args...)

`static_reduce(f, init, Val(N), args...)` when `unroll` is `true`, otherwise the
same reduction as an ordinary loop (`acc = f(i, acc, args...)` for `i = 1:N`).
For kernels where the unrolled form is needed on GPUs (Enzyme's malloc'd loop
cache) but costs time in the CPU adjoint; pass `Val(KernelAbstractions.isgpu(backend))`.
Both forms perform the same operations in the same order.
"""
@inline maybe_static_reduce(f::F, init, ::Val{N}, ::Val{true}, args::Vararg{Any, M}) where {F, N,
                            M} =
    static_reduce(f, init, Val(N), args...)
@inline function maybe_static_reduce(f::F, init, ::Val{N}, ::Val{false},
                                     args::Vararg{Any, M}) where {F, N, M}
    acc = init
    for i in 1:N
        acc = f(i, acc, args...)
    end
    return acc
end

"""
    maybe_static_foreach(f, Val(N), Val(unroll), args...)

`static_foreach(f, Val(N), args...)` when `unroll` is `true`, otherwise an
ordinary loop calling `f(i, args...)` for `i = 1:N` (see
[`maybe_static_reduce`](@ref)).
"""
@inline maybe_static_foreach(f::F, ::Val{N}, ::Val{true}, args::Vararg{Any, M}) where {F, N, M} =
    static_foreach(f, Val(N), args...)
@inline function maybe_static_foreach(f::F, ::Val{N}, ::Val{false},
                                      args::Vararg{Any, M}) where {F, N, M}
    for i in 1:N
        f(i, args...)
    end
    return nothing
end

"""
    unroll_on(x) -> Val(true) | Val(false)

`Val(false)` for a host `Array` (or a view of one), else `Val(true)`: inside a kernel, whether the
loops of [`maybe_static_reduce`](@ref) / [`maybe_static_foreach`](@ref) are
unrolled (device arrays: GPU) or kept as loops (CPU, where the unrolled form
makes Enzyme's reverse kernels slower). Decided at compile time from the
argument's type, so the kernels need no extra argument.
"""
@inline unroll_on(::Array) = Val(false)
@inline unroll_on(x::SubArray) = unroll_on(parent(x))   # views of host arrays: CPU
@inline unroll_on(::Any) = Val(true)

"""
    column_wg(n) -> (n, m)

Workgroup shape of a one-thread-per-(level, column) launch over an `(n, nColumns)`
range (the level index fastest, as in the `(nLevels, nColumns)` field layout):
`n` levels times `m = max(1, 256 ÷ n)` columns per workgroup.
"""
column_wg(n::Integer) = (Int(n), max(1, 256 ÷ Int(n)))

@doc raw"""
    DivergenceOnCell()

```math
\left[ \nabla \cdot \bm{F} \right]_i = \frac{1}{A}
                                       \sum_{e \in \rm{EC(i)}}
                                       n_{\rm e,i} F_{\rm e} l_{\rm e}
```
"""
@kernel function DivergenceOnCell_P1(temp, VecEdge, dvEdge, nEdges)

    iEdge, k = @index(Global, NTuple)
    if iEdge < nEdges + 1
        @inbounds temp[k,iEdge] = VecEdge[k,iEdge] * dvEdge[iEdge]
    end
    # @synchronize()
end

@kernel function DivergenceOnCell_P2(DivCell,
                                     VecEdge,
                                     edgesOnCell,
                                     edgeSignOnCell,
                                     areaCell,
                                     ::Val{maxEdges}) where {maxEdges}

    iCell, k = @index(Global, NTuple)

    DivCell[k,iCell] = 0.0

    for i in 1:maxEdges
        @inbounds iEdge = edgesOnCell[i,iCell]
        if iEdge != 0
            @inbounds DivCell[k,iCell] -= VecEdge[k,iEdge] * edgeSignOnCell[i,iCell]
        end
    end

    DivCell[k,iCell] = DivCell[k,iCell] / areaCell[iCell]
end

@doc raw"""
    DivergenceOnCell!(DivCell, VecEdge, temp, Mesh; nthreads=DEFAULT_NTHREADS)

Compute the TRiSK discrete divergence of an edge-normal vector field `VecEdge`,
writing the per-cell result into `DivCell` (`temp` is edge-sized scratch):

```math
\left[ \nabla \cdot \bm{F} \right]_i = \frac{1}{A_i}
    \sum_{e \in \mathrm{EC}(i)} n_{e,i}\, F_e\, l_e
```

The sum is over the edges of cell ``i``, with ``A_i`` the cell area, ``l_e`` the
edge length, and ``n_{e,i}`` the edge sign. Launched as KernelAbstractions
kernels on the backend of `DivCell`.
"""
function DivergenceOnCell!(DivCell, VecEdge, temp, Mesh::Mesh; nthreads=DEFAULT_NTHREADS)
    backend = KernelAbstractions.get_backend(DivCell)
    @unpack HorzMesh, VertMesh = Mesh    
    @unpack PrimaryCells, DualCells, Edges = HorzMesh
    
    @unpack nVertLevels = VertMesh 
    @unpack dvEdge, nEdges = Edges
    @unpack nCells, nEdgesOnCell = PrimaryCells
    @unpack edgesOnCell, edgeSignOnCell, areaCell = PrimaryCells
    
    kernel1! = DivergenceOnCell_P1(backend, nthreads)
    kernel2! = DivergenceOnCell_P2(backend, nthreads)
    
    kernel1!(temp, VecEdge, dvEdge, nEdges, ndrange=(nEdges, nVertLevels))
    
    kernel2!(DivCell,
             temp,
             edgesOnCell,
             edgeSignOnCell,
             areaCell,
             Val(size(edgesOnCell, 1)),   # maxEdges as a compile-time constant
             ndrange=(nCells, nVertLevels))
end

@doc raw"""
    GradientOnEdge()

```math
\left[ \nabla h \right]_e = \frac{1}{d_e} \sum_{i\in \rm{CE(e)}} -n_{\rm e,i} h_{\rm i}
```
    
"""
@kernel function GradientOnEdge(GradEdge,
                                ScalarCell,
                                cellsOnEdge,
                                dcEdge,
                                boundaryEdge)
    iEdge, k = @index(Global, NTuple)

    if boundaryEdge[iEdge] != 1
        @inbounds @private jCell1 = cellsOnEdge[1,iEdge]
        @inbounds @private jCell2 = cellsOnEdge[2,iEdge]

        @inbounds GradEdge[k, iEdge] = (ScalarCell[k, jCell2] - ScalarCell[k, jCell1]) / dcEdge[iEdge]
    end

    # @synchronize()
end

@doc raw"""
    GradientOnEdge!(grad, hᵢ, Mesh; workgroupsize=DEFAULT_NTHREADS)

Compute the TRiSK discrete gradient of a cell-centered scalar `hᵢ`, writing the
edge-normal result into `grad`:

```math
\left[ \nabla h \right]_e = \frac{h_{i_2(e)} - h_{i_1(e)}}{d_e}
```

where ``i_1(e), i_2(e)`` are the two cells adjacent to edge ``e`` and ``d_e`` the
distance between their centers. Boundary edges are skipped. Launched as a
KernelAbstractions kernel on the backend of `grad`.
"""
function GradientOnEdge!(grad, hᵢ, Mesh::Mesh; workgroupsize=DEFAULT_NTHREADS)
    backend = KA.get_backend(grad)
    @unpack HorzMesh, VertMesh = Mesh

    @unpack Edges = HorzMesh
    @unpack nVertLevels = VertMesh
    @unpack nEdges, dcEdge, cellsOnEdge, boundaryEdge = Edges

    kernel! = GradientOnEdge(backend)

    kernel!(grad,
            hᵢ,
            cellsOnEdge,
            dcEdge,
            boundaryEdge,
            workgroupsize=workgroupsize,
            ndrange=(nEdges, nVertLevels))
end

@kernel function CurlOnVertex(CurlVertex,
                              VecEdge,
                              edgesOnVertex,
                              dcEdge,
                              edgeSignOnVertex,
                              areaTriangle,
                              ::Val{vertexDegree}) where {vertexDegree}

    iVertex, k = @index(Global, NTuple)

    CurlVertex[k, iVertex] = 0.0

    @inbounds @private invAreaTriangle = 1.0 / areaTriangle[iVertex]

    for j in 1:vertexDegree
        @inbounds @private iEdge = edgesOnVertex[j, iVertex]

        if iEdge != 0
            @inbounds CurlVertex[k, iVertex] += dcEdge[iEdge] *
                                                invAreaTriangle *
                                                VecEdge[k, iEdge] *
                                                edgeSignOnVertex[j, iVertex]
        end
    end

    # @synchronize()
end

@doc raw"""
    CurlOnVertex!(CurlVertex, VecEdge, Mesh; nthreads=DEFAULT_NTHREADS)

Compute the TRiSK discrete curl (relative vorticity) of an edge-normal vector
field `VecEdge` at dual-mesh vertices, writing the result into `CurlVertex`:

```math
\left[ \nabla \times \bm{v} \right]_v = \frac{1}{A_v}
    \sum_{e \in \mathrm{EV}(v)} t_{e,v}\, v_e\, d_e
```

where the sum is over the edges meeting at vertex ``v``, ``A_v`` is the dual
triangle area, ``d_e`` the cell-center distance, and ``t_{e,v}`` the edge sign.
Missing (boundary) edges are guarded. Launched as a KernelAbstractions kernel on
the backend of `CurlVertex`.
"""
function CurlOnVertex!(CurlVertex, VecEdge, Mesh::Mesh; nthreads=DEFAULT_NTHREADS)
    backend = KA.get_backend(CurlVertex)
    @unpack HorzMesh, VertMesh = Mesh

    @unpack nVertLevels, maxLevelVertex = VertMesh
    @unpack DualCells, Edges = HorzMesh

    @unpack nEdges, dcEdge = Edges
    @unpack nVertices, vertexDegree = DualCells
    @unpack areaTriangle, edgeSignOnVertex, edgesOnVertex = DualCells

    kernel!  = CurlOnVertex(backend, nthreads)
    
    kernel!(CurlVertex,
            VecEdge,
            edgesOnVertex,
            dcEdge,
            edgeSignOnVertex,
            areaTriangle,
            Val(vertexDegree),
            ndrange=(nVertices, nVertLevels))
end

function interpolateCell2Edge!(edgeValue, cellValue, Mesh::Mesh; nthreads=DEFAULT_NTHREADS)
    backend = KA.get_backend(edgeValue)
    @unpack HorzMesh, VertMesh = Mesh
    @unpack Edges = HorzMesh

    @unpack nVertLevels = VertMesh
    @unpack nEdges, cellsOnEdge, boundaryEdge = Edges

    kernel!  = interpolateCell2Edge(backend, nthreads)

    kernel!(edgeValue,
            cellValue,
            cellsOnEdge,
            boundaryEdge,
            nEdges,
            ndrange=(nEdges, nVertLevels))
end

@kernel function interpolateCell2Edge(edgeValue,
                                      cellValue,
                                      cellsOnEdge,
                                      boundaryEdge,
                                      arrayLength)
    # 2-D launch over (nEdges, nVertLevels) — mirrors DivergenceOnCell! so the
    # cell→edge average is computed at every vertical level, not just the surface.
    iEdge, k = @index(Global, NTuple)

    if iEdge < arrayLength + 1
        if boundaryEdge[iEdge] != 1
            @inbounds @private iCell1 = cellsOnEdge[1,iEdge]
            @inbounds @private iCell2 = cellsOnEdge[2,iEdge]

            @inbounds edgeValue[k, iEdge] = 0.5 * (cellValue[k, iCell1] +
                                                    cellValue[k, iCell2])
        end
    end

    # @synchronize()
end

"""
    ZeroOutVector!(vector, arrayLength)

KernelAbstractions kernel that zeros the first `arrayLength` entries of `vector`
along its second dimension, at every vertical level. Used to clear tendency
accumulators before summing contributions. Construct for a backend with
`ZeroOutVector!(backend, nthreads)` and launch with a 2-D `ndrange`
`(arrayLength, nVertLevels)`.
"""
@kernel function ZeroOutVector!(tendNormalVelocity, arrayLength)
    j, k = @index(Global, NTuple)
    if j < arrayLength + 1
        tendNormalVelocity[k, j] = 0.0
    end
    # @synchronize()
end