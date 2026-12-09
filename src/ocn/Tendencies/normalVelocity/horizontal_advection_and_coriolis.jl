"""
methods for calculating tendencies from the horizontal advection and
coriolis force using KernelAbstractions
"""

# might need some help determining the way to abstract the vorticity options
abstract type Coriolis end

# define the supported coriolis formulations to dispatch on
abstract type linearCoriolis <: Coriolis end

# No Coriolis/advection term: the base tendency of the split-explicit stepper when
# the momentum scheme is `linearCoriolis` (the stepper adds Σ w f u itself).
abstract type noCoriolis <: Coriolis end

horizontal_advection_and_coriolis_tendency!(Tend, Prog, Diag, Mesh, ::Type{noCoriolis};
                                            nthreads=DEFAULT_NTHREADS) = nothing

function horizontal_advection_and_coriolis_tendency!(Tend::TendencyVars,
                                                     Prog::PrognosticVars,
                                                     Diag::DiagnosticVars,
                                                     Mesh::Mesh,
                                                     ::Type{linearCoriolis};
                                                     nthreads=DEFAULT_NTHREADS)
    backend = KA.get_backend(Tend.tendNormalVelocity)

    @unpack HorzMesh, VertMesh = Mesh    
    @unpack PrimaryCells, DualCells, Edges = HorzMesh

    @unpack maxLevelEdge = VertMesh 
    @unpack nEdges, nEdgesOnEdge = Edges
    @unpack weightsOnEdge, fᵉ, cellsOnEdge, edgesOnEdge, boundaryEdge = Edges

    # get the current timelevel of normalVelocity
    normalVelocity = Prog.normalVelocity[end]
    # unpack the normal velocity tendency term
    @unpack tendNormalVelocity = Tend 
    
    kernel!  = coriolis_force_tendency_kernel!(backend, nthreads)
    kernel!(tendNormalVelocity,
            normalVelocity,
            fᵉ, 
            nEdgesOnEdge, 
            edgesOnEdge,
            maxLevelEdge.Top,
            weightsOnEdge,
            boundaryEdge,
            Val(size(edgesOnEdge, 2)),   # maxEdgesOnEdge (edge-major: neighbour dim is 2)
            Val(VertMesh.nVertLevels),   # static vertical bound
            ndrange = nEdges)

    # pack the tendecy pack into the struct for further computation
    @pack! Tend = tendNormalVelocity
end

@kernel function coriolis_force_tendency_kernel!(tendency,
                                                 normalVelocity,
                                                 fᵉ,
                                                 nEdgesOnEdge,
                                                 edgesOnEdge,
                                                 maxLevelEdgeTop,
                                                 weightsOnEdge,
                                                 boundaryEdge,
                                                 ::Val{maxEdgesOnEdge},
                                                 ::Val{nVertLevels}) where {maxEdgesOnEdge, nVertLevels}
    
    # global indices over nEdges
    iEdge = @index(Global, Linear)

    # maxLevelEdgeTop[iEdge] is invariant across the neighbour loop — load it once.
    @inbounds nLevels = maxLevelEdgeTop[iEdge]

    # edgesOnEdge / weightsOnEdge are stored EDGE-MAJOR ([iEdge, i]) so that, with the
    # thread index iEdge as the leading (unit-stride) dimension, a warp's reads of a
    # fixed neighbour i are contiguous and coalesce into few cache lines (see the layout
    # note in read_edge_info). Indexing them [i, iEdge] here would reintroduce the strided,
    # L2-spilling access that made this kernel scale super-linearly on the GPU.
    # No Coriolis tendency on wall edges (no-normal-flow), as in the other velocity tendencies.
    @inbounds isWall = boundaryEdge[iEdge] == 1
    # The neighbour loop is unrolled at compile time (static_foreach): as a loop,
    # even with the static bound, Enzyme's augmented forward kernel allocated its
    # per-iteration cache with device malloc in every thread (the dominant GPU
    # adjoint cost). Same operations in the same order as the loop.
    static_foreach(coriolis_neighbour!, Val(maxEdgesOnEdge), iEdge, isWall, nLevels,
                   tendency, normalVelocity, fᵉ, edgesOnEdge, weightsOnEdge, Val(nVertLevels))
end

# Neighbour i of edge iEdge in coriolis_force_tendency_kernel! (unrolled by
# static_foreach; every array is an argument, see static_foreach).
@inline function coriolis_neighbour!(i, iEdge, isWall, nLevels, tendency, normalVelocity,
                                     fᵉ, edgesOnEdge, weightsOnEdge,
                                     ::Val{nVertLevels}) where {nVertLevels}
    @inbounds eoe = edgesOnEdge[iEdge,i]

    # Use a structured `if` rather than `if eoe == 0 continue end`. Under
    # Enzyme reverse-mode the early-exit `continue` was not faithfully
    # replayed, so the adjoint executed the body with eoe == 0 and scattered
    # into normalVelocity[k, 0] — an out-of-bounds (index 0) write that
    # triggered ERROR_ILLEGAL_ADDRESS. A structured branch differentiates correctly.
    if eoe != 0 && !isWall
        # weightsOnEdge[iEdge,i] and fᵉ[eoe] are both invariant in k: fold them
        # into one per-neighbour coefficient outside the vertical loop so each
        # level does a single load (normalVelocity) + FMA instead of two loads
        # and two multiplies.
        @inbounds coef = weightsOnEdge[iEdge,i] * fᵉ[eoe]
        # Static vertical bound (compile-time `Val`) + `k <= nLevels` guard
        # (the loop vanishes for one layer).
        @inbounds for k in 1:nVertLevels
            if k <= nLevels
                tendency[k,iEdge] += coef * normalVelocity[k, eoe]
            end
        end
    end
    return nothing
end
