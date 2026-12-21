
function horizontal_advection_tendency!(Tend::TendencyVars,
                                        Prog::PrognosticVars,
                                        Diag::DiagnosticVars,
                                        Mesh::Mesh;
                                        nthreads=DEFAULT_NTHREADS)
    backend = KA.get_backend(Tend.tendLayerThickness)

    @unpack HorzMesh, VertMesh = Mesh    
    @unpack PrimaryCells, DualCells, Edges = HorzMesh
    
    @unpack dvEdge = Edges
    @unpack maxLevelEdge = VertMesh 
    @unpack nCells, nEdgesOnCell = PrimaryCells
    @unpack edgesOnCell, edgeSignOnCell, areaCell = PrimaryCells

    # get the previous timesteps thicknessFlux (@Edges)
    @unpack thicknessFlux = Diag
    # unpack the layer thickness tendency term (@Cells)
    @unpack tendLayerThickness = Tend 

    kernel!  = thicknessFluxDivOnCell!(backend, nthreads)
    kernel!(tendLayerThickness,
            thicknessFlux,
            nEdgesOnCell,     
            edgesOnCell,
            maxLevelEdge.Top,
            edgeSignOnCell,
            dvEdge,
            areaCell,
            Val(size(edgesOnCell, 1)),   # maxEdges as a compile-time constant
            Val(VertMesh.nVertLevels),   # static vertical bound
            ndrange=nCells)

    @pack! Tend = tendLayerThickness 
end

@kernel function thicknessFluxDivOnCell!(tendency,
                                         thicknessFlux,
                                         nEdgesOnCell,
                                         edgesOnCell,
                                         maxLevelEdgeTop,
                                         edgeSignOnCell,
                                         dvEdge,
                                         areaCell,
                                         ::Val{maxEdges},
                                         ::Val{nVertLevels}) where {maxEdges, nVertLevels}

    iCell = @index(Global, Linear)

    # get inverse cell area
    @inbounds invArea = 1. / areaCell[iCell]

    # Edge loop unrolled at compile time over the static `maxEdges` (static_foreach),
    # padded slots (edgesOnCell == 0) skipped by a structured `if`. A `for i in
    # 1:maxEdges` loop is only fully unrolled by LLVM for small maxEdges (6 on the
    # hexagonal/icosahedral meshes); with maxEdges = 8 (QU meshes) it stayed a loop and
    # Enzyme's augmented forward kernel device-malloc'd its cache in every thread.
    # Same operations in the same order as the loop: for each slot i, coef =
    # dvEdge * edgeSignOnCell * invArea, then tendency[k,iCell] += thicknessFlux * coef.
    static_foreach(thickness_flux_div_edge!, Val(maxEdges), iCell, invArea, tendency,
                   thicknessFlux, edgesOnCell, maxLevelEdgeTop, edgeSignOnCell, dvEdge,
                   Val(nVertLevels))
end

# Edge slot i of cell iCell in thicknessFluxDivOnCell! (unrolled by static_foreach;
# every array is an argument, see static_foreach).
@inline function thickness_flux_div_edge!(i, iCell, invArea, tendency, thicknessFlux,
                                          edgesOnCell, maxLevelEdgeTop, edgeSignOnCell,
                                          dvEdge, ::Val{nVertLevels}) where {nVertLevels}
    @inbounds iEdge = edgesOnCell[i,iCell]
    if iEdge != 0
        @inbounds coef = dvEdge[iEdge] * edgeSignOnCell[i,iCell] * invArea
        @inbounds nLevels = maxLevelEdgeTop[iEdge]
        @inbounds for k in 1:nVertLevels
            if k <= nLevels
                tendency[k,iCell] += thicknessFlux[k,iEdge] * coef
            end
        end
    end
    return nothing
end
