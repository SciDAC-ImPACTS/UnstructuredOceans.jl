"""
methods for calculating tendencies of horizontal momentum diffusion using
KernelAbstractions
"""

abstract type MomentumDiffusion end

abstract type Del2 <: MomentumDiffusion end
abstract type Del4 <: MomentumDiffusion end

function horizontal_momentum_mixing_tendency!(Tend::TendencyVars,
                                              Prog::PrognosticVars,
                                              Diag::DiagnosticVars,
                                              Mesh::Mesh,
                                              ::Type{Del2};
                                              viscDel2=nothing,
                                              controls=nothing,
                                              nthreads=DEFAULT_NTHREADS)
    backend = KA.get_backend(Tend.tendNormalVelocity)

    @unpack HorzMesh, VertMesh = Mesh
    @unpack PrimaryCells, DualCells, Edges = HorzMesh

    @unpack maxLevelEdge = VertMesh
    @unpack nEdges, dcEdge, dvEdge = Edges
    @unpack cellsOnEdge, verticesOnEdge, boundaryEdge = Edges

    @unpack tendNormalVelocity = Tend
    @unpack velocityDivCell, relativeVorticity = Diag

    # `viscDel2 === nothing` -> the mesh viscosity, read here from the (inactive)
    # mesh. Resolving it as a keyword default higher up the call chain made Enzyme
    # reverse mode treat the mesh array as active with the primal as its shadow
    # (make_zero aliases inactive mesh arrays), so dLoss/dν₂ was added into the
    # model's viscosity during the reverse pass.
    if viscDel2 === nothing
        viscDel2 = Edges.momentumDel2
    end

    kernel! = horizontal_momentum_mixing_del2(backend, nthreads)
    kernel!(tendNormalVelocity,
            velocityDivCell,
            relativeVorticity,
            cellsOnEdge,
            verticesOnEdge,
            dcEdge,
            dvEdge,
            viscDel2,
            boundaryEdge,
            maxLevelEdge.Top,
            Val(VertMesh.nVertLevels),   # static vertical bound for a register-resident Enzyme tape
            ndrange=nEdges)

    # No host KA.synchronize: redundant on a single CUDA stream, and its
    # nonblocking sync worker segfaults Enzyme reverse mode (see UnstructuredOceansEnzymeExt).

    @pack! Tend = tendNormalVelocity
end

@kernel function horizontal_momentum_mixing_del2(tendency,
                                                  div,
                                                  relVort,
                                                  cellsOnEdge,
                                                  verticesOnEdge,
                                                  dcEdge,
                                                  dvEdge,
                                                  viscDel2,
                                                  boundaryEdge,
                                                  maxLevelEdgeTop,
                                                  ::Val{nVertLevels}) where {nVertLevels}

    iEdge = @index(Global, Linear)

    if boundaryEdge[iEdge] != 1
        @inbounds @private iCell1   = cellsOnEdge[1, iEdge]
        @inbounds @private iCell2   = cellsOnEdge[2, iEdge]
        @inbounds @private iVertex1 = verticesOnEdge[1, iEdge]
        @inbounds @private iVertex2 = verticesOnEdge[2, iEdge]

        @inbounds @private dcEdgeInv = 1.0 / dcEdge[iEdge]
        @inbounds @private dvEdgeInv = 1.0 / dvEdge[iEdge]

        # Static bound `nVertLevels` (a compile-time `Val`) instead of the runtime
        # `maxLevelEdgeTop[iEdge]`: for one layer the loop disappears and Enzyme's
        # reverse tape stays in registers rather than a per-thread device `malloc`
        # that dominates the GPU adjoint. With several layers the loop survives and
        # the malloc'd cache is back (see static_foreach in Operators.jl); a (edge,
        # level) launch would avoid it. The `k <= nLevels` guard reproduces the exact active-level
        # sum; a structured `if` (not an early `break`/`continue`) differentiates
        # correctly under Enzyme reverse.
        @inbounds nLevels = maxLevelEdgeTop[iEdge]
        for k in 1:nVertLevels
            if k <= nLevels
                @inbounds tendency[k, iEdge] += viscDel2[1] * (
                    (div[k, iCell2]    - div[k, iCell1])    * dcEdgeInv -
                    (relVort[k, iVertex2] - relVort[k, iVertex1]) * dvEdgeInv)
            end
        end
    end
end

"""
Biharmonic (del4) momentum viscosity, ported from Omega (`VelocityDel2AuxVars`
+ `VelocityHyperDiffOnEdge`). The vector Laplacian of velocity is formed on edges,
```math
L_e = m_e\\,\\frac{D_{c_2}-D_{c_1}}{d_{c,e}} - \\frac{\\zeta_{v_2}-\\zeta_{v_1}}{\\max(d_{v,e}, d_{c,e}/4)},
```
(``m_e`` = 0 on boundary edges), then its divergence ``D^{(2)}`` and curl
``\\zeta^{(2)}``, and
```math
\\partial_t u_e \\mathrel{-}= \\nu_4\\left[\\gamma\\frac{D^{(2)}_{c_2}-D^{(2)}_{c_1}}{d_{c,e}}
  - \\frac{\\zeta^{(2)}_{v_2}-\\zeta^{(2)}_{v_1}}{d_{v,e}}\\right]
```
on interior edges, with ``\\gamma`` = `DivFactor`. ``\\nu_4`` and ``\\gamma`` come
from `Edges.momentumDel4` (a device array, so no host scalar reaches the kernel),
or from `controls.viscDel4` when given (a separate, differentiable copy).
"""
function horizontal_momentum_mixing_tendency!(Tend::TendencyVars,
                                              Prog::PrognosticVars,
                                              Diag::DiagnosticVars,
                                              Mesh::Mesh,
                                              ::Type{Del4};
                                              controls=nothing,
                                              nthreads=DEFAULT_NTHREADS, kwargs...)
    backend = KA.get_backend(Tend.tendNormalVelocity)
    @unpack Edges = Mesh.HorzMesh
    @unpack nEdges, dcEdge, dvEdge, cellsOnEdge, verticesOnEdge, boundaryEdge = Edges
    nVertLevels = Mesh.VertMesh.nVertLevels
    @unpack velocityDivCell, relativeVorticity, del2Edge, del2DivCell, del2RelVortVertex = Diag

    lap! = velocity_del2_edge_kernel!(backend, nthreads)
    lap!(del2Edge, velocityDivCell, relativeVorticity, cellsOnEdge, verticesOnEdge,
         dcEdge, dvEdge, boundaryEdge, nEdges, ndrange=(nEdges, nVertLevels))

    divScratch = similar(del2Edge)
    DivergenceOnCell!(del2DivCell, del2Edge, divScratch, Mesh; nthreads=nthreads)
    CurlOnVertex!(del2RelVortVertex, del2Edge, Mesh; nthreads=nthreads)

    # resolved here, from the inactive mesh, as viscDel2 above (see control_array)
    viscDel4 = control_array(controls, Val(:viscDel4), Edges.momentumDel4)
    tend! = del4_tendency_kernel!(backend, nthreads)
    tend!(Tend.tendNormalVelocity, del2DivCell, del2RelVortVertex, cellsOnEdge,
          verticesOnEdge, dcEdge, dvEdge, viscDel4, boundaryEdge, nEdges,
          ndrange=(nEdges, nVertLevels))
    return nothing
end

@kernel function velocity_del2_edge_kernel!(del2Edge, div, relVort,
                                            cellsOnEdge, verticesOnEdge,
                                            dcEdge, dvEdge,
                                            boundaryEdge, arrayLength)
    iEdge, k = @index(Global, NTuple)
    if iEdge < arrayLength + 1
        @inbounds begin
            v1 = verticesOnEdge[1, iEdge]
            v2 = verticesOnEdge[2, iEdge]
            invDv = 1.0 / max(dvEdge[iEdge], 0.25 * dcEdge[iEdge])
            curlVort = -(relVort[k, v2] - relVort[k, v1]) * invDv
            gradDiv = 0.0
            if boundaryEdge[iEdge] != 1
                c1 = cellsOnEdge[1, iEdge]
                c2 = cellsOnEdge[2, iEdge]
                gradDiv = (div[k, c2] - div[k, c1]) / dcEdge[iEdge]
            end
            del2Edge[k, iEdge] = gradDiv + curlVort
        end
    end
end

@kernel function del4_tendency_kernel!(tendency, del2Div, del2Vort,
                                       cellsOnEdge, verticesOnEdge,
                                       dcEdge, dvEdge, del4,
                                       boundaryEdge, arrayLength)
    iEdge, k = @index(Global, NTuple)
    if iEdge < arrayLength + 1
        if boundaryEdge[iEdge] != 1
            @inbounds begin
                c1 = cellsOnEdge[1, iEdge];    c2 = cellsOnEdge[2, iEdge]
                v1 = verticesOnEdge[1, iEdge]; v2 = verticesOnEdge[2, iEdge]
                del2U = del4[2] * (del2Div[k, c2] - del2Div[k, c1]) / dcEdge[iEdge] -
                        (del2Vort[k, v2] - del2Vort[k, v1]) / dvEdge[iEdge]
                tendency[k, iEdge] -= del4[1] * del2U
            end
        end
    end
end
