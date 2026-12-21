# ---------------------------------------------------------------------------
# Omega multilayer dynamics: horizontal momentum terms with Omega's layer
# ranges and arithmetic (Milestone 4, planar tasks).
# ---------------------------------------------------------------------------
#
# Ported from components/omega/src (e17561c):
#   ocn/auxiliaryVars/VorticityAuxVars.h     computeVarsOnVertex, computeVarsOnEdge
#   ocn/auxiliaryVars/KineticAuxVars.h       VelocityDivCell
#   ocn/auxiliaryVars/VelocityDel2AuxVars.h  Del2Edge, Del2DivCell, Del2RelVortVertex
#   ocn/TendencyTerms.h                      PotentialVortHAdvOnEdge (both forms),
#                                            KEGradOnEdge, VelocityDiffusionOnEdge,
#                                            VelocityHyperDiffOnEdge
#   ocn/VertCoord.cpp                        minMaxLayerVertex
#
# Unlike the shallow-water kernels of NormalVelocity (which loop over
# `1:maxLevelEdge.Top` and treat walls the MPAS way), these loop over Omega's
# per-edge, per-cell and per-vertex layer ranges, so they also hold on meshes
# whose columns have different numbers of active layers (partial bottom
# cells, `minLevelCell > 1`). On wall edges the layer range
# [MinLayerEdgeBot, MaxLayerEdgeTop] is empty: no tendency, and `Del2Edge` = 0
# (Omega e17561c), not the MPAS curl term.
#
# Every product and sum is written in Omega's order (C++ evaluates left to
# right). `EdgeMask` is 1 on the loop range, so Omega's `EdgeMask * x` is `x`.

"""
    layered_vertex_ranges(HM, minLC, maxLC, N) -> (minLVT, maxLVB)

Omega `VertCoord::minMaxLayerVertex`: the shallowest top layer
(`MinLayerVertexTop`) and the deepest bottom layer (`MaxLayerVertexBot`) of the
cells around each vertex; missing cells (index 0) are ignored.
"""
function layered_vertex_ranges(cellsOnVertex, minLC, maxLC, N)
    cov = Array(cellsOnVertex); mn = Array(minLC); mx = Array(maxLC)
    nV = size(cov, 2)
    minTop = fill(Int32(N + 1), nV); maxBot = zeros(Int32, nV)
    for v in 1:nV, i in 1:size(cov, 1)
        c = cov[i, v]
        (c == 0 || mx[c] == 0) && continue
        minTop[v] = min(minTop[v], mn[c])
        maxBot[v] = max(maxBot[v], mx[c])
    end
    return minTop, maxBot
end

"""
    layered_horz_arrays(HM, VM, minLC, maxLC, backend) -> NamedTuple

Work arrays of the horizontal momentum terms (Omega `VorticityAuxVars`,
`KineticAuxVars::VelocityDivCell`, `VelocityDel2AuxVars`) and the vertex layer
ranges.
"""
function layered_horz_arrays(HM, N, minLC, maxLC, backend)
    nC = HM.PrimaryCells.nCells; nE = HM.Edges.nEdges; nV = HM.DualCells.nVertices
    z(d...) = KA.zeros(backend, Float64, d...)
    minLVT, maxLVB = layered_vertex_ranges(HM.DualCells.cellsOnVertex, minLC, maxLC, N)
    return (relVortV=z(N, nV), normRelVortV=z(N, nV), normPlanetVortV=z(N, nV),
            normRelVortE=z(N, nE), normPlanetVortE=z(N, nE), velDivCell=z(N, nC),
            del2Edge=z(N, nE), del2DivCell=z(N, nC), del2RelVortV=z(N, nV),
            minLVT=Adapt.adapt(backend, minLVT), maxLVB=Adapt.adapt(backend, maxLVB))
end

# One thread per (level, vertex|edge|cell) (`ndrange = (N, n)`, workgroups
# `column_wg(N)`), neighbour loops unrolled at compile time (static_reduce): no
# loop is left for Enzyme's reverse kernels to cache, and every output gets the
# same operations in the same order as in the former per-column loops.

# VorticityAuxVars::computeVarsOnVertex
@kernel function olh_vort_vertex!(relVort, normRelVort, normPlanetVort, h, u,
                                  cellsOnVertex, edgesOnVertex,
                                  edgeSignOnVertex, kiteAreas,
                                  areaTriangle, dcEdge, fVertex,
                                  minLC, maxLC, minLET, maxLEB,
                                  minLVT, maxLVB, ::Val{N}, ::Val{VD}) where {N, VD}
    k, v = @index(Global, NTuple)
    @inbounds if k >= minLVT[v] && k <= maxLVB[v]
        invA = 1.0 / areaTriangle[v]
        hv, rv = static_reduce(olh_vort_vertex_term, (0.0, 0.0), Val(VD), v, k, invA, h, u,
                               cellsOnVertex, edgesOnVertex, edgeSignOnVertex, kiteAreas,
                               dcEdge, minLC, maxLC, minLET, maxLEB)
        invH = 1.0 / hv
        relVort[k, v] = rv
        normRelVort[k, v] = rv * invH
        normPlanetVort[k, v] = fVertex[v] * invH
    end
end

@inline function olh_vort_vertex_term(j, acc, v, k, invA, h, u, cellsOnVertex, edgesOnVertex,
                                      edgeSignOnVertex, kiteAreas, dcEdge, minLC, maxLC,
                                      minLET, maxLEB)
    hv, rv = acc
    @inbounds begin
        c = cellsOnVertex[j, v]
        if c != 0 && k >= minLC[c] && k <= maxLC[c]
            hv += invA * kiteAreas[j, v] * h[k, c]
        end
        e = edgesOnVertex[j, v]
        if e != 0 && k >= minLET[e] && k <= maxLEB[e]
            rv += invA * dcEdge[e] * edgeSignOnVertex[j, v] * u[k, e]
        end
    end
    return (hv, rv)
end

# VorticityAuxVars::computeVarsOnEdge
@kernel function olh_vort_edge!(normRelVortE, normPlanetVortE, normRelVort,
                                normPlanetVort, verticesOnEdge, minLET,
                                maxLEB, ::Val{N}) where {N}
    k, e = @index(Global, NTuple)
    @inbounds if k >= minLET[e] && k <= maxLEB[e]
        v0 = verticesOnEdge[1, e]; v1 = verticesOnEdge[2, e]
        normRelVortE[k, e] = 0.5 * (normRelVort[k, v0] + normRelVort[k, v1])
        normPlanetVortE[k, e] = 0.5 * (normPlanetVort[k, v0] + normPlanetVort[k, v1])
    end
end

# KineticAuxVars::computeVarsOnCell (VelocityDivCell)
@kernel function olh_vel_div_cell!(div, u, nEdgesOnCell, edgesOnCell,
                                   edgeSignOnCell, dvEdge, areaCell,
                                   minLC, maxLC, ::Val{N}, ::Val{ME}) where {N, ME}
    k, c = @index(Global, NTuple)
    @inbounds if k >= minLC[c] && k <= maxLC[c]
        invA = 1.0 / areaCell[c]
        div[k, c] = static_reduce(olh_vel_div_term, 0.0, Val(ME), c, k, nEdgesOnCell[c],
                                  edgesOnCell, edgeSignOnCell, dvEdge, invA, u)
    end
end

@inline function olh_vel_div_term(j, acc, c, k, nE, edgesOnCell, edgeSignOnCell, dvEdge, invA, u)
    @inbounds if j <= nE
        e = edgesOnCell[j, c]
        acc -= dvEdge[e] * invA * edgeSignOnCell[j, c] * u[k, e]
    end
    return acc
end

# VelocityDel2AuxVars::computeVarsOnEdge (after zeroEdgeField)
@kernel function olh_del2_edge!(del2Edge, div, relVort, cellsOnEdge,
                                verticesOnEdge, dcEdge, dvEdge,
                                minLEB, maxLET, ::Val{N}) where {N}
    k, e = @index(Global, NTuple)
    @inbounds if k >= minLEB[e] && k <= maxLET[e]
        c0 = cellsOnEdge[1, e]; c1 = cellsOnEdge[2, e]
        v0 = verticesOnEdge[1, e]; v1 = verticesOnEdge[2, e]
        invDc = 1.0 / dcEdge[e]
        invDv = 1.0 / max(dvEdge[e], 0.25 * dcEdge[e])
        gradDiv = (div[k, c1] - div[k, c0]) * invDc
        curlVort = -(relVort[k, v1] - relVort[k, v0]) * invDv
        del2Edge[k, e] = gradDiv + curlVort
    else
        del2Edge[k, e] = 0.0
    end
end

# VelocityDel2AuxVars::computeVarsOnCell
@kernel function olh_del2_cell!(del2Div, del2Edge, nEdgesOnCell,
                                edgesOnCell, edgeSignOnCell, dvEdge,
                                areaCell, minLEB, maxLET,
                                minLC, maxLC, ::Val{N}, ::Val{ME}) where {N, ME}
    k, c = @index(Global, NTuple)
    @inbounds if k >= minLC[c] && k <= maxLC[c]
        invA = 1.0 / areaCell[c]
        del2Div[k, c] = static_reduce(olh_del2_cell_term, 0.0, Val(ME), c, k, nEdgesOnCell[c],
                                      edgesOnCell, edgeSignOnCell, dvEdge, invA, minLEB,
                                      maxLET, del2Edge)
    end
end

@inline function olh_del2_cell_term(j, acc, c, k, nE, edgesOnCell, edgeSignOnCell, dvEdge, invA,
                                    minLEB, maxLET, del2Edge)
    @inbounds if j <= nE
        e = edgesOnCell[j, c]
        if k >= minLEB[e] && k <= maxLET[e]
            acc -= dvEdge[e] * invA * edgeSignOnCell[j, c] * del2Edge[k, e]
        end
    end
    return acc
end

# VelocityDel2AuxVars::computeVarsOnVertex
@kernel function olh_del2_vertex!(del2Vort, del2Edge, edgesOnVertex,
                                  edgeSignOnVertex, areaTriangle, dcEdge,
                                  minLET, maxLEB, minLVT, maxLVB,
                                  ::Val{N}, ::Val{VD}) where {N, VD}
    k, v = @index(Global, NTuple)
    @inbounds if k >= minLVT[v] && k <= maxLVB[v]
        invA = 1.0 / areaTriangle[v]
        del2Vort[k, v] = static_reduce(olh_del2_vertex_term, 0.0, Val(VD), v, k, invA,
                                       edgesOnVertex, edgeSignOnVertex, dcEdge, minLET, maxLEB,
                                       del2Edge)
    end
end

@inline function olh_del2_vertex_term(j, acc, v, k, invA, edgesOnVertex, edgeSignOnVertex, dcEdge,
                                      minLET, maxLEB, del2Edge)
    @inbounds begin
        e = edgesOnVertex[j, v]
        if e != 0 && k >= minLET[e] && k <= maxLEB[e]
            acc += invA * dcEdge[e] * edgeSignOnVertex[j, v] * del2Edge[k, e]
        end
    end
    return acc
end

# PotentialVortHAdvOnEdge: WithF = true is the full potential vorticity
# (relative + planetary), WithF = false the relative-vorticity form used with
# CoriolisTendMode::Separate (split-explicit)
@kernel function olh_pv_flux!(tend, normRelVortE, normPlanetVortE, fluxH,
                              u, nEdgesOnEdge, edgesOnEdge,
                              weightsOnEdge, minLEB, maxLET,
                              ::Val{N}, ::Val{MEE}, ::Val{WithF}) where {N, MEE, WithF}
    k, e = @index(Global, NTuple)
    @inbounds if k >= minLEB[e] && k <= maxLET[e]
        acc = static_reduce(olh_pv_flux_term, 0.0, Val(MEE), e, k, nEdgesOnEdge[e], edgesOnEdge,
                            weightsOnEdge, normRelVortE, normPlanetVortE, fluxH, u, Val(WithF))
        tend[k, e] += acc
    end
end

@inline function olh_pv_flux_term(j, acc, e, k, n, edgesOnEdge, weightsOnEdge, normRelVortE,
                                  normPlanetVortE, fluxH, u, ::Val{WithF}) where {WithF}
    @inbounds if j <= n
        je = edgesOnEdge[e, j]
        if WithF
            nv = (normRelVortE[k, e] + normPlanetVortE[k, e] +
                  normRelVortE[k, je] + normPlanetVortE[k, je]) * 0.5
        else
            nv = (normRelVortE[k, e] + normRelVortE[k, je]) * 0.5
        end
        acc += weightsOnEdge[e, j] * fluxH[k, je] * u[k, je] * nv
    end
    return acc
end

# KEGradOnEdge
@kernel function olh_ke_grad!(tend, ke, cellsOnEdge, dcEdge,
                              minLEB, maxLET, ::Val{N}) where {N}
    k, e = @index(Global, NTuple)
    @inbounds if k >= minLEB[e] && k <= maxLET[e]
        c0 = cellsOnEdge[1, e]; c1 = cellsOnEdge[2, e]
        invDc = 1.0 / dcEdge[e]
        tend[k, e] -= (ke[k, c1] - ke[k, c0]) * invDc
    end
end

# Omega HorzMesh MeshScalingDel2/Del4: a per-edge factor on the viscosity,
# applied as ViscDel * MeshScaling * Del2U (`nothing`: MeshScalingEnable off;
# ν * 1.0 is exactly ν, so unscaled runs are unchanged)
@inline _mesh_scaling(::Nothing, e) = 1.0
@inline _mesh_scaling(s::AbstractVector, e) = @inbounds s[e]

# VelocityDiffusionOnEdge
@kernel function olh_vel_diff!(tend, div, relVort, cellsOnEdge,
                               verticesOnEdge, dcEdge, dvEdge, visc,
                               scaling, minLEB, maxLET, ::Val{N}) where {N}
    k, e = @index(Global, NTuple)
    @inbounds if k >= minLEB[e] && k <= maxLET[e]
        c0 = cellsOnEdge[1, e]; c1 = cellsOnEdge[2, e]
        v0 = verticesOnEdge[1, e]; v1 = verticesOnEdge[2, e]
        invDc = 1.0 / dcEdge[e]
        invDv = 1.0 / dvEdge[e]
        nu = visc[1] * _mesh_scaling(scaling, e)
        del2U = (div[k, c1] - div[k, c0]) * invDc -
                (relVort[k, v1] - relVort[k, v0]) * invDv
        tend[k, e] += nu * del2U
    end
end

# VelocityHyperDiffOnEdge; del4 = [ViscDel4, DivFactor]
@kernel function olh_vel_hyperdiff!(tend, del2Div, del2Vort, cellsOnEdge,
                                    verticesOnEdge, dcEdge, dvEdge,
                                    del4, scaling, minLEB, maxLET,
                                    ::Val{N}) where {N}
    k, e = @index(Global, NTuple)
    @inbounds if k >= minLEB[e] && k <= maxLET[e]
        c0 = cellsOnEdge[1, e]; c1 = cellsOnEdge[2, e]
        v0 = verticesOnEdge[1, e]; v1 = verticesOnEdge[2, e]
        invDc = 1.0 / dcEdge[e]
        invDv = 1.0 / dvEdge[e]
        nu4 = del4[1] * _mesh_scaling(scaling, e); divFactor = del4[2]
        del2U = divFactor * (del2Div[k, c1] - del2Div[k, c0]) * invDc -
                (del2Vort[k, v1] - del2Vort[k, v0]) * invDv
        tend[k, e] -= nu4 * del2U
    end
end

"""
    layered_horz_aux!(L, h, u, Mesh)

The horizontal parts of AuxiliaryState::computeMomAux: vorticity on vertices
and edges (VorticityAuxVars), the velocity divergence (KineticAuxVars), and
the vector Laplacian with its divergence and curl
(VelocityDel2AuxVars). Uses `L.a.fluxHEdge`-independent inputs only.
Everything is computed whatever the PV/KE/del2/del4 switches, as Omega's
computeMomAux does (the History fields NormPlanetVort*, VelocityDivCell and
VelDel2* then match Omega with the terms off).
"""
function layered_horz_aux!(L, h, u, Mesh; nthreads=DEFAULT_NTHREADS)
    o = layered_options(L); a = L.a; H = a.horz
    VN, VME, _ = _val_sizes(Mesh)
    HM = Mesh.HorzMesh; C = HM.PrimaryCells; E = HM.Edges; D = HM.DualCells
    VVD = Val(D.vertexDegree)
    backend = KA.get_backend(u)
    N = Mesh.VertMesh.nVertLevels; WG = column_wg(N)
    olh_vort_vertex!(backend, WG)(H.relVortV, H.normRelVortV, H.normPlanetVortV, h, u,
                                  D.cellsOnVertex, D.edgesOnVertex, D.edgeSignOnVertex,
                                  D.kiteAreasOnVertex, D.areaTriangle, E.dcEdge, D.fᵛ,
                                  a.minLC, a.maxLC, a.minLET, a.maxLEB, H.minLVT,
                                  H.maxLVB, VN, VVD, ndrange=(N, D.nVertices))
    olh_vel_div_cell!(backend, WG)(H.velDivCell, u, C.nEdgesOnCell, C.edgesOnCell,
                                   C.edgeSignOnCell, E.dvEdge, C.areaCell, a.minLC,
                                   a.maxLC, VN, VME, ndrange=(N, C.nCells))
    olh_del2_edge!(backend, WG)(H.del2Edge, H.velDivCell, H.relVortV, E.cellsOnEdge,
                                E.verticesOnEdge, E.dcEdge, E.dvEdge, a.minLEB, a.maxLET,
                                VN, ndrange=(N, E.nEdges))
    olh_vort_edge!(backend, WG)(H.normRelVortE, H.normPlanetVortE, H.normRelVortV,
                                H.normPlanetVortV, E.verticesOnEdge, a.minLET, a.maxLEB,
                                VN, ndrange=(N, E.nEdges))
    olh_del2_vertex!(backend, WG)(H.del2RelVortV, H.del2Edge, D.edgesOnVertex,
                                  D.edgeSignOnVertex, D.areaTriangle, E.dcEdge, a.minLET,
                                  a.maxLEB, H.minLVT, H.maxLVB, VN, VVD,
                                  ndrange=(N, D.nVertices))
    olh_del2_cell!(backend, WG)(H.del2DivCell, H.del2Edge, C.nEdgesOnCell, C.edgesOnCell,
                                C.edgeSignOnCell, E.dvEdge, C.areaCell, a.minLEB, a.maxLET,
                                a.minLC, a.maxLC, VN, VME; ndrange=(N, C.nCells))
    return nothing
end

"""
    layered_pv_ke_tendency!(L, tend, u, Mesh, ::Val{WithF})

PotentialVortHAdvOnEdge and KEGradOnEdge added to `tend` (KEGradOnEdge only with
`KETendencyEnable`, the option `ke`; `WithF`: the full
potential vorticity, else the relative part only, as with
`CoriolisTendMode::Separate`). Needs `layered_mom_aux!` (edge thicknesses, KE,
vorticity) of the same state.
"""
function layered_pv_ke_tendency!(L, tend, u, Mesh, ::Val{WithF};
                                 nthreads=DEFAULT_NTHREADS) where {WithF}
    o = layered_options(L); a = L.a; H = a.horz
    o.pv || return nothing
    VN, _, VMEE = _val_sizes(Mesh)
    E = Mesh.HorzMesh.Edges
    backend = KA.get_backend(tend)
    N = Mesh.VertMesh.nVertLevels; WG = column_wg(N)
    olh_pv_flux!(backend, WG)(tend, H.normRelVortE, H.normPlanetVortE, a.fluxHEdge, u,
                                    E.nEdgesOnEdge, E.edgesOnEdge, E.weightsOnEdge, a.minLEB,
                                    a.maxLET, VN, VMEE, Val(WithF), ndrange=(N, E.nEdges))
    get(o, :ke, true) &&
        olh_ke_grad!(backend, WG)(tend, a.keCell, E.cellsOnEdge, E.dcEdge, a.minLEB,
                                        a.maxLET, VN, ndrange=(N, E.nEdges))
    return nothing
end

"""
    layered_mixing_tendency!(L, tend, Mesh; viscDel2=nothing)

VelocityDiffusionOnEdge (del2) and VelocityHyperDiffOnEdge (del4) added to
`tend`. `viscDel2 === nothing` uses the mesh viscosity `Edges.momentumDel2`
(a 1-element device array, as everywhere else); del4 uses `Edges.momentumDel4`
= [ViscDel4, DivFactor]. With HorzMesh MeshScalingEnable, `L.a.meshScaling`
holds the per-edge MeshScalingDel2/Del4 (see `omega_mesh_scaling`).
"""
function layered_mixing_tendency!(L, tend, Mesh; viscDel2=nothing, nthreads=DEFAULT_NTHREADS)
    o = layered_options(L); a = L.a; H = a.horz
    ms = get(a, :meshScaling, nothing)          # HorzMesh MeshScalingDel2/Del4
    VN, _, _ = _val_sizes(Mesh)
    E = Mesh.HorzMesh.Edges
    backend = KA.get_backend(tend)
    N = Mesh.VertMesh.nVertLevels; WG = column_wg(N)
    if o.del2
        visc = viscDel2 === nothing ? E.momentumDel2 : viscDel2
        olh_vel_diff!(backend, WG)(tend, H.velDivCell, H.relVortV, E.cellsOnEdge,
                                         E.verticesOnEdge, E.dcEdge, E.dvEdge, visc,
                                         ms === nothing ? nothing : ms.del2, a.minLEB, a.maxLET,
                                         VN, ndrange=(N, E.nEdges))
    end
    if o.del4
        olh_vel_hyperdiff!(backend, WG)(tend, H.del2DivCell, H.del2RelVortV, E.cellsOnEdge,
                                              E.verticesOnEdge, E.dcEdge, E.dvEdge,
                                              E.momentumDel4, ms === nothing ? nothing : ms.del4,
                                              a.minLEB, a.maxLET, VN, ndrange=(N, E.nEdges))
    end
    return nothing
end
