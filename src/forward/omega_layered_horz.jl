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

# VorticityAuxVars::computeVarsOnVertex
@kernel function olh_vort_vertex!(relVort, normRelVort, normPlanetVort, @Const(h), @Const(u),
                                  @Const(cellsOnVertex), @Const(edgesOnVertex),
                                  @Const(edgeSignOnVertex), @Const(kiteAreas),
                                  @Const(areaTriangle), @Const(dcEdge), @Const(fVertex),
                                  @Const(minLC), @Const(maxLC), @Const(minLET), @Const(maxLEB),
                                  @Const(minLVT), @Const(maxLVB), ::Val{N}, ::Val{VD}) where {N, VD}
    v = @index(Global, Linear)
    @inbounds begin
        invA = 1.0 / areaTriangle[v]
        kmin = minLVT[v]; kmax = maxLVB[v]
        for k in 1:N
            if k >= kmin && k <= kmax
                hv = 0.0
                rv = 0.0
                for j in 1:VD
                    c = cellsOnVertex[j, v]
                    if c != 0 && k >= minLC[c] && k <= maxLC[c]
                        hv += invA * kiteAreas[j, v] * h[k, c]
                    end
                    e = edgesOnVertex[j, v]
                    if e != 0 && k >= minLET[e] && k <= maxLEB[e]
                        rv += invA * dcEdge[e] * edgeSignOnVertex[j, v] * u[k, e]
                    end
                end
                invH = 1.0 / hv
                relVort[k, v] = rv
                normRelVort[k, v] = rv * invH
                normPlanetVort[k, v] = fVertex[v] * invH
            end
        end
    end
end

# VorticityAuxVars::computeVarsOnEdge
@kernel function olh_vort_edge!(normRelVortE, normPlanetVortE, @Const(normRelVort),
                                @Const(normPlanetVort), @Const(verticesOnEdge), @Const(minLET),
                                @Const(maxLEB), ::Val{N}) where {N}
    e = @index(Global, Linear)
    @inbounds begin
        v0 = verticesOnEdge[1, e]; v1 = verticesOnEdge[2, e]
        kmin = minLET[e]; kmax = maxLEB[e]
        for k in 1:N
            if k >= kmin && k <= kmax
                normRelVortE[k, e] = 0.5 * (normRelVort[k, v0] + normRelVort[k, v1])
                normPlanetVortE[k, e] = 0.5 * (normPlanetVort[k, v0] + normPlanetVort[k, v1])
            end
        end
    end
end

# KineticAuxVars::computeVarsOnCell (VelocityDivCell)
@kernel function olh_vel_div_cell!(div, @Const(u), @Const(nEdgesOnCell), @Const(edgesOnCell),
                                   @Const(edgeSignOnCell), @Const(dvEdge), @Const(areaCell),
                                   @Const(minLC), @Const(maxLC), ::Val{N}, ::Val{ME}) where {N, ME}
    c = @index(Global, Linear)
    @inbounds begin
        invA = 1.0 / areaCell[c]
        kmin = minLC[c]; kmax = maxLC[c]
        for k in 1:N
            if k >= kmin && k <= kmax
                acc = 0.0
                for j in 1:ME
                    if j <= nEdgesOnCell[c]
                        e = edgesOnCell[j, c]
                        acc -= dvEdge[e] * invA * edgeSignOnCell[j, c] * u[k, e]
                    end
                end
                div[k, c] = acc
            end
        end
    end
end

# VelocityDel2AuxVars::computeVarsOnEdge (after zeroEdgeField)
@kernel function olh_del2_edge!(del2Edge, @Const(div), @Const(relVort), @Const(cellsOnEdge),
                                @Const(verticesOnEdge), @Const(dcEdge), @Const(dvEdge),
                                @Const(minLEB), @Const(maxLET), ::Val{N}) where {N}
    e = @index(Global, Linear)
    @inbounds begin
        c0 = cellsOnEdge[1, e]; c1 = cellsOnEdge[2, e]
        v0 = verticesOnEdge[1, e]; v1 = verticesOnEdge[2, e]
        invDc = 1.0 / dcEdge[e]
        invDv = 1.0 / max(dvEdge[e], 0.25 * dcEdge[e])
        kmin = minLEB[e]; kmax = maxLET[e]
        for k in 1:N
            if k >= kmin && k <= kmax
                gradDiv = (div[k, c1] - div[k, c0]) * invDc
                curlVort = -(relVort[k, v1] - relVort[k, v0]) * invDv
                del2Edge[k, e] = gradDiv + curlVort
            else
                del2Edge[k, e] = 0.0
            end
        end
    end
end

# VelocityDel2AuxVars::computeVarsOnCell
@kernel function olh_del2_cell!(del2Div, @Const(del2Edge), @Const(nEdgesOnCell),
                                @Const(edgesOnCell), @Const(edgeSignOnCell), @Const(dvEdge),
                                @Const(areaCell), @Const(minLEB), @Const(maxLET),
                                @Const(minLC), @Const(maxLC), ::Val{N}, ::Val{ME}) where {N, ME}
    c = @index(Global, Linear)
    @inbounds begin
        invA = 1.0 / areaCell[c]
        kmin = minLC[c]; kmax = maxLC[c]
        for k in 1:N
            if k >= kmin && k <= kmax
                acc = 0.0
                for j in 1:ME
                    if j <= nEdgesOnCell[c]
                        e = edgesOnCell[j, c]
                        if k >= minLEB[e] && k <= maxLET[e]
                            acc -= dvEdge[e] * invA * edgeSignOnCell[j, c] * del2Edge[k, e]
                        end
                    end
                end
                del2Div[k, c] = acc
            end
        end
    end
end

# VelocityDel2AuxVars::computeVarsOnVertex
@kernel function olh_del2_vertex!(del2Vort, @Const(del2Edge), @Const(edgesOnVertex),
                                  @Const(edgeSignOnVertex), @Const(areaTriangle), @Const(dcEdge),
                                  @Const(minLET), @Const(maxLEB), @Const(minLVT), @Const(maxLVB),
                                  ::Val{N}, ::Val{VD}) where {N, VD}
    v = @index(Global, Linear)
    @inbounds begin
        invA = 1.0 / areaTriangle[v]
        kmin = minLVT[v]; kmax = maxLVB[v]
        for k in 1:N
            if k >= kmin && k <= kmax
                acc = 0.0
                for j in 1:VD
                    e = edgesOnVertex[j, v]
                    if e != 0 && k >= minLET[e] && k <= maxLEB[e]
                        acc += invA * dcEdge[e] * edgeSignOnVertex[j, v] * del2Edge[k, e]
                    end
                end
                del2Vort[k, v] = acc
            end
        end
    end
end

# PotentialVortHAdvOnEdge: WithF = true is the full potential vorticity
# (relative + planetary), WithF = false the relative-vorticity form used with
# CoriolisTendMode::Separate (split-explicit)
@kernel function olh_pv_flux!(tend, @Const(normRelVortE), @Const(normPlanetVortE), @Const(fluxH),
                              @Const(u), @Const(nEdgesOnEdge), @Const(edgesOnEdge),
                              @Const(weightsOnEdge), @Const(minLEB), @Const(maxLET),
                              ::Val{N}, ::Val{MEE}, ::Val{WithF}) where {N, MEE, WithF}
    e = @index(Global, Linear)
    @inbounds begin
        kmin = minLEB[e]; kmax = maxLET[e]
        for k in 1:N
            if k >= kmin && k <= kmax
                acc = 0.0
                for j in 1:MEE
                    if j <= nEdgesOnEdge[e]
                        je = edgesOnEdge[e, j]
                        if WithF
                            nv = (normRelVortE[k, e] + normPlanetVortE[k, e] +
                                  normRelVortE[k, je] + normPlanetVortE[k, je]) * 0.5
                        else
                            nv = (normRelVortE[k, e] + normRelVortE[k, je]) * 0.5
                        end
                        acc += weightsOnEdge[e, j] * fluxH[k, je] * u[k, je] * nv
                    end
                end
                tend[k, e] += acc
            end
        end
    end
end

# KEGradOnEdge
@kernel function olh_ke_grad!(tend, @Const(ke), @Const(cellsOnEdge), @Const(dcEdge),
                              @Const(minLEB), @Const(maxLET), ::Val{N}) where {N}
    e = @index(Global, Linear)
    @inbounds begin
        c0 = cellsOnEdge[1, e]; c1 = cellsOnEdge[2, e]
        invDc = 1.0 / dcEdge[e]
        kmin = minLEB[e]; kmax = maxLET[e]
        for k in 1:N
            if k >= kmin && k <= kmax
                tend[k, e] -= (ke[k, c1] - ke[k, c0]) * invDc
            end
        end
    end
end

# Omega HorzMesh MeshScalingDel2/Del4: a per-edge factor on the viscosity,
# applied as ViscDel * MeshScaling * Del2U (`nothing`: MeshScalingEnable off;
# ν * 1.0 is exactly ν, so unscaled runs are unchanged)
@inline _mesh_scaling(::Nothing, e) = 1.0
@inline _mesh_scaling(s::AbstractVector, e) = @inbounds s[e]

# VelocityDiffusionOnEdge
@kernel function olh_vel_diff!(tend, @Const(div), @Const(relVort), @Const(cellsOnEdge),
                               @Const(verticesOnEdge), @Const(dcEdge), @Const(dvEdge), visc,
                               scaling, @Const(minLEB), @Const(maxLET), ::Val{N}) where {N}
    e = @index(Global, Linear)
    @inbounds begin
        c0 = cellsOnEdge[1, e]; c1 = cellsOnEdge[2, e]
        v0 = verticesOnEdge[1, e]; v1 = verticesOnEdge[2, e]
        invDc = 1.0 / dcEdge[e]
        invDv = 1.0 / dvEdge[e]
        nu = visc[1] * _mesh_scaling(scaling, e)
        kmin = minLEB[e]; kmax = maxLET[e]
        for k in 1:N
            if k >= kmin && k <= kmax
                del2U = (div[k, c1] - div[k, c0]) * invDc -
                        (relVort[k, v1] - relVort[k, v0]) * invDv
                tend[k, e] += nu * del2U
            end
        end
    end
end

# VelocityHyperDiffOnEdge; del4 = [ViscDel4, DivFactor]
@kernel function olh_vel_hyperdiff!(tend, @Const(del2Div), @Const(del2Vort), @Const(cellsOnEdge),
                                    @Const(verticesOnEdge), @Const(dcEdge), @Const(dvEdge),
                                    @Const(del4), scaling, @Const(minLEB), @Const(maxLET),
                                    ::Val{N}) where {N}
    e = @index(Global, Linear)
    @inbounds begin
        c0 = cellsOnEdge[1, e]; c1 = cellsOnEdge[2, e]
        v0 = verticesOnEdge[1, e]; v1 = verticesOnEdge[2, e]
        invDc = 1.0 / dcEdge[e]
        invDv = 1.0 / dvEdge[e]
        nu4 = del4[1] * _mesh_scaling(scaling, e); divFactor = del4[2]
        kmin = minLEB[e]; kmax = maxLET[e]
        for k in 1:N
            if k >= kmin && k <= kmax
                del2U = divFactor * (del2Div[k, c1] - del2Div[k, c0]) * invDc -
                        (del2Vort[k, v1] - del2Vort[k, v0]) * invDv
                tend[k, e] -= nu4 * del2U
            end
        end
    end
end

"""
    layered_horz_aux!(L, h, u, Mesh)

The horizontal parts of AuxiliaryState::computeMomAux: vorticity on vertices
and edges (VorticityAuxVars), the velocity divergence (KineticAuxVars), and,
with del4 on, the vector Laplacian with its divergence and curl
(VelocityDel2AuxVars). Uses `L.a.fluxHEdge`-independent inputs only.
"""
function layered_horz_aux!(L, h, u, Mesh; nthreads=DEFAULT_NTHREADS)
    o = layered_options(L); a = L.a; H = a.horz
    VN, VME, _ = _val_sizes(Mesh)
    HM = Mesh.HorzMesh; C = HM.PrimaryCells; E = HM.Edges; D = HM.DualCells
    VVD = Val(D.vertexDegree)
    backend = KA.get_backend(u)
    if o.pv || o.del2 || o.del4
        olh_vort_vertex!(backend, nthreads)(H.relVortV, H.normRelVortV, H.normPlanetVortV, h, u,
                                            D.cellsOnVertex, D.edgesOnVertex, D.edgeSignOnVertex,
                                            D.kiteAreasOnVertex, D.areaTriangle, E.dcEdge, D.fᵛ,
                                            a.minLC, a.maxLC, a.minLET, a.maxLEB, H.minLVT,
                                            H.maxLVB, VN, VVD, ndrange=D.nVertices)
    end
    if o.del2 || o.del4
        olh_vel_div_cell!(backend, nthreads)(H.velDivCell, u, C.nEdgesOnCell, C.edgesOnCell,
                                             C.edgeSignOnCell, E.dvEdge, C.areaCell, a.minLC,
                                             a.maxLC, VN, VME, ndrange=C.nCells)
    end
    if o.del4
        olh_del2_edge!(backend, nthreads)(H.del2Edge, H.velDivCell, H.relVortV, E.cellsOnEdge,
                                          E.verticesOnEdge, E.dcEdge, E.dvEdge, a.minLEB, a.maxLET,
                                          VN, ndrange=E.nEdges)
    end
    if o.pv
        olh_vort_edge!(backend, nthreads)(H.normRelVortE, H.normPlanetVortE, H.normRelVortV,
                                          H.normPlanetVortV, E.verticesOnEdge, a.minLET, a.maxLEB,
                                          VN, ndrange=E.nEdges)
    end
    if o.del4
        olh_del2_vertex!(backend, nthreads)(H.del2RelVortV, H.del2Edge, D.edgesOnVertex,
                                            D.edgeSignOnVertex, D.areaTriangle, E.dcEdge, a.minLET,
                                            a.maxLEB, H.minLVT, H.maxLVB, VN, VVD,
                                            ndrange=D.nVertices)
        olh_del2_cell!(backend, nthreads)(H.del2DivCell, H.del2Edge, C.nEdgesOnCell, C.edgesOnCell,
                                          C.edgeSignOnCell, E.dvEdge, C.areaCell, a.minLEB,
                                          a.maxLET, a.minLC, a.maxLC, VN, VME, ndrange=C.nCells)
    end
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
    olh_pv_flux!(backend, nthreads)(tend, H.normRelVortE, H.normPlanetVortE, a.fluxHEdge, u,
                                    E.nEdgesOnEdge, E.edgesOnEdge, E.weightsOnEdge, a.minLEB,
                                    a.maxLET, VN, VMEE, Val(WithF), ndrange=E.nEdges)
    get(o, :ke, true) &&
        olh_ke_grad!(backend, nthreads)(tend, a.keCell, E.cellsOnEdge, E.dcEdge, a.minLEB,
                                        a.maxLET, VN, ndrange=E.nEdges)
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
    if o.del2
        visc = viscDel2 === nothing ? E.momentumDel2 : viscDel2
        olh_vel_diff!(backend, nthreads)(tend, H.velDivCell, H.relVortV, E.cellsOnEdge,
                                         E.verticesOnEdge, E.dcEdge, E.dvEdge, visc,
                                         ms === nothing ? nothing : ms.del2, a.minLEB, a.maxLET,
                                         VN, ndrange=E.nEdges)
    end
    if o.del4
        olh_vel_hyperdiff!(backend, nthreads)(tend, H.del2DivCell, H.del2RelVortV, E.cellsOnEdge,
                                              E.verticesOnEdge, E.dcEdge, E.dvEdge,
                                              E.momentumDel4, ms === nothing ? nothing : ms.del4,
                                              a.minLEB, a.maxLET, VN, ndrange=E.nEdges)
    end
    return nothing
end
