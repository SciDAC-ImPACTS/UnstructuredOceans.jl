using UnPack
using Accessors
using NCDatasets
using StructArrays

import Adapt
import KernelAbstractions as KA

###
### Types 
###

"""
    Cell

A type describing the location at the center of Primary Cell
"""
struct Cell end

"""
    Vertex

A type describing the location at the center of Dual Cells
"""
struct Vertex end

"""
    Edge

A type describing the location edge points where velocity is defined
"""
struct Edge end


### 
### Horizontal mesh struct
###

"""
    HorzMesh

A struct, comprised of SoA, describing a 2-D TRiSK mesh
"""
struct HorzMesh{PCT, DCT, ET}
    PrimaryCells::PCT
    DualCells::DCT
    Edges::ET
end

"""
"""
function Adapt.adapt_structure(backend, x::HorzMesh)
    return HorzMesh(Adapt.adapt(backend, x.PrimaryCells), 
                    Adapt.adapt(backend, x.DualCells),
                    Adapt.adapt(backend, x.Edges))
end

###
### Nodes of elements
###

# these are line segments
@kwdef struct Edges{I, FV, IV, FM, IM}
    # I   --> (I)nt
    # FT  --> (F)loat (V)ector
    # IT  --> (I)int  (V)ector
    # FM  --> (F)loat (M)atrix
    # IM  --> (I)int  (M)atrix

    # dimension info
    nEdges::I

    # coordinate information
    xᵉ::FV   # X coordinates of edge midpoints in cartesian space
    yᵉ::FV   # Y coordinates of edge midpoints in cartesian space
    zᵉ::FV   # Z coordinates of edge midpoints in cartesian space

    # coriolis parameter
    fᵉ::FV

    nEdgesOnEdge::IV # (n)umber of (E)dges (o) (E)dge

    # intra edge connectivity
    cellsOnEdge::IM    # (C)ells    (o)n (E)dge
    verticesOnEdge::IM # (V)ertices (o)n (E)dge

    # inter edge connectivity
    edgesOnEdge::IM   # (E)dges   (o)n (E)dge
    weightsOnEdge::FM # (W)eights (o)n (E)dge; reconstruction weights associated w/ EoE

    dvEdge::FV
    dcEdge::FV
    angleEdge::FV

    # 1 if the edge touches a missing (0) cell (solid wall), else 0
    boundaryEdge::IV

    # NOTE: wind forcing moved to ForcingVars (carried on the Mesh) in Phase 4;
    # it is no longer a mesh-geometry field.

    # del2 momentum viscosity [m^2 s^-1]; 0 means mixing is inactive.
    # Stored as a 1-element device array (not a bare Float64) so it can be passed
    # to the mixing kernel as a Const array. A by-value Float64 kernel argument is
    # classified Active by Enzyme under reverse-mode AD ("Active kernel arguments
    # not supported on GPU"); an array sourced from the Const mesh is inactive.
    momentumDel2::FV

    # biharmonic (del4) momentum viscosity, [ViscDel4 [m^4 s^-1], DivFactor];
    # ViscDel4 = 0 means the term is inactive. Device array for the same reason.
    momentumDel4::FV
end

###
### Elements of mesh 
###

# (P)rimary mesh cell
@kwdef struct PrimaryCells{I, FV, IV, IM} 
    # I   --> (I)nt
    # FV  --> (F)loat (V)ector 
    # IV  --> (I)int  (V)ector 
    # IM  --> (I)int  (M)atrix  
    
    # dimension info
    nCells::I
    maxEdges::I

    # coordinate information
    xᶜ::FV   # X coordinates of cell centers in cartesian space
    yᶜ::FV   # Y coordinates of cell centers in cartesian space
    zᶜ::FV   # Z coordinates of cell centers in cartesina space
    
    # coriolis parameter
    fᶜ::FV 

    nEdgesOnCell::IV # (n)umber of (E)dges (o)n (C)ell 

    # intra cell connectivity
    edgesOnCell::IM    # (E)dges    (o)n (C)ell; set of edges that define the boundary $P_i$
    verticesOnCell::IM # (V)ertices (o)n (C)ell

    # inter cell connectivity
    cellsOnCell::IM    # (C)ells    (o)n (C)ell
    edgeSignOnCell::IM # (E)dge (S)ign (o)n (C)ell; 

    # area of cell 
    areaCell::FV
end

# (D)ual mesh cell
@kwdef struct DualCells{I, FV, IM, FM}
    # I   --> (I)nt
    # FV  --> (F)loat (V)ector
    # IV  --> (I)int  (V)ector
    # IM  --> (I)int  (M)atrix
    # FM  --> (F)loat (M)atrix
    
    # dimension info
    nVertices::I
    vertexDegree::I

    # coordinate information
    xᵛ::FV   # X coordinate of vertices in cartesian space
    yᵛ::FV   # Y coordinate of vertices in cartesian space
    zᵛ::FV   # Z coordinate of vertices in cartesina space
    
    # coriolis parameter
    fᵛ::FV 

    # intra vertex connecivity 
    edgesOnVertex::IM # (E)dges (o)n (V)ertex; set of edges that define the boundary $D_i$
    cellsOnVertex::IM # (C)ells (o)n (V)ertex 
    
    # inter vertex connecivity
    edgeSignOnVertex::IM #(E)dge (S)ign (o)n Vertex

    # area of triangle
    areaTriangle::FV

    # area [m^2] of the kite (portion of a dual triangle) associated with each of
    # the cellsOnVertex; dim (vertexDegree, nVertices). Used to interpolate
    # cell-centred fields (e.g. layer thickness) onto vertices for the
    # vector-invariant potential-vorticity diagnostic.
    kiteAreasOnVertex::FM
end

stack(arr, N) = [Tuple(arr[:,i]) for i in 1:N]

function read_primary_mesh(ds)
    
    # get dimension info 
    nCells  = ds.dim["nCells"] 
    maxEdges = ds.dim["maxEdges"]

    # coordinate data 
    xᶜ = ds["xCell"][:]
    yᶜ = ds["yCell"][:]
    zᶜ = ds["zCell"][:]
    
    if haskey(ds, "fCell")
        fᶜ = ds["fCell"][:]
    else
        ## initalize coriolis as zero b/c not included in the base mesh
        fᶜ = zeros(eltype(xᶜ), nCells)
    end
    
    # intra connectivity
    edgesOnCell = ds["edgesOnCell"][:,:]
    verticesOnCell = ds["verticesOnCell"][:,:]

    # inter connectivity
    nEdgesOnCell = ds["nEdgesOnCell"][:]
    cellsOnCell = ds["cellsOnCell"][:,:]

    # edge sign on cell, empty for now will be popupated later
    edgeSignOnCell = zeros(eltype(nEdgesOnCell), (maxEdges, nCells))

    # Cell area
    areaCell = ds["areaCell"][:]

    PrimaryCells(nCells = nCells, maxEdges = maxEdges,
                 xᶜ = xᶜ, yᶜ = yᶜ, zᶜ = zᶜ, fᶜ = fᶜ, 
                 areaCell = areaCell,
                 edgesOnCell = edgesOnCell,
                 verticesOnCell = verticesOnCell,
                 cellsOnCell = cellsOnCell,
                 nEdgesOnCell = nEdgesOnCell,
                 edgeSignOnCell = edgeSignOnCell)
end

function read_dual_mesh(ds)

    # get dimension info 
    nVertices = ds.dim["nVertices"] 
    maxEdges  = ds.dim["maxEdges"]
    vertexDegree = ds.dim["vertexDegree"]

    # coordinate data 
    xᵛ = ds["xVertex"][:]
    yᵛ = ds["yVertex"][:]
    zᵛ = ds["zVertex"][:]
    
    if haskey(ds, "fVertex")
        fᵛ = ds["fVertex"][:]
    else
        # initalize coriolis as zero b/c not included in the base mesh
        fᵛ = zeros(eltype(xᵛ), nVertices)
    end

    # intra connectivity
    edgesOnVertex = ds["edgesOnVertex"][:,:]
    cellsOnVertex = ds["cellsOnVertex"][:,:]
    
    # get the integer type from the NetCDF file
    int_type = eltype(ds["edgesOnVertex"])
    # edge sign on vertex, empty for now will be popupated later
    edgeSignOnVertex = zeros(int_type, (maxEdges, nVertices))

    # Triangle area
    areaTriangle = ds["areaTriangle"][:]

    # kite areas (portion of each dual triangle per surrounding cell). Default to
    # zeros if absent — only the vector-invariant PV diagnostic consumes them.
    if haskey(ds, "kiteAreasOnVertex")
        kiteAreasOnVertex = ds["kiteAreasOnVertex"][:,:]
    else
        kiteAreasOnVertex = zeros(eltype(xᵛ), (vertexDegree, nVertices))
    end

    DualCells(nVertices = nVertices, vertexDegree = vertexDegree,
              xᵛ = xᵛ, yᵛ = yᵛ, zᵛ = zᵛ, fᵛ = fᵛ,
              edgesOnVertex = edgesOnVertex,
              cellsOnVertex = cellsOnVertex,
              edgeSignOnVertex = edgeSignOnVertex,
              areaTriangle = areaTriangle,
              kiteAreasOnVertex = kiteAreasOnVertex)
end

function read_edge_info(ds; momentumDel2::Float64 = 0.0,
                        momentumDel4::Float64 = 0.0, del4DivFactor::Float64 = 1.0)

    # dimension data
    nEdges = ds.dim["nEdges"]

    # coordinate data
    xᵉ = ds["xEdge"][:]
    yᵉ = ds["yEdge"][:]
    zᵉ = ds["zEdge"][:]

    if haskey(ds, "fEdge")
        fᵉ = ds["fEdge"][:]
    else
        fᵉ = zeros(eltype(xᵉ), nEdges)
    end

    nEdgesOnEdge = ds["nEdgesOnEdge"][:]

    # intra connectivity
    cellsOnEdge = ds["cellsOnEdge"][:,:]
    verticesOnEdge = ds["verticesOnEdge"][:,:]

    # inter connectivity. Stored EDGE-MAJOR ([nEdges, maxEdges2]) — transposed from
    # the file's [maxEdges2, nEdges] — so the coriolis/advection kernel, whose threads
    # map to iEdge, reads neighbour data with a coalesced (unit-stride across a warp)
    # pattern. The file layout made consecutive threads stride maxEdges2 apart, which is
    # uncoalesced and becomes DRAM-bandwidth-bound once these arrays spill the L2 cache
    # at high resolution (the source of that kernel's super-linear GPU scaling). This is
    # the only consumer of their 2-D layout, so the transpose is local to this kernel.
    edgesOnEdge = permutedims(ds["edgesOnEdge"][:,:])
    weightsOnEdge = permutedims(ds["weightsOnEdge"][:,:])

    dvEdge = ds["dvEdge"][:]
    dcEdge = ds["dcEdge"][:]
    angleEdge = ds["angleEdge"][:]

    # boundary mask: 1 if either neighbour cell is missing (index 0)
    boundaryEdge = Int32.(vec(any(cellsOnEdge .== 0; dims=1)))

    Edges(nEdges = nEdges,
          xᵉ = xᵉ, yᵉ = yᵉ, zᵉ = zᵉ, fᵉ = fᵉ,
          nEdgesOnEdge = nEdgesOnEdge,
          cellsOnEdge = cellsOnEdge,
          verticesOnEdge = verticesOnEdge,
          edgesOnEdge = edgesOnEdge,
          weightsOnEdge = weightsOnEdge,
          dvEdge = dvEdge,
          dcEdge = dcEdge,
          angleEdge = angleEdge,
          boundaryEdge = boundaryEdge,
          # wrap scalar viscosity in a 1-element array (see Edges struct comment)
          momentumDel2 = [momentumDel2],
          momentumDel4 = [momentumDel4, del4DivFactor])
end

function sign_index_field!(primaryCells::PrimaryCells, edges::Edges)
    
    @unpack cellsOnEdge = edges
    @unpack nCells, edgeSignOnCell, nEdgesOnCell, edgesOnCell = primaryCells

    @inbounds for iCell in 1:nCells, i in 1:nEdgesOnCell[iCell]
         
        iEdge = edgesOnCell[i, iCell]
        
        # vector points from cell 1 to cell 2
        if iCell == cellsOnEdge[1, iEdge]
            edgeSignOnCell[i, iCell] = -1
        else 
            edgeSignOnCell[i, iCell] = 1
        end 
    end    
    
    # PrimaryCell struct is immutable so need to use Accessor package,
    @reset primaryCells.edgeSignOnCell = edgeSignOnCell
end 

function sign_index_field!(dualMesh::DualCells, edges::Edges)
    
    @unpack verticesOnEdge = edges
    @unpack vertexDegree, nVertices, edgeSignOnVertex, edgesOnVertex = dualMesh 

    for iVertex in 1:nVertices, i in 1:vertexDegree

        @inbounds iEdge = edgesOnVertex[i, iVertex]
        iEdge == 0 && continue

        # vector points from cell 1 to cell 2
        if iVertex == verticesOnEdge[1, iEdge]
            @inbounds edgeSignOnVertex[i, iVertex] = -1
        else
            @inbounds edgeSignOnVertex[i, iVertex] = 1
        end
    end    
    
    # DualCell struct is immutable so need to use Accessor package,
    @reset dualMesh.edgeSignOnVertex = edgeSignOnVertex
end 

"""
    read_horz_mesh(meshPath; backend=KernelAbstractions.CPU(),
                 momentumDel2=0.0) -> HorzMesh

Read an MPAS horizontal mesh from the NetCDF file at `meshPath` and return a
[`HorzMesh`](@ref) with its arrays allocated on `backend`.

Builds the primary cells, dual cells, and edges (including the boundary-edge mask
and the edge sign fields). `momentumDel2` sets the Laplacian viscosity ``\\nu_2``
``[\\mathrm{m^2\\,s^{-1}}]`` stored on the edges (0 disables lateral mixing).
Wind-stress forcing now lives in [`ForcingVars`](@ref) on the [`Mesh`](@ref),
built separately (see `ocn_setup_mesh`), not on the horizontal mesh.
"""
# Omega HorzMesh::computeCoriolis (Omega develop, PR #714): on a spherical mesh
# the Coriolis parameter is 2 Omega sin(lat) at cells, edges and vertices, with
# Omega = pcd::angular_velocity (7292115e-11 rad/s, GRS80); any fCell/fEdge/fVertex
# in the mesh file is ignored. Planar meshes keep the values read from the file.
# Computed on the host with the C library sin, as Omega's CPU build.
const OMEGA_TWO_OMEGA = 2.0 * 7292115.0e-11

function compute_sphere_coriolis!(ds, PrimaryMesh, DualMesh, edges)
    sph = lowercase(strip(string(global_attrib(ds, ("on_a_sphere", "OnSphere"), "NO"))))
    sph in ("yes", "true") || return nothing
    for (f, name) in ((PrimaryMesh.fᶜ, "latCell"), (DualMesh.fᵛ, "latVertex"), (edges.fᵉ, "latEdge"))
        haskey(ds, name) || error("spherical mesh without $name: cannot compute the Coriolis parameter")
        lat = Array{Float64}(ds[name][:])
        f .= OMEGA_TWO_OMEGA .* libm_sin.(lat)
    end
    return nothing
end

function read_horz_mesh(meshPath::String; backend=KA.CPU(),
                      momentumDel2::Float64 = 0.0,
                      momentumDel4::Float64 = 0.0, del4DivFactor::Float64 = 1.0,
                      sphere_coriolis::Bool = false)

    ds = open_model_dataset(meshPath)

    PrimaryMesh = read_primary_mesh(ds)
    DualMesh    = read_dual_mesh(ds)
    edges       = read_edge_info(ds; momentumDel2 = momentumDel2,
                                 momentumDel4 = momentumDel4, del4DivFactor = del4DivFactor)
    sphere_coriolis && compute_sphere_coriolis!(ds, PrimaryMesh, DualMesh, edges)
    
    # set the edge sign on cells (primary mesh)
    sign_index_field!(PrimaryMesh, edges)
    # set the edge sign on vertices (dual mesh)
    sign_index_field!(DualMesh, edges)
    
    mesh = HorzMesh(PrimaryMesh, DualMesh, edges)
    
    # move the horizontal mesh struct to requested backend
    # NOTE: this does not happen earlier (i.e. in constructors of PrimaryCells,
    #       DualCells, Edges) b/c of the uninitialized fields in the mesh 
    #       strucutres which are populated above. It's more efficent to have
    #       those calculations happen on CPU (I think)
    Adapt.adapt_structure(backend, mesh)
end

function Adapt.adapt_structure(to, edges::Edges)
    return Edges(nEdges = edges.nEdges,
                 xᵉ = Adapt.adapt(to, edges.xᵉ),
                 yᵉ = Adapt.adapt(to, edges.yᵉ),
                 zᵉ = Adapt.adapt(to, edges.zᵉ),
                 fᵉ = Adapt.adapt(to, edges.fᵉ),
                 nEdgesOnEdge = Adapt.adapt(to, edges.nEdgesOnEdge),
                 cellsOnEdge = Adapt.adapt(to, edges.cellsOnEdge),
                 verticesOnEdge = Adapt.adapt(to, edges.verticesOnEdge),
                 edgesOnEdge = Adapt.adapt(to, edges.edgesOnEdge),
                 weightsOnEdge = Adapt.adapt(to, edges.weightsOnEdge),
                 dvEdge = Adapt.adapt(to, edges.dvEdge),
                 dcEdge = Adapt.adapt(to, edges.dcEdge),
                 angleEdge = Adapt.adapt(to, edges.angleEdge),
                 boundaryEdge = Adapt.adapt(to, edges.boundaryEdge),
                 momentumDel2 = Adapt.adapt(to, edges.momentumDel2),
                 momentumDel4 = Adapt.adapt(to, edges.momentumDel4))
end

function Adapt.adapt_structure(to, cells::PrimaryCells)
    return PrimaryCells(nCells = cells.nCells,
                        maxEdges = cells.maxEdges,
                        xᶜ = Adapt.adapt(to, cells.xᶜ),
                        yᶜ = Adapt.adapt(to, cells.yᶜ),
                        zᶜ = Adapt.adapt(to, cells.zᶜ),
                        fᶜ = Adapt.adapt(to, cells.fᶜ),
                        nEdgesOnCell = Adapt.adapt(to, cells.nEdgesOnCell),
                        edgesOnCell = Adapt.adapt(to, cells.edgesOnCell),
                        verticesOnCell = Adapt.adapt(to, cells.verticesOnCell),
                        cellsOnCell = Adapt.adapt(to, cells.cellsOnCell),
                        edgeSignOnCell = Adapt.adapt(to, cells.edgeSignOnCell),
                        areaCell = Adapt.adapt(to, cells.areaCell))
end

function Adapt.adapt_structure(to, duals::DualCells)
    return DualCells(nVertices = duals.nVertices,
                     vertexDegree = duals.vertexDegree,
                     xᵛ = Adapt.adapt(to, duals.xᵛ),
                     yᵛ = Adapt.adapt(to, duals.yᵛ),
                     zᵛ = Adapt.adapt(to, duals.zᵛ),
                     fᵛ = Adapt.adapt(to, duals.fᵛ),
                     edgesOnVertex = Adapt.adapt(to, duals.edgesOnVertex),
                     cellsOnVertex = Adapt.adapt(to, duals.cellsOnVertex),
                     edgeSignOnVertex = Adapt.adapt(to, duals.edgeSignOnVertex),
                     areaTriangle = Adapt.adapt(to, duals.areaTriangle),
                     kiteAreasOnVertex = Adapt.adapt(to, duals.kiteAreasOnVertex))
end
