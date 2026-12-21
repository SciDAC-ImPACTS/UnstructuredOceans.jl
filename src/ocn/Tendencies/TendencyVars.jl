#abstract type StateVar end 
#normalVelocity <: StateVar
#layerThickness <: StateVar
#temperature <: StateVar
#salinty <: StateVar

"""
    TracerScratch

Work arrays for the tracer transport terms (Omega `TracerHorzAdvOnCell` FCT
arrays and `VertAdv` fluxes), all on the model backend:

- `hoFlux`, `loFlux` — high-/low-order horizontal tracer fluxes on edges
  `(nTracers, nVertLevels, nEdges)`;
- `tracerMin`, `tracerMax`, `flxIn`, `flxOut`, `work` — per-cell FCT bounds,
  scale factors and the accumulated advection tendency `(nTracers, nVertLevels, nCells)`;
- `provTracers` — tracers after horizontal advection only (vertical FCT input);
- `hProv`, `hProvInv` — provisional thickness after the horizontal thickness
  flux, and its inverse `(nVertLevels, nCells)`;
- `vertVelocity` — Omega `TotalVerticalTransportPseudoVelocity` on layer
  interfaces `(nVertLevels+1, nCells)` (interface `k` is the top of layer `k`);
- `vertFlux`, `vertLoFlux` — vertical tracer fluxes `(nTracers, nVertLevels+1, nCells)`.
"""
struct TracerScratch{FV2, FV3}
    hoFlux::FV3
    loFlux::FV3
    tracerMin::FV3
    tracerMax::FV3
    flxIn::FV3
    flxOut::FV3
    work::FV3
    provTracers::FV3
    hProv::FV2
    hProvInv::FV2
    vertVelocity::FV2
    vertFlux::FV3
    vertLoFlux::FV3
end

function TracerScratch(backend, nTracers, nVertLevels, nCells, nEdges)
    z3(a, b, c) = KA.zeros(backend, Float64, a, b, c)
    z2(a, b) = KA.zeros(backend, Float64, a, b)
    TracerScratch(z3(nTracers, nVertLevels, nEdges), z3(nTracers, nVertLevels, nEdges),
                  z3(nTracers, nVertLevels, nCells), z3(nTracers, nVertLevels, nCells),
                  z3(nTracers, nVertLevels, nCells), z3(nTracers, nVertLevels, nCells),
                  z3(nTracers, nVertLevels, nCells), z3(nTracers, nVertLevels, nCells),
                  z2(nVertLevels, nCells), z2(nVertLevels, nCells),
                  z2(nVertLevels + 1, nCells),
                  z3(nTracers, nVertLevels + 1, nCells), z3(nTracers, nVertLevels + 1, nCells))
end

function Adapt.adapt_structure(to, x::TracerScratch)
    TracerScratch((Adapt.adapt(to, getfield(x, f)) for f in fieldnames(TracerScratch))...)
end

mutable struct TendencyVars{F<:AbstractFloat, FV2 <: AbstractArray{F,2}, FV3 <: AbstractArray{F,3}, TS}
    
    # var: time tendency of normal component of velociy [m s^{-2}]
    # dim: (nVertLevels, nEdges), Time?)
    tendNormalVelocity::FV2

    # var: time tendency of layer thickness [m s^{-1}]
    # dim: (nVertLevels, nCells), Time?)
    tendLayerThickness::FV2

    # var: time tendency of the thickness-weighted tracers [tracer units m s^{-1}]
    # dim: (nTracers, nVertLevels, nCells)
    tendTracers::FV3

    # work arrays of the tracer transport terms
    tracerScratch::TS
    
    #= UNUSED FOR NOW:
    # var: time tendency of potential temperature [\deg C s^{-1}]
    # dim: (nVertLevels, nCells), Time?)
    temperatureTend::FV2

    # var: time tendency of salinity measured as change in practical 
    #      salinity unit per second [PSU s^{-1}]
    # dim: (nVertLevels, nCells), Time?)
    salinityTend::FV2

    # NOTE: I don't think this needs to be a Tendency term. 
    # var: time tendency of sea-surface height [m s^{-1}]
    # dim: (nCells), Time?)
    tendSSH::Array{F,1}
    =#

    function TendencyVars(tendNormalVelocity::AT2D,
                          tendLayerThickness::AT2D,
                          tendTracers::AT3D,
                          tracerScratch::TS) where {AT2D, AT3D, TS}

        # pack all the arguments into a tuple for type and backend checking
        args = (tendNormalVelocity, tendLayerThickness, tendTracers)
        
        # check the type names; irrespective of type parameters
        # (e.g. `Array` instead of `Array{Float64, 1}`)
        check_typeof_args(args)
        # check that all args are on the same backend
        check_args_backend(args)
        # check that all args have the same `eltype` and get that type
        type = check_eltype_args(args)

        new{type, AT2D, AT3D, TS}(tendNormalVelocity, tendLayerThickness, tendTracers,
                                  tracerScratch)
    end
end 

function TendencyVars(tendNormalVelocity, tendLayerThickness)
    nV, nC = size(tendLayerThickness)
    nE = size(tendNormalVelocity, 2)
    backend = KA.get_backend(tendLayerThickness)
    TendencyVars(tendNormalVelocity, tendLayerThickness,
                 KA.zeros(backend, Float64, 0, nV, nC), TracerScratch(backend, 0, nV, nC, nE))
end

function Adapt.adapt_structure(to, x::TendencyVars)
    TendencyVars(Adapt.adapt(to, x.tendNormalVelocity), Adapt.adapt(to, x.tendLayerThickness),
                 Adapt.adapt(to, x.tendTracers), Adapt.adapt(to, x.tracerScratch))
end

"""
    TendencyVars(Mesh; backend=KernelAbstractions.CPU(), nTracers=0)

Allocate the tendency accumulators (and the tracer work arrays for `nTracers`
tracers) on `backend`.
"""
function TendencyVars(Mesh::Mesh; backend=KernelAbstractions.CPU(), nTracers::Integer=0)
        
    @unpack HorzMesh, VertMesh = Mesh    
    @unpack PrimaryCells, Edges = HorzMesh

    nEdges = Edges.nEdges
    nCells = PrimaryCells.nCells
    nVertLevels = VertMesh.nVertLevels

    # create zero vectors to store tendecy vars on the desired backend
    tendNormalVelocity = zeros(Float64, nVertLevels, nEdges) 
    tendLayerThickness = KA.zeros(backend, Float64, nVertLevels, nCells)



    TendencyVars(Adapt.adapt(backend, tendNormalVelocity), tendLayerThickness,
                 KA.zeros(backend, Float64, nTracers, nVertLevels, nCells),
                 TracerScratch(backend, nTracers, nVertLevels, nCells, nEdges))
end 

function axb!(a::Array{T,2}, x::T, b::Array{T,2}) where {T<:AbstractFloat}
    m,n = size(a)

    @boundscheck (m,n) == size(b) || throw(BoundsError())

    @inbounds for j ∈ 1:n
        for i ∈ 1:m
           a[i,j] += x*b[i,j]
        end
    end
end 

