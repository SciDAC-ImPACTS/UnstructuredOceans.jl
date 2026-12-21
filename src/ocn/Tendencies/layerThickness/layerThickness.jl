module LayerThickness

export compute_layer_thickness_tendency!, ManufacturedThicknessForcing

using UnPack
using KernelAbstractions 
using GPUArraysCore: @allowscalar
using UnstructuredOceans: TendencyVars, PrognosticVars, DiagnosticVars, Mesh, ZeroOutVector!,
            DEFAULT_NTHREADS, control_array, static_foreach

const KA = KernelAbstractions

include("horizontal_advection.jl")
include("manufactured_solution.jl")

function compute_layer_thickness_tendency!(Tend::TendencyVars,
                                        Prog::PrognosticVars,
                                        Diag::DiagnosticVars,
                                        Mesh::Mesh;
                                        thicknessForcings::Tuple=(),
                                        stageTime=nothing,
                                        controls=nothing,
                                        thicknessFlux::Val=Val(true),
                                        nthreads=DEFAULT_NTHREADS)
    backend = KA.get_backend(Tend.tendLayerThickness)
    nCells = Mesh.HorzMesh.PrimaryCells.nCells
    nVertLevels = Mesh.VertMesh.nVertLevels
    kernel! = ZeroOutVector!(backend, nthreads)
    kernel!(Tend.tendLayerThickness, nCells, ndrange=(nCells, nVertLevels))

    # compute horizontal advection of layer thickness (Omega
    # ThicknessFluxTendencyEnable; off -> the thickness tendency is just the forcing)
    if thicknessFlux === Val(true)
        horizontal_advection_tendency!(
            Tend, Prog, Diag, Mesh; nthreads=nthreads)
    end

    # source terms dispatched by type (compile-time tuple, AD-safe)
    for forcing in thicknessForcings
        thickness_forcing_tendency!(Tend, Mesh, forcing; stageTime=stageTime, controls=controls,
                                    nthreads=nthreads)
    end
end

end
