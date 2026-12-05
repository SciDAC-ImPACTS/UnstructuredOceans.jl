"""
Manufactured-solution source term for the thickness equation, ported from
Omega's `ManufacturedSolution::ManufacturedThicknessTendency`
(CustomTendencyTerms.cpp). With ``\\theta = k_x x + k_y y - \\omega t``:
```math
S_h = \\eta_0\\left[-H_0(k_x+k_y)\\sin\\theta - \\omega\\cos\\theta
       + \\eta_0(k_x+k_y)\\cos 2\\theta\\right]
```
added to every layer (the test is single-layer).
"""
abstract type AbstractThicknessForcing end
abstract type ManufacturedThicknessForcing <: AbstractThicknessForcing end

function thickness_forcing_tendency!(Tend::TendencyVars, Mesh::Mesh,
                                     ::Type{ManufacturedThicknessForcing};
                                     stageTime=nothing, nthreads=DEFAULT_NTHREADS)
    stageTime === nothing &&
        error("ManufacturedThicknessForcing needs the stage time (stageTime kwarg)")
    backend = KA.get_backend(Tend.tendLayerThickness)
    @unpack PrimaryCells = Mesh.HorzMesh
    @unpack nCells, xᶜ, yᶜ = PrimaryCells
    nVertLevels = Mesh.VertMesh.nVertLevels
    kernel! = manufactured_thickness_kernel!(backend, nthreads)
    kernel!(Tend.tendLayerThickness, xᶜ, yᶜ, Mesh.Forcing.manufactured, stageTime,
            nCells, ndrange=(nCells, nVertLevels))
    return nothing
end

@kernel function manufactured_thickness_kernel!(tendency, @Const(xCell), @Const(yCell),
                                                @Const(p), @Const(stageTime),
                                                arrayLength)
    iCell, k = @index(Global, NTuple)
    if iCell < arrayLength + 1
        @inbounds begin
            H0 = p[1]; eta0 = p[2]; kx = p[3]; ky = p[4]; ω = p[5]
            θ = kx * xCell[iCell] + ky * yCell[iCell] - ω * stageTime[1]
            tendency[k, iCell] += eta0 * (-H0 * (kx + ky) * sin(θ) - ω * cos(θ) +
                                          eta0 * (kx + ky) * cos(2θ))
        end
    end
end
