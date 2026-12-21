"""
Manufactured-solution source term for the momentum equation, ported from Omega's
`ManufacturedSolution::ManufacturedVelocityTendency` (CustomTendencyTerms.cpp;
Bishnu et al. 2024). With phase ``\\theta = k_x x + k_y y - \\omega t``:
```math
S_u = \\eta_0\\left[(-f + g k_x)\\cos\\theta + \\omega\\sin\\theta
       - \\tfrac12\\eta_0(k_x+k_y)\\sin 2\\theta\\right],\\quad
S_v = \\eta_0\\left[( f + g k_y)\\cos\\theta + \\dots\\right]
```
plus ``\\nu_2\\eta_0(k_x^2+k_y^2)\\cos\\theta`` (del2) and
``-\\nu_4\\eta_0(k_x^4+k_y^4+k_x^2k_y^2)\\cos\\theta`` (del4) when those terms are
on, projected onto the edge normal: ``\\cos(\\alpha_e) S_u + \\sin(\\alpha_e) S_v``.
Parameters come from `Mesh.Forcing.manufactured` (see `manufactured_params`);
the stage time (seconds since the run start) from the 1-element device array
`stageTime`, so no host scalar enters the kernel (AD-safe).
"""
abstract type ManufacturedSolutionForcing <: AbstractForcing end

function forcing_tendency!(Tend::TendencyVars,
                           Diag::DiagnosticVars,
                           Mesh::Mesh,
                           ::Type{ManufacturedSolutionForcing};
                           stageTime=nothing,
                           controls=nothing,
                           nthreads=DEFAULT_NTHREADS)
    stageTime === nothing &&
        error("ManufacturedSolutionForcing needs the stage time (stageTime kwarg)")
    backend = KA.get_backend(Tend.tendNormalVelocity)
    @unpack Edges = Mesh.HorzMesh
    @unpack nEdges, xᵉ, yᵉ, fᵉ, angleEdge = Edges
    nVertLevels = Mesh.VertMesh.nVertLevels
    kernel! = manufactured_velocity_kernel!(backend, nthreads)
    kernel!(Tend.tendNormalVelocity, xᵉ, yᵉ, fᵉ, angleEdge,
            control_array(controls, Val(:manufactured), Mesh.Forcing.manufactured),
            stageTime, nEdges,
            ndrange=(nEdges, nVertLevels))
    return nothing
end

@kernel function manufactured_velocity_kernel!(tendency,
                                               xEdge, yEdge,
                                               fEdge, angleEdge,
                                               p, stageTime,
                                               arrayLength)
    iEdge, k = @index(Global, NTuple)
    if iEdge < arrayLength + 1
        @inbounds begin
            eta0 = p[2]; kx = p[3]; ky = p[4]; ω = p[5]; g = p[6]
            visc2 = p[7]; visc4 = p[8]
            θ  = kx * xEdge[iEdge] + ky * yEdge[iEdge] - ω * stageTime[1]
            c  = cos(θ)
            s0 = ω * sin(θ) - 0.5 * eta0 * (kx + ky) * sin(2θ)
            kx2 = kx * kx; ky2 = ky * ky
            visc = visc2 * (kx2 + ky2) - visc4 * (kx2 * kx2 + ky2 * ky2 + kx2 * ky2)
            U = eta0 * ((-fEdge[iEdge] + g * kx) * c + s0) + visc * eta0 * c
            V = eta0 * (( fEdge[iEdge] + g * ky) * c + s0) + visc * eta0 * c
            tendency[k, iEdge] += cos(angleEdge[iEdge]) * U + sin(angleEdge[iEdge]) * V
        end
    end
end
