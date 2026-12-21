module NormalVelocity

export compute_normal_velocity_tendency!, WindForcing, ManufacturedSolutionForcing,
       linearCoriolis, vectorInvariant, vectorInvariantSplit, Del2, Del4,
       noCoriolis, vectorInvariantRelative, split_base_coriolis,
       sshGradient, noPressureGradient

using UnPack
using KernelAbstractions
using UnstructuredOceans: TendencyVars, PrognosticVars, DiagnosticVars, Mesh, ZeroOutVector!,
            DivergenceOnCell!, CurlOnVertex!,
            DEFAULT_NTHREADS, control_array, static_foreach, static_reduce

# include tendency methods
include("pressure_gradient.jl")
include("horizontal_advection_and_coriolis.jl")
include("vector_invariant.jl")
include("horizontal_momentum_mixing.jl")
include("wind_forcing.jl")
include("manufactured_solution.jl")

"""
    compute_normal_velocity_tendency!(Tend, Prog, Diag, Mesh;
                                      coriolis=linearCoriolis, viscDel2=nothing, nthreads=...)

Assemble the normal-velocity tendency: pressure gradient + Coriolis/advection +
lateral mixing + forcing. `coriolis` selects the momentum-advection scheme as a
**type** (compile-time, so it is AD-safe as an Enzyme `Const`): `linearCoriolis`
(default; the ``\\sum w f u`` term used by the barotropic gyre / IGW) or
`vectorInvariant` (nonlinear ``q\\,\\mathbf{k}\\times(h\\mathbf{v})+\\nabla K``).
`forcings` is a tuple of `AbstractForcing` types applied in order (default
`(WindForcing,)`); each is dispatched to a `forcing_tendency!` method, so adding a
forcing is a new type + method, not an edit here. `viscDel2` is the Laplacian
viscosity as a length-1 device array; `nothing` (the default) means the mesh value
`Mesh.HorzMesh.Edges.momentumDel2`. `pressureGradient` selects the
pressure-gradient term (`sshGradient`, or `noPressureGradient` for the
split-explicit baroclinic tendency). `controls` (a NamedTuple or `nothing`)
replaces mesh parameters by separate arrays for AD (see [`control_array`](@ref)).
"""
function compute_normal_velocity_tendency!(Tend::TendencyVars,
                                        Prog::PrognosticVars,
                                        Diag::DiagnosticVars,
                                        Mesh::Mesh;
                                        coriolis::Type{<:Coriolis}=linearCoriolis,
                                        forcings::Tuple=(WindForcing,),
                                        viscDel2=nothing,
                                        controls=nothing,
                                        stageTime=nothing,
                                        mixing::Tuple=(Del2,),
                                        pressureGradient::Type{<:PressureGradient}=sshGradient,
                                        nthreads=DEFAULT_NTHREADS)
    backend = KernelAbstractions.get_backend(Tend.tendNormalVelocity)
    nEdges = Mesh.HorzMesh.Edges.nEdges
    nVertLevels = Mesh.VertMesh.nVertLevels
    kernel! = ZeroOutVector!(backend, nthreads)
    kernel!(Tend.tendNormalVelocity, nEdges, ndrange=(nEdges, nVertLevels))

    pressure_gradient_tendency!(
        Tend, Prog, Diag, Mesh, pressureGradient; nthreads=nthreads)

    horizontal_advection_and_coriolis_tendency!(
        Tend, Prog, Diag, Mesh, coriolis; nthreads=nthreads)

    # lateral mixing terms (compile-time tuple: Del2 and/or Del4)
    for term in mixing
        horizontal_momentum_mixing_tendency!(
            Tend, Prog, Diag, Mesh, term; viscDel2=viscDel2, controls=controls,
            nthreads=nthreads)
    end

    # Apply each configured forcing (dispatched by type). The tuple is a
    # compile-time constant, so this is AD-safe and unrolls with no runtime cost.
    for forcing in forcings
        forcing_tendency!(Tend, Diag, Mesh, forcing; stageTime=stageTime, controls=controls,
                          nthreads=nthreads)
    end

end

end
