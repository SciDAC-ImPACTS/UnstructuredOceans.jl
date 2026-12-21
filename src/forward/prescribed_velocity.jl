# Prescribed velocity (Omega TimeStepper::prescribeVelocity, State.PrescribeVelocityType).
#
# Omega calls prescribeState at the start of every Runge-Kutta stage on the
# stage state. In Omega develop (PR #715, 0e560b5d30) RungeKutta4Stepper::doStep
# prescribes the provisional state of stage s at the stage time
# t^n + RKC[s] dt (t^n, t^n + dt/2, t^n + dt/2, t^n + dt), the time at which the
# tendencies are evaluated. (Omega e17561c accumulated ForcingStageTime +=
# RKA[s] dt, i.e. t^n, t^n + dt/2, t^n + dt, t^n + 2dt.) Develop also prescribes
# the new state at t^{n+1} at the end of the step (PR #737), which for these
# modes equals the prescribe of prepareNextStep that this port already does.
#
# - `PrescribeNone`, `PrescribeInit`: no-op inside a step (for "Init" Omega copies
#   the stage state's velocity onto itself; the velocity stays at its initial
#   value because all momentum tendencies are off for these tasks).
# - `PrescribeNonDivergent`, `PrescribeDivergent`: the analytic Nair & Lauritzen
#   (2010) deformational flows with period τ = 12 days, evaluated at the elapsed
#   time and projected on the edge normals (Omega uses REarth).

abstract type PrescribeVelocity end
abstract type PrescribeNone <: PrescribeVelocity end
abstract type PrescribeInit <: PrescribeVelocity end
abstract type PrescribeNonDivergent <: PrescribeVelocity end
abstract type PrescribeDivergent <: PrescribeVelocity end

"""
    prescribe_velocity!(u, Mesh, simTime, dt, ::Val{C}, mode)

Overwrite the normal velocity `u` (`nVertLevels × nEdges`) with the prescribed
flow of `mode` at elapsed time `simTime[1] + C*dt[1]` (seconds since the start of
the run). A no-op for [`PrescribeNone`](@ref)/[`PrescribeInit`](@ref).
"""
prescribe_velocity!(u, Mesh, simTime, dt, ::Val, ::Type{<:Union{PrescribeNone, PrescribeInit}};
                    nthreads=DEFAULT_NTHREADS) = nothing

function prescribe_velocity!(u, Mesh, simTime, dt, ::Val{C},
                             mode::Type{<:Union{PrescribeNonDivergent, PrescribeDivergent}};
                             nthreads=DEFAULT_NTHREADS) where {C}
    simTime === nothing && error("prescribed velocity $mode needs the simulation time (simTime)")
    backend = KernelAbstractions.get_backend(u)
    T = Mesh.Transport
    E = Mesh.HorzMesh.Edges
    prescribe_velocity_kernel!(backend, nthreads)(
        u, T.latEdge, T.lonEdge, E.angleEdge, E.boundaryEdge, T.sphereRadius, simTime, dt,
        Val(C), Val(mode === PrescribeDivergent), Val(Mesh.VertMesh.nVertLevels),
        ndrange=E.nEdges)
    return nothing
end

@kernel function prescribe_velocity_kernel!(u, latEdge, lonEdge, angleEdge,
                                            boundaryEdge, radius, simTime,
                                            dt, ::Val{C}, ::Val{DIV},
                                            ::Val{NV}) where {C, DIV, NV}
    e = @index(Global, Linear)
    @inbounds if boundaryEdge[e] != 1
        tau = 12.0 * 86400.0
        t = simTime[1] + C * dt[1]
        lat = latEdge[e]
        lonp = lonEdge[e] - 2.0 * π * t / tau
        ct = cos(π * t / tau)
        uu = 0.0
        vv = 0.0
        if DIV
            uu = (1.0 / tau) * (-5.0 * sin(lonp / 2)^2 * sin(2.0 * lat) * cos(lat)^2 * ct +
                                2.0 * π * cos(lat))
            vv = (2.5 / tau) * sin(lonp) * cos(lat)^3 * ct
        else
            uu = (1 / tau) * (10.0 * sin(lonp)^2 * sin(2.0 * lat) * ct + 2.0 * π * cos(lat))
            vv = (10.0 / tau) * sin(2.0 * lonp) * cos(lat) * ct
        end
        un = radius[1] * (uu * cos(angleEdge[e]) + vv * sin(angleEdge[e]))
        for k in 1:NV
            u[k, e] = un
        end
    end
end
