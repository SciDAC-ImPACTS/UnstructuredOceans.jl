# ---------------------------------------------------------------------------
# Omega multilayer (pseudo-height) dynamics: the split-explicit RK2 stepper of
# Omega e17561c with the Milestone 3 vertical physics wired in.
# ---------------------------------------------------------------------------
#
# Ported from components/omega/src:
#   timeStepping/SplitExplicitRK2Stepper.cpp      doStep and its stages
#   timeStepping/SplitExplicitBarotropicPCStepper.cpp  barotropic subcycle
#   timeStepping/SplitExplicitInit.cpp            velocity split, barotropic pressure
#   timeStepping/TimeStepper.cpp                  update*ByTend, prepareNextStep,
#                                                 applyImplicitVerticalMixing
#   ocn/AuxiliaryState.cpp                        computeMomVertAux, computeMomAux,
#                                                 computePseudoThicknessTracerAux
#   ocn/VertAdv.cpp                               vertical pseudo-velocities, thickness
#                                                 and velocity vertical advection
#   ocn/Tendencies.cpp, ocn/TendencyTerms.h       velocity / thickness / tracer tendencies
#   ocn/VertMix.cpp                               VertMixImplicit
#
# Per stage Omega computes pressure -> specific volume -> geometric z (then the
# depth-mean specific volume, N^2 and the ALE target thickness); the
# FiniteVolume (or Centered) pressure gradient replaces the SSH gradient, the
# barotropic pressure anomaly gradient is added to every layer and removed
# again by the barotropic subcycle; implicit vertical mixing of momentum (with
# implicit bottom drag) and tracers is applied after every full step.
#
# The prognostic layer variable is Omega's pseudo-thickness (`PseudoThickness`,
# stored in `Prog.layerThickness`); `Prog.ssh` holds Omega's `SshCell`
# (`GeomZInterface` at the top of the column). The barotropic pressure anomaly
# and the baroclinic velocity live in the [`OmegaLayered`](@ref) state.
#
# The vertical and split-explicit terms below are written to reproduce Omega's
# arithmetic (same operations, same order: sums over layers and edges in
# Omega's sequential order). The horizontal momentum terms that already exist
# (relative-vorticity PV flux, KE gradient, del4) and the tracer transport
# kernels of Milestone 2 are reused.
#
# AD notes: every kernel has static (Val) loop bounds with masks, scalars are
# read from 1-element device arrays, and no host synchronization happens inside
# a step. Non-smooth operations: the FCT limiters, the vertical-mixing switches
# (see OmegaVertMix) and sqrt(KE) in the bottom drag.

using KernelAbstractions
using .OmegaConstants: Gravity, RhoSw
const OL_RHOG = RhoSw * Gravity          # Omega `constexpr Real RhoGravity = RhoSw * Gravity`
const OL_FILL = OmegaConstants.FillValueReal   # Omega FillValueReal (NC_FILL_DOUBLE)

"""
    OmegaLayered{O}

State and options of Omega's multilayer split-explicit dynamics, carried in the
`physics` NamedTuple (key `layered`) built by [`ocn_physics`](@ref) for an Omega
configuration with more than one layer and `TimeStepper: SplitExplicitRK2`.

`O` is a NamedTuple of compile-time options (switches of Omega's `Tendencies`,
`VertMix`, `PressureGrad`, `Eos` groups). `a` holds the device arrays: vertical
coordinate (pressure, geometric height, target thickness), equation of state
(specific volume and derivatives, N², depth-mean specific volume), auxiliary
edge thicknesses, vertical pseudo-velocities, the split-explicit scratch
(barotropic pressure anomaly, baroclinic velocity, barotropic subcycle) and the
vertical-mixing coefficients and work arrays. `eos` is an `OmegaEos` EOS.
Scalars that enter kernels are 1-element device arrays (`a.vmixParams`,
`a.dragParams`, `a.piston`).
"""
struct OmegaLayered{O, A, E}
    a::A
    eos::E
end
OmegaLayered(opts::NamedTuple, a, eos) = OmegaLayered{opts, typeof(a), typeof(eos)}(a, eos)
layered_options(::OmegaLayered{O}) where {O} = O
# :se (SplitExplicitRK2), :rk4 (RungeKutta4) or :fb (ForwardBackward)
_layered_stepper(L::OmegaLayered) = get(layered_options(L), :stepper, :se)

# compile-time choices derived from the options (kept as Symbols/Bools in `O` so
# that it can be a type parameter)
_layered_vadv_fct(o) = o.trVAdvFCT
Base.show(io::IO, L::OmegaLayered{O}) where {O} = print(io, "OmegaLayered", O)

function Adapt.adapt_structure(to, L::OmegaLayered{O}) where {O}
    a = map(x -> Adapt.adapt(to, x), L.a)
    eos = L.eos isa OmegaEos.LinearEos ? OmegaEos.LinearEos(Adapt.adapt(to, L.eos.coeffs)) : L.eos
    OmegaLayered{O, typeof(a), typeof(eos)}(a, eos)
end

# ---------------------------------------------------------------------------
# Setup
# ---------------------------------------------------------------------------

"""
    omega_layered_config(Config, nVertLevels) -> Bool

Whether an Omega configuration runs the multilayer dynamics of
[`OmegaLayered`](@ref): an Omega yaml with the `SplitExplicitRK2` stepper (any
number of layers), or with more than one layer and another stepper that uses
vertical physics (below).

A single layer with `SplitExplicitRK2` (barotropic_gyre) also runs here, as Omega
does: the barotropic subcycle in pressure units (`BtrPressAnomaly`, `BtrFlux /
RhoGravity`, `DepthMeanSpecVol`), the full pressure gradient plus the barotropic
anomaly gradient in the baroclinic tendency, and `EdgeMask / MeanPseudoThickEdge`
surface stress. The shallow-water split-explicit stepper of Milestone 1
(`ocn_timestep(..., ::Type{SplitExplicitRK2})` without `layered`) evaluates the
same scheme in SSH units with those two pressure terms cancelled analytically,
which differs from Omega by round-off amplified by `SshCell = Σh - H` (8e-10 in
the velocity after one gyre step). It is kept for MPAS-style configs, the
programmatic API, and Omega yamls that set the Julia-only key
`TimeIntegration: ShallowWaterSplitExplicit: true` (one layer only; Omega ignores
the key), e.g. the shallow-water adjoint tests.
"""
function omega_layered_config(Config, nVertLevels::Integer)
    config_has(Config.namelist, "omega") || return false
    O = Config.namelist.dict["omega"]
    stepper = _layered_stepper_name(O)
    stepper == "splitexplicitrk2" &&
        return nVertLevels > 1 || (nVertLevels == 1 && !_sw_split_explicit(O))
    nVertLevels > 1 || return false
    # other steppers (Milestone 4: RungeKutta4, ForwardBackward; the rest raise
    # an error in ocn_physics_layered): multilayer runs that use any vertical
    # physics; the others (e.g. merry_go_round: tracer transport only) keep the
    # Milestone 2 path
    T = get(O, "Tendencies", Dict())
    return any(k -> Bool(get(T, k, true)),
               ("PressureGradTendencyEnable", "VelVertMixTendencyEnable",
                "TracerVertMixTendencyEnable", "ThicknessVertAdvTendencyEnable",
                "VelocityVertAdvTendencyEnable"))
end

# Julia-only opt-out: keep a single-layer SplitExplicitRK2 config on the
# shallow-water split-explicit stepper (see omega_layered_config)
_sw_split_explicit(O) =
    Bool(get(get(O, "TimeIntegration", Dict()), "ShallowWaterSplitExplicit", false))

# the time step [s] of an Omega configuration
function _layered_dt(Config)
    ts = get(get(Config.namelist.dict["omega"], "TimeIntegration", Dict()), "TimeStep",
             "0000_00:00:00")
    ts isa Dates.Period && return Dates.value(Dates.Millisecond(ts)) / 1000
    return omega_interval_seconds(ts)
end

_layered_stepper_name(O) =
    lowercase(replace(string(get(get(O, "TimeIntegration", Dict()), "TimeStepper", "")),
                      "-" => "", "_" => "", " " => ""))

_read_host(path, name, nd) = begin
    ds = MPASMesh.open_model_dataset(path)
    v = haskey(ds, name) ? Array{Float64}(MPASMesh.read_first_time(ds[name], nd)) : nothing
    close(ds)
    v
end

"""
    OmegaLayered(Config, Mesh, opts; nTracers, tracerIndex, restoreIdx) -> OmegaLayered

Allocate the multilayer state on the mesh backend and read the static inputs:
`BottomGeomDepth` and `VertCoordMovementWeights` from the vertical-coordinate
file, `SurfacePressure` and `TracersMonthlySurfClimoCell` from the initial state,
and the surface stress (projected on the edge normals, Omega
`SfcStressForcingVars`) from the forcing stream.
"""
function OmegaLayered(Config, Mesh, opts::NamedTuple; nTracers::Integer,
                      eosParams=(DRhoDT=-0.2, DRhoDS=0.8, RhoT0S0=1000.0),
                      vmixParams=OmegaVertMix.default_vmix_params(), dragCoeff=0.0,
                      piston=0.0, colParams=nothing, rayleighCoeff=0.0, meshScaling=false)
    HM = Mesh.HorzMesh; VM = Mesh.VertMesh
    backend = KA.get_backend(HM.Edges.dcEdge)
    N = VM.nVertLevels
    nC = HM.PrimaryCells.nCells; nE = HM.Edges.nEdges
    z(d...) = KA.zeros(backend, Float64, d...)
    dev(x) = Adapt.adapt(backend, x)

    vert_fp = config_get(config_get(Config.streams, "vert_coord"), "filename_template")
    init_fp = config_get(config_get(Config.streams, "input"), "filename_template")
    bot = _read_host(vert_fp, "BottomGeomDepth", 1)
    bot === nothing && (bot = _read_host(vert_fp, "bottomDepth", 1))
    bot === nothing && error("BottomGeomDepth not found in $vert_fp")
    w = _read_host(vert_fp, "VertCoordMovementWeights", 1)
    (w === nothing || length(w) != N || sum(w) < 0 || all(==(0), w)) && (w = ones(N))
    # (Omega reads InitialState only for StartType StartUp; a run continued
    # from a restart takes SurfacePressure from the restart file, see
    # `restart_read!`, and may have no initial-state file at all)
    startType = lowercase(string(get(get(Config.namelist.dict["omega"], "TimeIntegration", Dict()),
                                     "StartType", "StartUp")))
    sfcP = startType == "startup" || isfile(init_fp) ? _read_host(init_fp, "SurfacePressure", 1) :
           nothing
    sfcP === nothing && (sfcP = zeros(nC))
    # TracersMonthlySurfClimoCell (NCells, NTracers) in the file -> (nTracers, nCells)
    climo = zeros(max(nTracers, 1), nC)
    if opts.restore
        c = _read_host(init_fp, "TracersMonthlySurfClimoCell", 2)
        c === nothing && error("SurfaceTracerRestoringEnable needs TracersMonthlySurfClimoCell in $init_fp")
        climo[1:nTracers, :] .= permutedims(c[:, 1:nTracers])
    end
    # surface stress on edges (no density scaling: Omega NormalStressEdge)
    stress = zeros(nE)
    if opts.sfcStress
        fs = config_has(Config.streams, "forcing") ?
            config_get(config_get(Config.streams, "forcing"), "filename_template") :
            config_get(config_get(Config.streams, "mesh"), "filename_template")
        sfc = get(Config.namelist.dict["omega"], "SfcStress", Dict())
        interp = lowercase(string(get(sfc, "InterpType", "Isotropic"))) == "isotropic" ?
                 :isotropic : :anisotropic
        f = MPASMesh.build_forcing(Adapt.adapt(Array, HM), fs; rho=1.0, use_wind_stress=true,
                                   interp=interp)
        stress .= f.windStressEdge
    end
    minTop, minBot, maxTop, maxBot = OmegaVertCoord.edge_layer_ranges(
        HM.Edges.cellsOnEdge, VM.minLevelCell, VM.maxLevelCell, N)
    eoeT = permutedims(Array(HM.Edges.edgesOnEdge))
    woeT = permutedims(Array(HM.Edges.weightsOnEdge))
    eos = opts.eos === :linear ?
        OmegaEos.LinearEos(; DRhoDT=eosParams.DRhoDT, DRhoDS=eosParams.DRhoDS,
                           RhoT0S0=eosParams.RhoT0S0, backend=backend) :
        opts.eos === :teos10 ? OmegaEos.Teos10Eos() : OmegaEos.ConstantEos()
    nT = max(nTracers, 1)
    # Omega's constant EOS never computes N^2, which keeps the field's fill
    # value (FillValueReal): no convective mixing and Ri -> infinity (no shear
    # mixing)
    bvf = z(N + 1, nC)
    opts.eos === :constant && fill!(bvf, OL_FILL)
    a = (
        # vertical coordinate
        pInt=z(N + 1, nC), pMid=z(N, nC), sfcP=dev(sfcP),
        # GeomZ*: Omega's attach-time fill value outside the active layers (see
        # OmegaVertCoord.compute_geom_z!, which keeps it there)
        zInt=fill!(z(N + 1, nC), OL_FILL), zMid=fill!(z(N, nC), OL_FILL),
        sshCell=z(nC), botDepth=dev(bot), totH=z(nC), target=z(N, nC), wts=dev(w),
        minLC=dev(Int32.(Array(VM.minLevelCell))), maxLC=dev(Int32.(Array(VM.maxLevelCell))),
        minLET=dev(minTop), minLEB=dev(minBot), maxLET=dev(maxTop), maxLEB=dev(maxBot),
        # equation of state
        sv=z(N, nC), svDCt=z(N, nC), svDSa=z(N, nC), svDP=z(N, nC), bvf=bvf,
        dmsv=z(nC),
        # pressure gradient
        pgWork=OmegaPGrad.PGradFVWorkspace(backend, N, nC, nE), tidal=z(nC), sal=z(nC),
        # auxiliary state
        meanHEdge=z(N, nE), fluxHEdge=z(N, nE), keCell=z(N, nC), transVel=z(N, nE),
        transAdd=z(N, nE), wMom=z(N + 1, nC), wTr=z(N + 1, nC), provH=z(N, nC),
        # split explicit
        btrPACur=z(nC), btrPANext=z(nC), uBclCur=z(N, nE), uBclNext=z(N, nE),
        iterTend=z(N, nE), btrForcing=z(nE), btrFlux=z(nE), bclThickEdge=z(nE),
        uSubA=z(nE), uSubPre=z(nE), uSubB=z(nE), pSubA=z(nC), pSubPre=z(nC), pSubB=z(nC),
        # vertical mixing
        vertDiff=z(N + 1, nC), vertVisc=z(N + 1, nC), ri=z(N + 1, nC), riSm=z(N + 1, nC),
        vt=z(N, nE), vmWork=OmegaVertMix.VertMixWorkspace(backend, N, nC, nE; nTracers=nT),
        vmixParams=dev(Float64.(vmixParams)),
        dragParams=dev([Float64(dragCoeff), Float64(rayleighCoeff)]),   # [BottomDragCoeff, RayleighDampingCoeff]
        uTmp=z(N, nE), trTmp=z(nT, N, nC), eoeT=dev(eoeT), woeT=dev(woeT),
        # forcing
        normalStress=dev(stress), climo=dev(climo), piston=dev([Float64(piston)]),
        # horizontal momentum terms (omega_layered_horz.jl)
        horz=layered_horz_arrays(HM, N, Array(VM.minLevelCell), Array(VM.maxLevelCell), backend),
        # provisional state of the unsplit Runge-Kutta stepper (omega_layered_unsplit.jl)
        velTendOut=get(opts, :keepTend, false) ? z(N, nE) : nothing,
        provis=get(opts, :stepper, :se) === :rk4 ?
               (h=z(N, nC), u=z(N, nE), tr=z(nTracers, N, nC),
                coef=layered_rk4_coefs(_layered_dt(Config), backend)) : nothing,
        # HorzMesh MeshScalingDel2/Del4 (nothing: MeshScalingEnable false)
        meshScaling=meshScaling ? map(dev, omega_mesh_scaling(Adapt.adapt(Array, HM))) : nothing,
    )
    # Milestone 4 column physics (forward/omega_layered_column.jl)
    a = merge(a, layered_column_arrays(Config, Mesh, opts, colParams, nTracers, backend))
    return OmegaLayered(opts, a, eos)
end

"""
    omega_mesh_scaling(HorzMesh) -> (del2, del4)

Omega `HorzMesh::computeMeshScaling` with `MeshScalingEnable`: per edge,
`CellWidth = 2 sqrt((AreaCell0 + AreaCell1) / 2π)`, `MeshScalingDel2 =
CellWidth / MedianCellWidth` and `MeshScalingDel4 = MeshScalingDel2^3`, where
`MedianCellWidth` is the median over cells of `2 sqrt(AreaCell / π)` (the mean
of the two middle values for an even count, as `computeMedianCellWidth`).
Boundary edges, which the mixing terms skip, get 1. Host arrays.
"""
function omega_mesh_scaling(HM)
    area = Array(HM.PrimaryCells.areaCell)
    coe = Array(HM.Edges.cellsOnEdge)
    nE = size(coe, 2)
    widths = [2.0 * sqrt(a / pi) for a in area]
    n = length(widths)
    sorted = sort(widths)
    mid = n ÷ 2                               # 0-based index of std::nth_element's Mid
    median = sorted[mid + 1]
    iseven(n) && (median = 0.5 * (median + sorted[mid]))
    median > 0 || error("median cell width must be positive, got $median")
    s2 = ones(nE); s4 = ones(nE)
    for e in 1:nE
        c0 = coe[1, e]; c1 = coe[2, e]
        (1 <= c0 <= length(area) && 1 <= c1 <= length(area)) || continue
        w = 2.0 * sqrt((area[c0] + area[c1]) / (2.0 * pi))
        d2 = w / median
        s2[e] = d2
        s4[e] = d2 * d2 * d2
    end
    return (del2=s2, del4=s4)
end

# ---------------------------------------------------------------------------
# Small kernels (Omega-exact arithmetic)
# ---------------------------------------------------------------------------

@kernel function ol_copy!(dst, src)
    i = @index(Global, Linear)
    @inbounds dst[i] = src[i]
end

@kernel function ol_zero!(dst)
    i = @index(Global, Linear)
    @inbounds dst[i] = 0.0
end

_copy!(dst, src, nthreads) = (ol_copy!(KA.get_backend(dst), nthreads)(dst, src, ndrange=length(dst)); dst)
_zero!(dst, nthreads) = (ol_zero!(KA.get_backend(dst), nthreads)(dst, ndrange=length(dst)); dst)

# Kernel layout (GPU performance, forward and Enzyme reverse mode): kernels whose
# levels are independent run one thread per (level, column) (`ndrange = (N,
# nColumns)`, workgroups `column_wg(N)`); kernels with a column recurrence or a
# column sum keep one thread per column. No loop is left in a kernel: neighbour
# loops and the level loops of the per-column kernels are unrolled at compile
# time (static_reduce / static_foreach), because a loop that survives into Enzyme
# gets a device-malloc'd cache in every thread of the reverse kernels. Every
# output gets the same operations in the same order as in the former per-column
# loops (forward results bitwise unchanged).

# PseudoThicknessAuxVars::computeVarsOnEdge (FluxThickEdgeOption::Center)
@kernel function ol_edge_thickness!(meanH, fluxH, h, cellsOnEdge,
                                    minLEB, maxLET, ::Val{N}) where {N}
    k, e = @index(Global, NTuple)
    @inbounds if k >= minLEB[e] && k <= maxLET[e]
        c0 = cellsOnEdge[1, e]; c1 = cellsOnEdge[2, e]
        meanH[k, e] = 0.5 * (h[k, c0] + h[k, c1])
        fluxH[k, e] = 0.5 * (h[k, c0] + h[k, c1])
    end
end

# KineticAuxVars::computeVarsOnCell (kinetic energy part)
@kernel function ol_ke_cell!(ke, u, nEdgesOnCell, edgesOnCell,
                             dvEdge, dcEdge, areaCell,
                             minLC, maxLC, minLEB, maxLET,
                             ::Val{N}, ::Val{ME}) where {N, ME}
    k, c = @index(Global, NTuple)
    @inbounds if k >= minLC[c] && k <= maxLC[c]
        invA = 1.0 / areaCell[c]
        ke[k, c] = static_reduce(ol_ke_term, 0.0, Val(ME), c, k, nEdgesOnCell[c], edgesOnCell,
                                 dvEdge, dcEdge, invA, u)
    end
end

@inline function ol_ke_term(j, acc, c, k, nE, edgesOnCell, dvEdge, dcEdge, invA, u)
    @inbounds if j <= nE
        e = edgesOnCell[j, c]
        areaEdge = 0.5 * dvEdge[e] * dcEdge[e]
        acc += areaEdge * 0.5 * invA * u[k, e] * u[k, e]
    end
    return acc
end

# CoriolisAccelerationOnEdge (2-D form): Tend = Base + sum_j W f u
@kernel function ol_coriolis!(tend, base, u, fEdge,
                              nEdgesOnEdge, edgesOnEdge, weightsOnEdge,
                              minLEB, maxLET, ::Val{N}, ::Val{ME}) where {N, ME}
    k, e = @index(Global, NTuple)
    @inbounds if k >= minLEB[e] && k <= maxLET[e]
        acc = static_reduce(ol_cor_term, 0.0, Val(ME), e, k, nEdgesOnEdge[e], edgesOnEdge,
                            weightsOnEdge, u, fEdge)
        tend[k, e] = base[k, e] + acc
    end
end

@inline function ol_cor_term(j, acc, e, k, n, edgesOnEdge, weightsOnEdge, u, fEdge)
    @inbounds if j <= n
        je = edgesOnEdge[e, j]
        acc += weightsOnEdge[e, j] * u[k, je] * fEdge[je]
    end
    return acc
end

# SplitExplicitRK2Stepper::updateBaroclinicVelocityWithBarotropicForcing
# (one thread per edge: the column sums, then the update)
@kernel function ol_bcl_update!(uBclNext, btrForcing, uBclCur, iterTend,
                                meanH, minLEB, maxLET, dt,
                                ::Val{N}) where {N}
    e = @index(Global, Linear)
    @inbounds begin
        kmin = minLEB[e]; kmax = maxLET[e]
        dts = dt[1]
        invDt = 1.0 / dts
        halfDt = 0.5 * dts
        forcing = 0.0
        if kmax >= kmin
            thick, flux = maybe_static_reduce(ol_bcl_flux_term, (0.0, 0.0), Val(N),
                                              unroll_on(meanH), e, kmin, kmax,
                                              dts, meanH, uBclCur, iterTend)
            forcing = 1.0 * (flux / thick) * invDt
        end
        btrForcing[e] = forcing
        maybe_static_foreach(ol_bcl_apply!, Val(N), unroll_on(uBclNext), e, kmin, kmax, halfDt,
                             forcing, uBclNext,
                             uBclCur, iterTend)
    end
end

@inline function ol_bcl_flux_term(k, acc, e, kmin, kmax, dts, meanH, uBclCur, iterTend)
    thick, flux = acc
    # branch-free (select) form: same sums, but no chain of branch-merged
    # values for Enzyme to recompute in the reverse pass (an `if` chain made the
    # adjoint's compile time grow about 2x per level)
    @inbounds begin
        on = k >= kmin && k <= kmax
        te = meanH[k, e]
        prov = uBclCur[k, e] + dts * iterTend[k, e]
        thick1 = thick + te
        flux1 = flux + te * prov
    end
    return (ifelse(on, thick1, thick), ifelse(on, flux1, flux))
end

@inline function ol_bcl_apply!(k, e, kmin, kmax, halfDt, forcing, uBclNext, uBclCur, iterTend)
    @inbounds if k >= kmin && k <= kmax
        uBclNext[k, e] = uBclCur[k, e] + halfDt * (iterTend[k, e] - forcing)
    end
    return nothing
end

# column sum of the flux thickness (computeBtrBaroclinicPseudoThicknessEdge)
@kernel function ol_column_sum_edge!(out, fluxH, minLEB, maxLET,
                                     ::Val{N}) where {N}
    e = @index(Global, Linear)
    @inbounds out[e] = maybe_static_reduce(ol_sum_term, 0.0, Val(N), unroll_on(fluxH), e,
                                           minLEB[e], maxLET[e], fluxH)
end

@inline function ol_sum_term(k, s, i, kmin, kmax, x)
    @inbounds if k >= kmin && k <= kmax
        s += x[k, i]
    end
    return s
end

@inline ol_blend(G, old, new) = (1.0 - G) * old + G * new

# btrVelocityPredictor (G = 0, pB unused) / btrVelocityCorrector (pressure blend G)
@kernel function ol_btr_velocity!(uOut, uBase, uCor, pA, pB,
                                  btrForcing, fEdge, nEdgesOnEdge,
                                  edgesOnEdge, weightsOnEdge, cellsOnEdge,
                                  dcEdge, dmsv, minLEB, maxLET,
                                  dt, ::Val{G}, ::Val{NSub}, ::Val{ME}) where {G, NSub, ME}
    e = @index(Global, Linear)
    @inbounds begin
        if maxLET[e] < minLEB[e]
            uOut[e] = 0.0
        else
            btrDt = dt[1] / NSub
            c0 = cellsOnEdge[1, e]; c1 = cellsOnEdge[2, e]
            cor = static_reduce(ol_btr_cor_term, 0.0, Val(ME), e, nEdgesOnEdge[e], edgesOnEdge,
                                weightsOnEdge, uCor, fEdge)
            msv = 0.5 * (dmsv[c0] + dmsv[c1])
            if G == 0
                grad = (pA[c1] - pA[c0]) / dcEdge[e]
            else
                p0 = ol_blend(G, pA[c0], pB[c0])
                p1 = ol_blend(G, pA[c1], pB[c1])
                grad = (p1 - p0) / dcEdge[e]
            end
            uOut[e] = 1.0 * (uBase[e] + btrDt * (cor - msv * grad + btrForcing[e]))
        end
    end
end

@inline function ol_btr_cor_term(j, cor, e, n, edgesOnEdge, weightsOnEdge, uCor, fEdge)
    @inbounds if j <= n
        je = edgesOnEdge[e, j]
        cor += weightsOnEdge[e, j] * uCor[je] * fEdge[je]
    end
    return cor
end

# btrPressurePredictor (Pred = true) / btrPressureCorrector (Pred = false)
@kernel function ol_btr_pressure!(pOut, pCur, pPre, pRef, uCur,
                                  uNew, bclThick, nEdgesOnCell,
                                  edgesOnCell, edgeSignOnCell, dvEdge,
                                  areaCell, cellsOnEdge, minLEB,
                                  maxLET, dt, ::Val{GU}, ::Val{GP},
                                  ::Val{NSub}, ::Val{ME}, ::Val{Pred}) where {GU, GP, NSub, ME, Pred}
    c = @index(Global, Linear)
    @inbounds begin
        btrDt = dt[1] / NSub
        div = static_reduce(ol_btr_div_term, 0.0, Val(ME), c, nEdgesOnCell[c], edgesOnCell,
                            edgeSignOnCell, dvEdge, cellsOnEdge, minLEB, maxLET, pCur, pPre,
                            pRef, uCur, uNew, bclThick, Val(GU), Val(GP), Val(Pred))
        if Pred
            pOut[c] = pCur[c] + btrDt * (div / areaCell[c] + OL_RHOG * 0.0)
        else
            pOut[c] = pCur[c] + btrDt * div / areaCell[c]
        end
    end
end

@inline function ol_btr_div_term(j, div, c, n, edgesOnCell, edgeSignOnCell, dvEdge,
                                 cellsOnEdge, minLEB, maxLET, pCur, pPre, pRef, uCur, uNew,
                                 bclThick, ::Val{GU}, ::Val{GP}, ::Val{Pred}) where {GU, GP, Pred}
    @inbounds if j <= n
        e = edgesOnCell[j, c]
        if maxLET[e] >= minLEB[e]
            c0 = cellsOnEdge[1, e]; c1 = cellsOnEdge[2, e]
            u = ol_blend(GU, uCur[e], uNew[e])
            if Pred
                d0 = pCur[c0] - pRef[c0]
                d1 = pCur[c1] - pRef[c1]
            else
                d0 = ol_blend(GP, pCur[c0], pPre[c0]) - pRef[c0]
                d1 = ol_blend(GP, pCur[c1], pPre[c1]) - pRef[c1]
            end
            pe = OL_RHOG * bclThick[e] + 0.5 * (d0 + d1)
            div += edgeSignOnCell[j, c] * dvEdge[e] * (pe * u)
        end
    end
    return div
end

# btrCorrectorAccumulate
@kernel function ol_btr_accumulate!(uBtrNext, btrFlux, uCur, uCorr, pCur,
                                    pCorr, pRef, bclThick,
                                    cellsOnEdge, minLEB, maxLET)
    e = @index(Global, Linear)
    @inbounds begin
        uBtrNext[e] += uCorr[e]
        if maxLET[e] >= minLEB[e]
            c0 = cellsOnEdge[1, e]; c1 = cellsOnEdge[2, e]
            p0 = ol_blend(SE_GAMMA2, pCur[c0], pCorr[c0])
            p1 = ol_blend(SE_GAMMA2, pCur[c1], pCorr[c1])
            u = ol_blend(SE_GAMMA3, uCur[e], uCorr[e])
            d0 = p0 - pRef[c0]
            d1 = p1 - pRef[c1]
            pe = OL_RHOG * bclThick[e] + 0.5 * (d0 + d1)
            btrFlux[e] += pe * u
        end
    end
end

# btrSubcycleAverage
@kernel function ol_btr_average!(uBtrNext, btrFlux, ::Val{NSub}) where {NSub}
    e = @index(Global, Linear)
    @inbounds begin
        uBtrNext[e] *= 1.0 / (2 * NSub + 1)
        btrFlux[e] *= 1.0 / (2 * NSub)
    end
end

# SplitExplicitRK2Stepper::computeTransportVelocity (one thread per edge: the
# column sums, then the update)
@kernel function ol_transport_velocity!(u, transAdd, uBtr, uBcl, btrFlux,
                                        h, cellsOnEdge, minLEB,
                                        maxLET, ::Val{N}) where {N}
    e = @index(Global, Linear)
    @inbounds begin
        kmin = minLEB[e]; kmax = maxLET[e]
        corr = 0.0
        if kmax >= kmin
            c0 = cellsOnEdge[1, e]; c1 = cellsOnEdge[2, e]
            thick, trans = maybe_static_reduce(ol_trans_term, (0.0, 0.0), Val(N), unroll_on(uBcl),
                                               e, kmin, kmax, c0,
                                               c1, uBtr, uBcl, h)
            corr = (btrFlux[e] / OL_RHOG - trans) / thick
        end
        maybe_static_foreach(ol_trans_apply!, Val(N), unroll_on(u), e, kmin, kmax, corr, u,
                             transAdd, uBtr, uBcl)
    end
end

@inline function ol_trans_term(k, acc, e, kmin, kmax, c0, c1, uBtr, uBcl, h)
    thick, trans = acc
    @inbounds begin                       # select form (see ol_bcl_flux_term)
        on = k >= kmin && k <= kmax
        tv = uBtr[e] + uBcl[k, e]
        te = 0.5 * (h[k, c0] + h[k, c1])
        thick1 = thick + te
        trans1 = trans + te * tv
    end
    return (ifelse(on, thick1, thick), ifelse(on, trans1, trans))
end

@inline function ol_trans_apply!(k, e, kmin, kmax, corr, u, transAdd, uBtr, uBcl)
    @inbounds if k >= kmin && k <= kmax
        u[k, e] = uBtr[e] + uBcl[k, e]
        transAdd[k, e] = corr
    end
    return nothing
end

# SplitExplicitRK2Stepper::reconstructNormalVelocity
@kernel function ol_reconstruct!(u, uBclNext, uBclCur, uBtr,
                                 minLEB, maxLET, ::Val{N}) where {N}
    k, e = @index(Global, NTuple)
    @inbounds if k >= minLEB[e] && k <= maxLET[e]
        u[k, e] = 2.0 * uBclNext[k, e] - uBclCur[k, e] + uBtr[e]
    end
end

# initializeNextState: NormalBclVelCur = NormalVelCur - NormalBtrVelCur on
# [MinLayerEdgeTop, MaxLayerEdgeBot]; NormalBclVelNext = NormalBclVelCur
@kernel function ol_bcl_init!(uBclCur, uBclNext, u, uBtr, minLET,
                              maxLEB, ::Val{N}) where {N}
    k, e = @index(Global, NTuple)
    @inbounds begin
        if k >= minLET[e] && k <= maxLEB[e]
            uBclCur[k, e] = u[k, e] - uBtr[e]
        end
        uBclNext[k, e] = uBclCur[k, e]
    end
end

# SplitExplicitInit::computeVelocitySplit (barotropic part)
@kernel function ol_velocity_split!(uBtr, u, h, cellsOnEdge,
                                    minLEB, maxLET, ::Val{N}) where {N}
    e = @index(Global, Linear)
    @inbounds begin
        kmin = minLEB[e]; kmax = maxLET[e]
        v = 0.0
        if kmax >= kmin
            c0 = cellsOnEdge[1, e]; c1 = cellsOnEdge[2, e]
            thick, flux = maybe_static_reduce(ol_split_term, (0.0, 0.0), Val(N), unroll_on(u), e,
                                              kmin, kmax, c0,
                                              c1, u, h)
            v = (flux / thick) * 1.0
        end
        uBtr[e] = v
    end
end

@inline function ol_split_term(k, acc, e, kmin, kmax, c0, c1, u, h)
    thick, flux = acc
    @inbounds begin                       # select form (see ol_bcl_flux_term)
        on = k >= kmin && k <= kmax
        te = 0.5 * (h[k, c0] + h[k, c1])
        thick1 = thick + te
        flux1 = flux + te * u[k, e]
    end
    return (ifelse(on, thick1, thick), ifelse(on, flux1, flux))
end

# SplitExplicitInit::initializeBarotropicPressure
@kernel function ol_btr_pressure_init!(btrPA, pInt, sfcP, botDepth,
                                       maxLC)
    c = @index(Global, Linear)
    @inbounds begin
        kmax = maxLC[c]
        pressure = pInt[kmax + 1, c] - sfcP[c]
        btrPA[c] = pressure - RhoSw * Gravity * botDepth[c]
    end
end

# finalizeTimeStepIterationState: reset the barotropic pressure anomaly
@kernel function ol_btr_pressure_reset!(btrPA, totH, botDepth)
    c = @index(Global, Linear)
    @inbounds btrPA[c] = OL_RHOG * (totH[c] - botDepth[c])
end

# AuxiliaryState::computeTransportVelocity: full-column copy, then + add on the
# active layers
@kernel function ol_transport_aux!(transVel, u, add, minLEB,
                                   maxLET, ::Val{N}, ::Val{Add}) where {N, Add}
    k, e = @index(Global, NTuple)
    @inbounds begin
        transVel[k, e] = u[k, e]
        if Add && k >= minLEB[e] && k <= maxLET[e]
            transVel[k, e] += add[k, e]
        end
    end
end

# VertAdv::computeVerticalPseudoVelocityImpl (the Total... velocity, which is
# the one every Omega tendency uses): divergence of the layer flux, then the
# bottom-up prefix sum of div + ALE term (target - h)/Dt. Two kernels: the
# per-(interface, cell) term divHU + ale (stored in wTot), then the per-cell sum
# (acc -= term, bottom-up, as before).
@kernel function ol_vert_pseudo_velocity_term!(wTot, vel, fluxH, h,
                                               target, nEdgesOnCell,
                                               edgesOnCell, edgeSignOnCell,
                                               dvEdge, areaCell, maxLET,
                                               minLC, maxLC, dt,
                                               ::Val{P}, ::Val{N}, ::Val{ME}) where {P, N, ME}
    k, c = @index(Global, NTuple)
    @inbounds if k >= minLC[c] + 1 && k <= maxLC[c]
        invA = 1.0 / areaCell[c]
        projDt = P * dt[1]
        divHU = static_reduce(ol_vdiv_term, 0.0, Val(ME), c, k, nEdgesOnCell[c], edgesOnCell,
                              edgeSignOnCell, dvEdge, maxLET, fluxH, vel, invA)
        ale = (target[k, c] - h[k, c]) / projDt
        wTot[k, c] = divHU + ale
    end
end

@inline function ol_vdiv_term(j, divHU, c, k, nE, edgesOnCell, edgeSignOnCell, dvEdge, maxLET,
                              fluxH, vel, invA)
    @inbounds if j <= nE
        e = edgesOnCell[j, c]
        if k <= maxLET[e]
            divHU -= dvEdge[e] * edgeSignOnCell[j, c] * fluxH[k, e] * vel[k, e] * invA
        end
    end
    return divHU
end

@kernel function ol_vert_pseudo_velocity_scan!(wTot, minLC, maxLC, ::Val{N}) where {N}
    c = @index(Global, Linear)
    @inbounds begin
        kmin = minLC[c]; kmax = maxLC[c]
        maybe_static_reduce(ol_vscan_step, 0.0, Val(N), unroll_on(wTot), c, kmin, kmax, wTot,
                            Val(N))
        wTot[kmin, c] = 0.0
        wTot[kmax + 1, c] = 0.0
    end
end

@inline function ol_vscan_step(kk, acc, c, kmin, kmax, wTot, ::Val{N}) where {N}
    k = N + 1 - kk                       # KMax, ..., KMin+1
    @inbounds if k >= kmin + 1 && k <= kmax
        acc -= wTot[k, c]
        wTot[k, c] = acc
    end
    return acc
end

"""
    ol_vert_pseudo_velocity!(backend, wTot, vel, fluxH, h, target, nEdgesOnCell,
                             edgesOnCell, edgeSignOnCell, dvEdge, areaCell, maxLET,
                             minLC, maxLC, dt, Val(P), Val(N), Val(ME))

VertAdv::computeVerticalPseudoVelocityImpl: both kernels of the vertical
pseudo-velocity (`P` the projection factor of the ALE term).
"""
function ol_vert_pseudo_velocity!(backend, wTot, vel, fluxH, h, target, nEdgesOnCell,
                                  edgesOnCell, edgeSignOnCell, dvEdge, areaCell, maxLET, minLC,
                                  maxLC, dt, proj::Val, ::Val{N}, vme::Val) where {N}
    nC = length(areaCell)
    ol_vert_pseudo_velocity_term!(backend, column_wg(N))(
        wTot, vel, fluxH, h, target, nEdgesOnCell, edgesOnCell, edgeSignOnCell, dvEdge,
        areaCell, maxLET, minLC, maxLC, dt, proj, Val(N), vme, ndrange=(N, nC))
    ol_vert_pseudo_velocity_scan!(backend, DEFAULT_NTHREADS)(wTot, minLC, maxLC, Val(N),
                                                             ndrange=nC)
    return wTot
end

# Tendencies::computePseudoThicknessTendenciesOnly: zero, flux divergence,
# vertical advection
@kernel function ol_thickness_tendency!(tend, fluxH, vel, wTr,
                                        nEdgesOnCell, edgesOnCell,
                                        edgeSignOnCell, dvEdge,
                                        areaCell, minLEB, maxLET,
                                        minLC, maxLC, ::Val{N}, ::Val{ME},
                                        ::Val{FluxDiv}, ::Val{VAdv}) where {N, ME, FluxDiv, VAdv}
    k, c = @index(Global, NTuple)
    @inbounds if k >= minLC[c] && k <= maxLC[c]
        invA = 1.0 / areaCell[c]
        t = 0.0
        if FluxDiv
            divTmp = static_reduce(ol_hdiv_term, 0.0, Val(ME), c, k, nEdgesOnCell[c],
                                   edgesOnCell, edgeSignOnCell, dvEdge, minLEB, maxLET, fluxH,
                                   vel, invA)
            t -= divTmp
        end
        if VAdv
            t += wTr[k + 1, c] - wTr[k, c]
        end
        tend[k, c] = t
    end
end

@inline function ol_hdiv_term(j, divTmp, c, k, nE, edgesOnCell, edgeSignOnCell, dvEdge, minLEB,
                              maxLET, fluxH, vel, invA)
    @inbounds if j <= nE
        e = edgesOnCell[j, c]
        if k >= minLEB[e] && k <= maxLET[e]
            divTmp -= dvEdge[e] * edgeSignOnCell[j, c] * fluxH[k, e] * vel[k, e] * invA
        end
    end
    return divTmp
end

# VertAdv::computeVelocityVAdvTend: WDuDzEdge at the top (`top`) and bottom
# (`bot`) interface of layer k, each computed by the formula of the former
# sweep (top = 0 at KMin, bot = 0 at KMax)
@kernel function ol_velocity_vadv!(tend, u, fluxH, wMom,
                                   cellsOnEdge, minLEB, maxLET,
                                   ::Val{N}) where {N}
    k, e = @index(Global, NTuple)
    @inbounds begin
        kmin = minLEB[e]; kmax = maxLET[e]
        if k >= kmin && k <= kmax
            c1 = cellsOnEdge[1, e]; c2 = cellsOnEdge[2, e]
            top = k > kmin ? ol_wdudz(k - 1, e, c1, c2, u, fluxH, wMom) : 0.0
            bot = k + 1 <= kmax ? ol_wdudz(k, e, c1, c2, u, fluxH, wMom) : 0.0
            tend[k, e] -= 1.0 * 0.5 * (top + bot)
        end
    end
end

@inline function ol_wdudz(k, e, c1, c2, u, fluxH, wMom)
    @inbounds wavg = 0.5 * (wMom[k + 1, c1] + wMom[k + 1, c2])
    @inbounds return wavg * (u[k, e] - u[k + 1, e]) / (0.5 * (fluxH[k, e] + fluxH[k + 1, e]))
end

# SfcStressForcingOnEdge
@kernel function ol_sfc_stress!(tend, stress, meanH, minLEB,
                                maxLET)
    e = @index(Global, Linear)
    @inbounds begin
        kmin = minLEB[e]
        if kmin <= maxLET[e]
            invH = 1.0 / meanH[kmin, e]
            tend[kmin, e] += 1.0 * invH * stress[e] / RhoSw
        end
    end
end

# PseudoThicknessAuxVars::computeVarsOnCells: ProvPseudoThickness
@kernel function ol_prov_thickness!(provH, h, fluxH, vel,
                                    nEdgesOnCell, edgesOnCell,
                                    edgeSignOnCell, dvEdge, areaCell,
                                    minLEB, maxLET, minLC,
                                    maxLC, dt, ::Val{N}, ::Val{ME}) where {N, ME}
    k, c = @index(Global, NTuple)
    @inbounds if k >= minLC[c] && k <= maxLC[c]
        dtInvA = dt[1] / areaCell[c]
        tmp = static_reduce(ol_provh_term, 0.0, Val(ME), c, k, nEdgesOnCell[c], edgesOnCell,
                            edgeSignOnCell, dvEdge, minLEB, maxLET, fluxH, vel, dtInvA)
        provH[k, c] = h[k, c] + tmp
    end
end

@inline function ol_provh_term(j, tmp, c, k, nE, edgesOnCell, edgeSignOnCell, dvEdge, minLEB,
                               maxLET, fluxH, vel, dtInvA)
    @inbounds if j <= nE
        e = edgesOnCell[j, c]
        if k >= minLEB[e] && k <= maxLET[e]
            factor = dtInvA * dvEdge[e] * edgeSignOnCell[j, c]
            tmp += factor * fluxH[k, e] * vel[k, e]
        end
    end
    return tmp
end

# thickness flux on edges for the (Milestone 2) horizontal tracer advection:
# FluxPseudoThickEdge * NormalTransportVelocity
@kernel function ol_edge_flux!(F, fluxH, vel)
    i = @index(Global, Linear)
    @inbounds F[i] = fluxH[i] * vel[i]
end

# Tend:ProvTracers (tracers after horizontal advection alone)
@kernel function ol_prov_tracers!(prov, tr, h, tend, provH,
                                  dt, minLC, maxLC,
                                  ::Val{NT}, ::Val{N}) where {NT, N}
    k, c = @index(Global, NTuple)
    @inbounds if k >= minLC[c] && k <= maxLC[c]
        static_foreach(ol_prov_tracer!, Val(NT), k, c, prov, tr, h, tend, provH, dt)
    end
end

@inline function ol_prov_tracer!(l, k, c, prov, tr, h, tend, provH, dt)
    @inbounds prov[l, k, c] = (tr[l, k, c] * h[k, c] + dt[1] * tend[l, k, c]) / provH[k, c]
    return nothing
end

# SurfaceTracerRestoringOnCell
@kernel function ol_restoring!(tend, tr, climo, piston, minLC,
                               ::Val{IDX}) where {IDX}
    c = @index(Global, Linear)
    @inbounds begin
        kmin = minLC[c]
        for l in IDX
            tend[l, kmin, c] += piston[1] * (climo[l, c] - tr[l, kmin, c])
        end
    end
end

# TimeStepper::updateThicknessByTend
@kernel function ol_update_thickness!(hOut, hIn, tend, dt,
                                      minLC, maxLC, ::Val{F}, ::Val{N}) where {F, N}
    k, c = @index(Global, NTuple)
    @inbounds if k >= minLC[c] && k <= maxLC[c]
        coeff = F * dt[1]
        hOut[k, c] = hIn[k, c] + coeff * tend[k, c]
    end
end

# TimeStepper::updateTracersByTend (Final = true) and
# SplitExplicitRK2Stepper::updateTracersToMidpoint (Final = false)
@kernel function ol_update_tracers!(trOut, trIn, hCur, hNew, tend,
                                    hTend, dt, minLC, maxLC,
                                    ::Val{Final}, ::Val{NT}, ::Val{N}) where {Final, NT, N}
    k, c = @index(Global, NTuple)
    @inbounds if k >= minLC[c] && k <= maxLC[c]
        static_foreach(ol_update_tracer!, Val(NT), k, c, trOut, trIn, hCur, hNew, tend, hTend,
                       dt, Val(Final))
    end
end

@inline function ol_update_tracer!(l, k, c, trOut, trIn, hCur, hNew, tend, hTend, dt,
                                   ::Val{Final}) where {Final}
    @inbounds begin
        dts = dt[1]
        if Final
            trOut[l, k, c] = (trIn[l, k, c] * hCur[k, c] + dts * tend[l, k, c]) / hNew[k, c]
        else
            curH = hCur[k, c]
            endH = curH + dts * hTend[k, c]
            endTr = (trIn[l, k, c] * curH + dts * tend[l, k, c]) / endH
            trOut[l, k, c] = 0.5 * (trIn[l, k, c] + endTr)
        end
    end
    return nothing
end

@kernel function ol_zero_tracer_tend!(tend, minLC, maxLC, ::Val{NT}, ::Val{N}) where {NT, N}
    k, c = @index(Global, NTuple)
    @inbounds if k >= minLC[c] && k <= maxLC[c]
        static_foreach(ol_zero_tracer!, Val(NT), k, c, tend)
    end
end

@inline function ol_zero_tracer!(l, k, c, tend)
    @inbounds tend[l, k, c] = 0.0
    return nothing
end

# ---------------------------------------------------------------------------
# Host drivers of the Omega routines
# ---------------------------------------------------------------------------

_val_sizes(Mesh) = (Val(Mesh.VertMesh.nVertLevels),
                    Val(size(Mesh.HorzMesh.PrimaryCells.edgesOnCell, 1)),
                    Val(size(Mesh.HorzMesh.Edges.edgesOnEdge, 2)))

_tracer_view(tr, l) = view(tr, l, :, :)

"""
    layered_mom_vert_aux!(L, h, tracers, Mesh)

AuxiliaryState::computeMomVertAux: pressure, specific volume (with its
derivatives for the FiniteVolume pressure gradient), geometric height and
`SshCell`, depth-mean specific volume, N² and the ALE target thickness.
"""
function layered_mom_vert_aux!(L::OmegaLayered, h, tracers, Mesh; nthreads=DEFAULT_NTHREADS)
    o = layered_options(L); a = L.a
    OmegaVertCoord.compute_pressure!(a.pInt, a.pMid, h, a.sfcP, a.minLC, a.maxLC; nthreads)
    Ct = _tracer_view(tracers, o.iTemp); Sa = _tracer_view(tracers, o.iSalt)
    # Omega computes the derivatives whenever PressureGradType is FiniteVolume,
    # also with PressureGradTendencyEnable = false (History SpecVolDCt/DSa/DP)
    if o.pgrad === :fv || get(o, :svDerivs, false)
        OmegaEos.compute_specvol_and_derivs!(a.sv, a.svDCt, a.svDSa, a.svDP, L.eos, Ct, Sa,
                                             a.pMid, a.minLC, a.maxLC; nthreads)
    else
        OmegaEos.compute_specvol!(a.sv, L.eos, Ct, Sa, a.pMid, a.minLC, a.maxLC; nthreads)
    end
    OmegaVertCoord.compute_geom_z!(a.zInt, a.zMid, a.sshCell, h, a.sv, a.botDepth, a.minLC,
                                   a.maxLC; nthreads)
    OmegaEos.compute_depth_mean_specvol!(a.dmsv, a.zInt, a.pInt, a.minLC, a.maxLC; nthreads)
    OmegaEos.compute_bvf_sq!(a.bvf, L.eos, Ct, Sa, a.pMid, a.sv, a.zMid, a.minLC, a.maxLC;
                             nthreads)
    OmegaVertCoord.compute_target_thickness!(a.target, a.pInt, Mesh.VertMesh.restingThickness,
                                             a.wts, a.minLC, a.maxLC; nthreads)
    layered_mixed_layer!(L, Ct, Sa; nthreads)          # MixedLayerAuxVars (Milestone 4)
    return nothing
end

function layered_edge_thickness!(L::OmegaLayered, h, Mesh; nthreads=DEFAULT_NTHREADS)
    a = L.a; VN, _, _ = _val_sizes(Mesh)
    E = Mesh.HorzMesh.Edges
    N = Mesh.VertMesh.nVertLevels
    ol_edge_thickness!(KA.get_backend(h), column_wg(N))(a.meanHEdge, a.fluxHEdge, h,
                                                        E.cellsOnEdge, a.minLEB, a.maxLET, VN,
                                                        ndrange=(N, E.nEdges))
end

function layered_ke!(L::OmegaLayered, u, Mesh; nthreads=DEFAULT_NTHREADS)
    a = L.a; VN, VME, _ = _val_sizes(Mesh)
    C = Mesh.HorzMesh.PrimaryCells; E = Mesh.HorzMesh.Edges
    N = Mesh.VertMesh.nVertLevels
    ol_ke_cell!(KA.get_backend(u), column_wg(N))(a.keCell, u, C.nEdgesOnCell, C.edgesOnCell,
                                                 E.dvEdge, E.dcEdge, C.areaCell, a.minLC,
                                                 a.maxLC, a.minLEB, a.maxLET, VN, VME,
                                                 ndrange=(N, C.nCells))
end

"""
    layered_vert_velocity!(w, L, vel, h, dt, Mesh; proj=Val(1.0))

VertAdv::computeVerticalPseudoVelocity (momentum, `vel` = NormalVelocity) /
computeVerticalTransportPseudoVelocity (`vel` = NormalTransportVelocity), with
the projection interval `ProjDt = proj * dt` of the ALE term.
"""
function layered_vert_velocity!(w, L::OmegaLayered, vel, h, dt, Mesh; proj::Val=Val(1.0),
                                nthreads=DEFAULT_NTHREADS)
    a = L.a; VN, VME, _ = _val_sizes(Mesh)
    C = Mesh.HorzMesh.PrimaryCells; E = Mesh.HorzMesh.Edges
    ol_vert_pseudo_velocity!(KA.get_backend(w), w, vel, a.fluxHEdge, h, a.target,
                             C.nEdgesOnCell, C.edgesOnCell, C.edgeSignOnCell, E.dvEdge,
                             C.areaCell, a.maxLET, a.minLC, a.maxLC, dt, proj, VN, VME)
end

"""
    layered_mom_aux!(L, Prog, Mesh, dt; proj=Val(1.0))

AuxiliaryState::computeMomAux at the `[end]` time level (the parts the
tendencies use): vertical auxiliary variables, cell kinetic energy, edge
thicknesses, vorticity, velocity divergence and Laplacian (omega_layered_horz.jl)
and the momentum vertical pseudo-velocity (projection interval `proj * dt`).
`Prog` is a `PrognosticVars` or any object whose `layerThickness`,
`normalVelocity` and `tracers` have the state at `[end]`.
"""
function layered_mom_aux!(L::OmegaLayered, Prog, Mesh, dt; proj::Val=Val(1.0),
                          nthreads=DEFAULT_NTHREADS)
    h = Prog.layerThickness[end]; u = Prog.normalVelocity[end]
    layered_mom_vert_aux!(L, h, Prog.tracers[end], Mesh; nthreads)
    layered_ke!(L, u, Mesh; nthreads)
    layered_edge_thickness!(L, h, Mesh; nthreads)
    layered_horz_aux!(L, h, u, Mesh; nthreads)
    layered_options(L).velVAdv && layered_vert_velocity!(L.a.wMom, L, u, h, dt, Mesh; proj,
                                                        nthreads)
    return nothing
end

"""
    layered_velocity_tendency!(L, Tend, Prog, Diag, Mesh, btrPA; viscDel2)

Tendencies::computeVelocityTendenciesOnly at the `[end]` level, in Omega's
order: PV flux and KE gradient, barotropic pressure-anomaly gradient (split
stepper; `btrPA === nothing` for the unsplit ones), del2/del4, vertical
advection, surface stress, explicit bottom drag and the baroclinic pressure
gradient. The split-explicit stepper uses `CoriolisTendMode::Separate` (PV flux
of the relative vorticity only), the unsplit ones the full potential vorticity.
"""
function layered_velocity_tendency!(L::OmegaLayered, Tend, Prog, Diag, Mesh, btrPA;
                                    viscDel2=nothing, nthreads=DEFAULT_NTHREADS)
    o = layered_options(L); a = L.a
    E = Mesh.HorzMesh.Edges
    VN, _, _ = _val_sizes(Mesh)
    backend = KA.get_backend(Tend.tendNormalVelocity)
    tend = Tend.tendNormalVelocity
    h = Prog.layerThickness[end]; u = Prog.normalVelocity[end]
    _zero!(tend, nthreads)
    layered_pv_ke_tendency!(L, tend, u, Mesh, Val(btrPA === nothing); nthreads)
    btrPA === nothing ||
        OmegaPGrad.pgrad_barotropic!(tend, btrPA, a.dmsv, E.cellsOnEdge, E.dcEdge, a.minLEB,
                                     a.maxLET; nthreads)
    layered_mixing_tendency!(L, tend, Mesh; viscDel2, nthreads)
    N = Mesh.VertMesh.nVertLevels
    o.velVAdv && ol_velocity_vadv!(backend, column_wg(N))(tend, u, a.fluxHEdge, a.wMom,
                                                          E.cellsOnEdge, a.minLEB, a.maxLET, VN,
                                                          ndrange=(N, E.nEdges))
    o.sfcStress && ol_sfc_stress!(backend, nthreads)(tend, a.normalStress, a.meanHEdge, a.minLEB,
                                                     a.maxLET, ndrange=E.nEdges)
    o.drag === :explicit && OmegaVertMix.explicit_bottom_drag!(tend, u, a.keCell, a.meanHEdge,
                                E.cellsOnEdge, a.minLEB, a.maxLET, a.dragParams; nthreads)
    if o.pgrad === :fv
        Ct = _tracer_view(Prog.tracers[end], o.iTemp); Sa = _tracer_view(Prog.tracers[end], o.iSalt)
        OmegaPGrad.pgrad_finite_volume!(tend, a.pgWork, a.pMid, a.pInt, a.zInt, Ct, Sa, a.sv,
                                        a.svDCt, a.svDSa, a.svDP, a.tidal, a.sal, E.cellsOnEdge,
                                        E.dcEdge, a.minLC, a.maxLC, a.minLEB, a.maxLET;
                                        quadrature_points=o.quadPoints, nthreads)
    elseif o.pgrad === :centered
        OmegaPGrad.pgrad_centered!(tend, a.pMid, a.pInt, a.zInt, a.sv, a.tidal, a.sal,
                                   E.cellsOnEdge, E.dcEdge, a.minLEB, a.maxLET; nthreads)
    end
    # the History stream asks for NormalVelocityTend: keep the last one
    a.velTendOut === nothing || _copy!(a.velTendOut, tend, nthreads)
    return nothing
end

"""
    layered_thickness_tracer_aux!(L, Prog, Diag, Mesh, dt)

AuxiliaryState::computePseudoThicknessTracerAux at `[end]` with the
split-explicit transport-velocity correction: vertical auxiliary variables,
edge thicknesses, `NormalTransportVelocity`, `ProvPseudoThickness` and the
transport vertical pseudo-velocity. Also leaves `Diag.thicknessFlux` =
`FluxPseudoThickEdge * NormalTransportVelocity` for the tracer advection.
"""
function layered_thickness_tracer_aux!(L::OmegaLayered, Prog, Diag, Mesh, dt;
                                       nthreads=DEFAULT_NTHREADS)
    h = Prog.layerThickness[end]
    layered_mom_vert_aux!(L, h, Prog.tracers[end], Mesh; nthreads)
    layered_edge_thickness!(L, h, Mesh; nthreads)
    layered_transport_aux!(L, Prog.normalVelocity[end], h, Diag, Mesh, dt; add=Val(true),
                           nthreads)
    return nothing
end

"""
    layered_transport_aux!(L, u, h, Diag, Mesh, dt; add=Val(false), proj=Val(1.0))

The transport part of the auxiliary state (after the edge thicknesses):
`NormalTransportVelocity` (plus the split-explicit correction when `add`),
`ProvPseudoThickness` (over `dt`), the transport vertical pseudo-velocity
(projection interval `proj * dt`), and `Diag.thicknessFlux` =
`FluxPseudoThickEdge * NormalTransportVelocity` for the tracer advection.
"""
function layered_transport_aux!(L::OmegaLayered, u, h, Diag, Mesh, dt; add::Val=Val(false),
                                proj::Val=Val(1.0), nthreads=DEFAULT_NTHREADS)
    o = layered_options(L); a = L.a
    VN, VME, _ = _val_sizes(Mesh)
    C = Mesh.HorzMesh.PrimaryCells; E = Mesh.HorzMesh.Edges
    backend = KA.get_backend(h)
    N = Mesh.VertMesh.nVertLevels
    ol_transport_aux!(backend, column_wg(N))(a.transVel, u, a.transAdd, a.minLEB, a.maxLET, VN,
                                             add, ndrange=(N, E.nEdges))
    layered_add_eddy_velocity!(L, Mesh; nthreads)      # submesoscale eddies (Milestone 4)
    ol_prov_thickness!(backend, column_wg(N))(a.provH, h, a.fluxHEdge, a.transVel,
                                              C.nEdgesOnCell, C.edgesOnCell, C.edgeSignOnCell,
                                              E.dvEdge, C.areaCell, a.minLEB, a.maxLET, a.minLC,
                                              a.maxLC, dt, VN, VME, ndrange=(N, C.nCells))
    (o.thickVAdv || o.trVAdv) && layered_vert_velocity!(a.wTr, L, a.transVel, h, dt, Mesh;
                                                        proj, nthreads)
    Diag === nothing ||
        ol_edge_flux!(backend, nthreads)(Diag.thicknessFlux, a.fluxHEdge, a.transVel,
                                         ndrange=length(a.fluxHEdge))
    return nothing
end

function layered_thickness_tendency!(L::OmegaLayered, Tend, Prog, Mesh; nthreads=DEFAULT_NTHREADS)
    o = layered_options(L); a = L.a
    VN, VME, _ = _val_sizes(Mesh)
    C = Mesh.HorzMesh.PrimaryCells; E = Mesh.HorzMesh.Edges
    N = Mesh.VertMesh.nVertLevels
    ol_thickness_tendency!(KA.get_backend(a.wTr), column_wg(N))(
        Tend.tendLayerThickness, a.fluxHEdge, a.transVel, a.wTr, C.nEdgesOnCell, C.edgesOnCell,
        C.edgeSignOnCell, E.dvEdge, C.areaCell, a.minLEB, a.maxLET, a.minLC, a.maxLC, VN, VME,
        Val(o.thickFlux), Val(o.thickVAdv), ndrange=(N, C.nCells))
    layered_sfc_thickness!(L, Tend, Mesh; nthreads)
end

"""
    layered_tracer_tendency!(L, Tend, Prog, Diag, Mesh, dt)

Tendencies::computeTracerTendenciesOnly: horizontal advection (Milestone 2
kernels, flux `FluxPseudoThickEdge * NormalTransportVelocity`), provisional
tracers for the flux-corrected vertical advection, vertical advection with the
transport pseudo-velocity, and surface restoring.
"""
function layered_tracer_tendency!(L::OmegaLayered, Tend, Prog, Diag, Mesh, dt;
                                  nthreads=DEFAULT_NTHREADS)
    TT = TracerTendency
    o = layered_options(L); a = L.a
    tend = Tend.tendTracers
    nT = size(tend, 1)
    nT == 0 && return nothing
    VN, _, _ = _val_sizes(Mesh)
    VNT = Val(nT)
    C = Mesh.HorzMesh.PrimaryCells
    nC = C.nCells
    backend = KA.get_backend(tend)
    S = Tend.tracerScratch
    tr = Prog.tracers[end]; h = Prog.layerThickness[end]
    N = Mesh.VertMesh.nVertLevels
    ol_zero_tracer_tend!(backend, column_wg(N))(tend, a.minLC, a.maxLC, VNT, VN, ndrange=(N, nC))
    # (omega_layered_hadv.jl: TracerHorzAdvOnCell on the active layers)
    layered_tracer_hadv!(L, Tend, tr, h, Diag, Mesh, dt; nthreads)
    if o.trVAdv
        O = o.trVAdvOrder
        c3 = Mesh.Transport.vertCoef3rd
        if o.trVAdvFCT
            ol_prov_tracers!(backend, column_wg(N))(S.provTracers, tr, h, tend, a.provH, dt,
                                                    a.minLC, a.maxLC, VNT, VN, ndrange=(N, nC))
            # (omega_layered_vert.jl: the Milestone 2 kernels on each column's layers)
            olv_vert_flux!(backend, column_wg(N + 1))(S.vertFlux, S.vertLoFlux, S.provTracers,
                                                      a.provH, a.wTr, c3, a.minLC, a.maxLC, VNT,
                                                      VN, Val(O), Val(true), ndrange=(N + 1, nC))
            # Advection.FCTDerivative: Val(nothing) (Stock) is the kernels' default, so the
            # stock launch is the former one; the apply pass needs the upwind flux only for
            # the Band/Frozen sign rule
            fd = get(o, :fctDeriv, nothing)
            lox = fd === nothing ? () : (S.vertLoFlux,)
            olv_vert_fct_bounds!(backend, column_wg(N))(S.flxIn, S.flxOut, S.work, S.provTracers,
                                                        a.provH, a.wTr, S.vertFlux, S.vertLoFlux, dt,
                                                        a.minLC, a.maxLC, VNT, VN, Val(fd),
                                                        ndrange=(N, nC))
            olv_vert_fct_apply!(backend, column_wg(N))(tend, S.flxIn, S.flxOut, S.work, S.vertFlux,
                                                       a.minLC, a.maxLC, VNT, VN, Val(fd), lox...;
                                                       ndrange=(N, nC))
        else
            olv_vert_flux!(backend, column_wg(N + 1))(S.vertFlux, S.vertLoFlux, tr, h, a.wTr, c3,
                                                      a.minLC, a.maxLC, VNT, VN, Val(O),
                                                      Val(false), ndrange=(N + 1, nC))
            olv_vert_std_tend!(backend, column_wg(N))(tend, S.vertFlux, a.minLC, a.maxLC, VNT,
                                                      VN, ndrange=(N, nC))
        end
    end
    if o.restore
        ol_restoring!(backend, nthreads)(tend, tr, a.climo, a.piston, a.minLC,
                                         Val(o.restoreIdx), ndrange=nC)
    end
    layered_column_tracer_terms!(L, Tend, Prog, Mesh; nthreads)
    return nothing
end

"""
    layered_vertical_mixing!(L, Prog, Mesh, dt)

VertMix::VertMixImplicit on the `[end]` state (TimeStepper::
applyImplicitVerticalMixing after the time levels are updated): tangential
velocity, cell kinetic energy for the implicit bottom drag, vertical auxiliary
variables, mixing coefficients, then one implicit (tridiagonal) diffusion step
of the normal velocity and of every tracer.
"""
function layered_vertical_mixing!(L::OmegaLayered, Prog, Mesh, dt; nthreads=DEFAULT_NTHREADS)
    o = layered_options(L); a = L.a
    (o.velVMix || o.trVMix) || return nothing
    C = Mesh.HorzMesh.PrimaryCells; E = Mesh.HorzMesh.Edges
    u = Prog.normalVelocity[end]; h = Prog.layerThickness[end]; tr = Prog.tracers[end]
    OmegaVertMix.compute_tangential_velocity!(a.vt, u, E.nEdgesOnEdge, a.eoeT, a.woeT; nthreads)
    o.drag === :implicit && layered_ke!(L, u, Mesh; nthreads)
    layered_mom_vert_aux!(L, h, tr, Mesh; nthreads)
    layered_vert_mix_coeffs!(L, u, Mesh; nthreads)
    if o.velVMix
        OmegaVertMix.vel_vert_mix_implicit!(a.uTmp, u, a.vmWork, a.sv, a.keCell, h, a.vertVisc,
                                            E.cellsOnEdge, a.minLEB, a.maxLET, dt, a.dragParams;
                                            bottom_drag=o.drag === :implicit,
                                            rayleigh=o.rayleigh, nthreads)
        _copy!(u, a.uTmp, nthreads)
    end
    if o.trVMix && size(tr, 1) > 0
        trTmp = size(a.trTmp, 1) == size(tr, 1) ? a.trTmp : view(a.trTmp, 1:size(tr, 1), :, :)
        OmegaVertMix.tracer_vert_mix_implicit!(trTmp, tr, a.vmWork, a.sv, h, a.vertDiff,
                                               a.minLC, a.maxLC, dt; nthreads)
        _copy!(tr, trTmp, nthreads)
    end
    return nothing
end

"""
    layered_prepare_step!(L, Prog, Mesh, dt)

TimeStepper::prepareNextStep (`AuxState->computeAll` with ProjDt = dt): the
auxiliary state of the current level that the first iteration of the next step
uses (and the transport velocity, for the History stream), and
`Prog.ssh[end] = SshCell`.
"""
function layered_prepare_step!(L::OmegaLayered, Prog, Mesh, dt; nthreads=DEFAULT_NTHREADS)
    layered_mom_aux!(L, Prog, Mesh, dt; nthreads)
    # the transport part of computeAll (written to the History stream; the
    # step recomputes it before use)
    layered_transport_aux!(L, Prog.normalVelocity[end], Prog.layerThickness[end], nothing, Mesh,
                           dt; nthreads)
    _copy!(Prog.ssh[end], L.a.sshCell, nthreads)
    layered_column_prepare!(L, Prog, Mesh, dt; nthreads)   # eddy velocity, KPP (Milestone 4)
    return nothing
end

"""
    layered_init!(L, Prog, Mesh, dt; read_restart=false)

SplitExplicitRK2Stepper::prepareFirstStep: prepareNextStep, then (cold start)
initializeBarotropicPressure and computeVelocitySplit on every time level. After
a restart (`read_restart = true`) the barotropic pressure anomaly and velocity
read from the restart file are kept (Omega `initializeStateFromInput` with
ReadRestart).
"""
function layered_init!(L::OmegaLayered, Prog::PrognosticVars, Mesh, dt;
                       read_restart::Bool=false, nthreads=DEFAULT_NTHREADS)
    # unsplit steppers: prepareFirstStep = prepareNextStep (omega_layered_unsplit.jl);
    # nothing of a restart is kept besides the state
    _layered_stepper(L) === :se || return layered_init_unsplit!(L, Prog, Mesh, dt; nthreads)
    a = L.a
    VN, _, _ = _val_sizes(Mesh)
    E = Mesh.HorzMesh.Edges; C = Mesh.HorzMesh.PrimaryCells
    backend = KA.get_backend(Prog.ssh[end])
    layered_prepare_step!(L, Prog, Mesh, dt; nthreads)
    if !read_restart
        ol_btr_pressure_init!(backend, nthreads)(a.btrPACur, a.pInt, a.sfcP, a.botDepth, a.maxLC,
                                                 ndrange=C.nCells)
        _copy!(a.btrPANext, a.btrPACur, nthreads)
        for lev in eachindex(Prog.normalBarotropicVelocity)
            ol_velocity_split!(backend, nthreads)(Prog.normalBarotropicVelocity[lev],
                                                  Prog.normalVelocity[end], Prog.layerThickness[end],
                                                  E.cellsOnEdge, a.minLEB, a.maxLET, VN,
                                                  ndrange=E.nEdges)
        end
    end
    for lev in eachindex(Prog.ssh)
        _copy!(Prog.ssh[lev], a.sshCell, nthreads)
    end
    KA.synchronize(backend)
    return Prog
end

"""
    layered_step!(L, dt, Prog, Diag, Tend, Mesh, ::Type{SplitExplicitRK2{NIter,NBtr,NCor}};
                  viscDel2=nothing, simTime=nothing)

One `SplitExplicitRK2Stepper::doStep` of Omega's multilayer dynamics, followed
by the implicit vertical mixing and `prepareNextStep`. `Prog.*[end-1]` is
Omega's current level and `Prog.*[end]` the next level.
"""
function layered_step!(L::OmegaLayered, dt, Prog::PrognosticVars, Diag, Tend, Mesh,
                       ::Type{SplitExplicitRK2{NIter, NBtr, NCor}};
                       viscDel2=nothing, simTime=nothing,
                       nthreads=DEFAULT_NTHREADS) where {NIter, NBtr, NCor}
    o = layered_options(L); a = L.a
    backend = KA.get_backend(Prog.ssh[end])
    HM = Mesh.HorzMesh; E = HM.Edges; C = HM.PrimaryCells
    nE = E.nEdges; nC = C.nCells
    VN, VME, VMEE = _val_sizes(Mesh)
    nT = size(Prog.tracers[end], 1)

    # initializeNextState: Next <- Cur for every prognostic field (time levels)
    advance_time_levels!(Prog; nthreads=nthreads)
    uCur = Prog.normalVelocity[end-1]; uNext = Prog.normalVelocity[end]
    hCur = Prog.layerThickness[end-1]; hNext = Prog.layerThickness[end]
    trCur = Prog.tracers[end-1]; trNext = Prog.tracers[end]
    uBtrCur = Prog.normalBarotropicVelocity[end-1]; uBtrNext = Prog.normalBarotropicVelocity[end]
    _copy!(a.btrPACur, a.btrPANext, nthreads)      # State->updateTimeLevels of the last step
    N = Mesh.VertMesh.nVertLevels
    WG = column_wg(N)
    ol_bcl_init!(backend, WG)(a.uBclCur, a.uBclNext, uCur, uBtrCur, a.minLET, a.maxLEB, VN,
                              ndrange=(N, nE))
    stageTime = simTime === nothing ? nothing : similar(simTime)

    for iter in 1:NIter
        final = iter == NIter
        # ---- Stage 1: baroclinic velocity ------------------------------------
        iter == 1 || layered_mom_aux!(L, Prog, Mesh, dt; nthreads)
        set_stage_time!(stageTime, simTime, dt, Val(iter == 1 ? 0.0 : 0.5), backend)
        layered_velocity_tendency!(L, Tend, Prog, Diag, Mesh, a.btrPANext; viscDel2=viscDel2,
                                   nthreads=nthreads)
        for _ in 1:NCor
            if o.pv
                ol_coriolis!(backend, WG)(a.iterTend, Tend.tendNormalVelocity, a.uBclNext,
                                          E.fᵉ, E.nEdgesOnEdge, E.edgesOnEdge, E.weightsOnEdge,
                                          a.minLEB, a.maxLET, VN, VMEE, ndrange=(N, nE))
            else
                _copy!(a.iterTend, Tend.tendNormalVelocity, nthreads)
            end
            ol_bcl_update!(backend, nthreads)(a.uBclNext, a.btrForcing, a.uBclCur, a.iterTend,
                                              a.meanHEdge, a.minLEB, a.maxLET, dt, VN, ndrange=nE)
        end

        # ---- Stage 2: barotropic subcycle -------------------------------------
        uSubCur, uSubCor = a.uSubA, a.uSubB
        pSubCur, pSubCor = a.pSubA, a.pSubB
        _copy!(uSubCur, uBtrCur, nthreads)
        _copy!(pSubCur, a.btrPACur, nthreads)
        _copy!(uBtrNext, uSubCur, nthreads)
        _zero!(a.btrFlux, nthreads)
        ol_column_sum_edge!(backend, nthreads)(a.bclThickEdge, a.fluxHEdge, a.minLEB, a.maxLET, VN,
                                               ndrange=nE)
        for _ in 1:(2 * NBtr)
            ol_btr_velocity!(backend, nthreads)(a.uSubPre, uSubCur, uSubCur, pSubCur, pSubCur,
                                                a.btrForcing, E.fᵉ, E.nEdgesOnEdge, E.edgesOnEdge,
                                                E.weightsOnEdge, E.cellsOnEdge, E.dcEdge, a.dmsv,
                                                a.minLEB, a.maxLET, dt, Val(0.0), Val(NBtr), VMEE,
                                                ndrange=nE)
            ol_btr_pressure!(backend, nthreads)(a.pSubPre, pSubCur, pSubCur, a.btrPANext, uSubCur,
                                                a.uSubPre, a.bclThickEdge, C.nEdgesOnCell,
                                                C.edgesOnCell, C.edgeSignOnCell, E.dvEdge,
                                                C.areaCell, E.cellsOnEdge, a.minLEB, a.maxLET, dt,
                                                Val(SE_GAMMA1), Val(0.0), Val(NBtr), VME, Val(true),
                                                ndrange=nC)
            ol_btr_velocity!(backend, nthreads)(uSubCor, uSubCur, a.uSubPre, pSubCur, a.pSubPre,
                                                a.btrForcing, E.fᵉ, E.nEdgesOnEdge, E.edgesOnEdge,
                                                E.weightsOnEdge, E.cellsOnEdge, E.dcEdge, a.dmsv,
                                                a.minLEB, a.maxLET, dt, Val(SE_GAMMA2), Val(NBtr),
                                                VMEE, ndrange=nE)
            ol_btr_pressure!(backend, nthreads)(pSubCor, pSubCur, a.pSubPre, a.btrPANext, uSubCur,
                                                uSubCor, a.bclThickEdge, C.nEdgesOnCell,
                                                C.edgesOnCell, C.edgeSignOnCell, E.dvEdge,
                                                C.areaCell, E.cellsOnEdge, a.minLEB, a.maxLET, dt,
                                                Val(SE_GAMMA3), Val(SE_GAMMA2), Val(NBtr), VME,
                                                Val(false), ndrange=nC)
            ol_btr_accumulate!(backend, nthreads)(uBtrNext, a.btrFlux, uSubCur, uSubCor, pSubCur,
                                                  pSubCor, a.btrPANext, a.bclThickEdge,
                                                  E.cellsOnEdge, a.minLEB, a.maxLET, ndrange=nE)
            uSubCur, uSubCor = uSubCor, uSubCur
            pSubCur, pSubCor = pSubCor, pSubCur
        end
        ol_btr_average!(backend, nthreads)(uBtrNext, a.btrFlux, Val(NBtr), ndrange=nE)
        _copy!(a.btrPANext, pSubCur, nthreads)

        # ---- computeTransportVelocity -------------------------------------------
        ol_transport_velocity!(backend, nthreads)(uNext, a.transAdd, uBtrNext, a.uBclNext,
                                                  a.btrFlux, hNext, E.cellsOnEdge, a.minLEB,
                                                  a.maxLET, VN, ndrange=nE)

        # ---- Stage 3: thickness and tracers -------------------------------------
        layered_thickness_tracer_aux!(L, Prog, Diag, Mesh, dt; nthreads)
        layered_thickness_tendency!(L, Tend, Prog, Mesh; nthreads)
        layered_tracer_tendency!(L, Tend, Prog, Diag, Mesh, dt; nthreads)
        ol_update_thickness!(backend, WG)(hNext, hCur, Tend.tendLayerThickness, dt, a.minLC,
                                          a.maxLC, Val(final ? 1.0 : 0.5), VN, ndrange=(N, nC))
        if nT > 0
            ol_update_tracers!(backend, WG)(trNext, trCur, hCur, hNext, Tend.tendTracers,
                                            Tend.tendLayerThickness, dt, a.minLC, a.maxLC,
                                            Val(final), Val(nT), VN, ndrange=(N, nC))
        end
        # finalizeTimeStepIterationState
        if final
            ol_reconstruct!(backend, WG)(uNext, a.uBclNext, a.uBclCur, uBtrNext, a.minLEB,
                                         a.maxLET, VN, ndrange=(N, nE))
        end
        OmegaVertCoord.compute_total_pseudo_thickness!(a.totH, hNext, a.minLC, a.maxLC; nthreads)
        ol_btr_pressure_reset!(backend, nthreads)(a.btrPANext, a.totH, a.botDepth, ndrange=nC)
    end

    # updateTimeLevels, then applyImplicitVerticalMixing on the new current level
    layered_vertical_mixing!(L, Prog, Mesh, dt; nthreads)
    advance_sim_time!(simTime, dt, backend)
    layered_prepare_step!(L, Prog, Mesh, dt; nthreads)
    return nothing
end

# ---------------------------------------------------------------------------
# Omega configuration -> OmegaLayered
# ---------------------------------------------------------------------------

_cfg_float(x) = x isa AbstractString ? parse(Float64, x) : Float64(x)

_layered_history_contents(Config) =
    config_has(Config.streams, "output") ?
        string.(config_get(config_get(Config.streams, "output"), "contents", Any[])) : String[]

"""
    ocn_physics_layered(Config, Mesh) -> NamedTuple

The `physics` of an Omega configuration that runs the multilayer dynamics
(see [`omega_layered_config`](@ref)): `(layered = OmegaLayered(...),)`. Every
Omega switch that would change the solution but is not ported raises an error.
"""
function ocn_physics_layered(Config, Mesh)
    O = Config.namelist.dict["omega"]
    T = get(O, "Tendencies", Dict{Any,Any}())
    on(key, d=T; default=false) = Bool(get(d, key, default))
    unsupported = String[]
    check(cond, what) = cond && push!(unsupported, what)

    TI = get(O, "TimeIntegration", Dict())
    sname = _layered_stepper_name(O)
    stepper = sname == "splitexplicitrk2" ? :se : sname == "rungekutta4" ? :rk4 :
              sname == "forwardbackward" ? :fb : :bad
    check(stepper === :bad, "TimeStepper = $(get(TI, "TimeStepper", "")) (multilayer)")
    MS = get(TI, "ModeSplitShare", Dict())
    if stepper === :se
        btrts = string(get(MS, "BtrTimeStepper", "Predictor-Corrector"))
        check(btrts != "Predictor-Corrector", "BtrTimeStepper = $btrts (only Predictor-Corrector)")
        check(on("ReinitSplitVelocity", MS), "ModeSplitShare.ReinitSplitVelocity = true")
    end
    A = get(O, "Advection", Dict())
    fluxthick = string(get(A, "FluxThicknessType", "Center"))
    check(lowercase(fluxthick) != "center", "Advection.FluxThicknessType = $fluxthick (only Center)")
    check(on("SSHTendencyEnable"),
          stepper === :se ? "SSHTendencyEnable = true with SplitExplicitRK2 (Omega aborts)" :
                            "SSHTendencyEnable = true (multilayer)")
    thickFlux = on("ThicknessFluxTendencyEnable"; default=true)

    pv, ke = on("PVTendencyEnable"; default=true), on("KETendencyEnable"; default=true)
    check(!pv && ke, "KETendencyEnable without PVTendencyEnable (multilayer)")
    del2 = on("VelDiffTendencyEnable"); del4 = on("VelHyperDiffTendencyEnable")
    # HorzMesh.MeshScalingEnable scales ViscDel2/ViscDel4 per edge (omega_mesh_scaling)
    meshScaling = on("MeshScalingEnable", get(O, "HorzMesh", Dict()))

    # pressure gradient
    PG = get(O, "PressureGrad", Dict())
    pgOn = on("PressureGradTendencyEnable"; default=true)
    pgType = lowercase(string(get(PG, "PressureGradType", "Centered")))
    pgrad = !pgOn ? :none : pgType == "finitevolume" ? :fv : pgType == "centered" ? :centered : :bad
    check(pgrad === :bad, "PressureGrad.PressureGradType = $pgType")
    quad = Int(get(PG, "QuadraturePoints", 2))
    if pgrad === :fv
        check(Int(get(PG, "HorzOrder", 2)) != 2, "PressureGrad.HorzOrder != 2")
        check(lowercase(string(get(PG, "VerticalReconstruction", "linear"))) != "linear",
              "PressureGrad.VerticalReconstruction (only linear)")
        check(!(1 <= quad <= 4), "PressureGrad.QuadraturePoints = $quad")
    end

    # equation of state
    E = get(O, "Eos", Dict())
    eosType = lowercase(string(get(E, "EosType", "teos10")))
    eos = eosType == "linear" ? :linear : eosType in ("teos10", "teos-10") ? :teos10 :
          eosType == "constant" ? :constant : :bad
    check(eos === :bad, "Eos.EosType = $eosType")
    EL = get(E, "Linear", Dict())
    eosParams = (DRhoDT=_cfg_float(get(EL, "DRhoDT", -0.2)), DRhoDS=_cfg_float(get(EL, "DRhoDS", 0.8)),
                 RhoT0S0=_cfg_float(get(EL, "RhoT0S0", 1000.0)))

    # bottom drag
    BD = get(T, "BottomDragTendency", Dict())
    dragOn = on("Enable", BD; default=true)
    mode = lowercase(string(get(BD, "Mode", "Implicit")))
    check(dragOn && lowercase(string(get(BD, "Type", "Constant"))) != "constant",
          "BottomDragTendency.Type (only Constant)")
    drag = !dragOn ? :none : mode == "implicit" ? :implicit : mode == "explicit" ? :explicit : :bad
    check(drag === :bad, "BottomDragTendency.Mode = $mode")
    dragCoeff = _cfg_float(get(BD, "BottomDragCoeff", 0.0))

    # vertical mixing
    velVMix = on("VelVertMixTendencyEnable"; default=true)
    trVMix = on("TracerVertMixTendencyEnable"; default=true)
    check(drag === :implicit && !velVMix,
          "BottomDragTendency Mode Implicit without VelVertMixTendencyEnable (Omega aborts)")
    VMx = get(O, "VertMix", Dict())
    Bk = get(VMx, "Background", Dict()); Cv = get(VMx, "Convective", Dict())
    Sh = get(VMx, "Shear", Dict())
    conv = on("Enable", Cv; default=true); shear = on("Enable", Sh; default=true)
    vmixParams = OmegaVertMix.default_vmix_params(
        BackDiff=_cfg_float(get(Bk, "Diffusivity", 1e-5)),
        BackVisc=_cfg_float(get(Bk, "Viscosity", 1e-4)),
        ConvDiff=_cfg_float(get(Cv, "Diffusivity", 1.0)),
        TriggerBVF=_cfg_float(get(Cv, "TriggerBVF", 0.0)),
        BaseShearValue=_cfg_float(get(Sh, "BaseShearValue", 0.005)),
        RiCrit=_cfg_float(get(Sh, "RiCrit", 0.7)),
        Exponent=_cfg_float(get(Sh, "Exponent", 3.0)))
    riLoops = Int(get(Sh, "RiSmoothLoops", 2))

    # tracers
    names = tracer_names(Config)
    nT = length(names)
    iTemp = findfirst(==("Temperature"), names); iSalt = findfirst(==("Salinity"), names)
    check(iTemp === nothing || iSalt === nothing,
          "multilayer runs need the Temperature and Salinity tracers (Eos)")
    hadvOn = nT > 0 && on("TracerHorzAdvTendencyEnable"; default=true)
    # one layer (barotropic_gyre): no interior interface, the vertical flux is
    # identically zero (and tracers_required builds no Transport for it)
    vadvOn = nT > 0 && Mesh.VertMesh.nVertLevels > 1 &&
             on("TracerVertAdvTendencyEnable"; default=true)
    horder = Int(get(A, "HorzTracerFluxOrder", 3))
    hfct = on("HorzTracerFluxLimiterEnable", A; default=true)
    check(hadvOn && !(horder in (2, 3, 4)), "HorzTracerFluxOrder = $horder")
    check(hadvOn && hfct && horder == 2, "HorzTracerFluxLimiterEnable with HorzTracerFluxOrder = 2 (Omega aborts)")
    vorder = Int(get(A, "VerticalTracerFluxOrder", 3))
    check(vadvOn && !(vorder in (2, 3, 4)), "VerticalTracerFluxOrder = $vorder")
    vfct = on("VerticalTracerFluxLimiterEnable", A; default=true)
    check(on("TracerDiffTendencyEnable"), "TracerDiffTendencyEnable (tracer del2)")
    # tracer del4 with a zero coefficient adds exactly nothing in Omega
    check(on("TracerHyperDiffTendencyEnable") && _cfg_float(get(T, "EddyDiff4", 0.0)) != 0,
          "TracerHyperDiffTendencyEnable with EddyDiff4 != 0 (tracer del4)")
    check(on("FrazilTendencyEnable"), "FrazilTendencyEnable")
    # surface tracer/thickness forcing, penetrating shortwave, KPP (Milestone 4)
    hist = omega_output_contents(O)
    copts, cparams = layered_column_physics(O, T, names, nT, (velVMix, trVMix), unsupported;
                                            hist_contents=hist)
    restore = nT > 0 && on("SurfaceTracerRestoringEnable")
    SR = get(O, "SurfaceRestoring", Dict())
    restoreIdx = Int[]
    if restore
        for n in get(SR, "TracersToRestore", Any[])
            i = findfirst(==(string(n)), names)
            i === nothing ? push!(unsupported, "SurfaceRestoring.TracersToRestore: unknown tracer $n") :
                (i in restoreIdx || push!(restoreIdx, i))
        end
    end
    piston = _cfg_float(get(SR, "PistonVelocity", 1.585e-5))

    check(on("UseCustomTendency"), "UseCustomTendency (multilayer)")
    # Rayleigh damping: implicit, in the velocity vertical-mixing solve
    RD = get(O, "RayleighDamping", Dict())
    rayleigh = on("Enable", RD)
    rayleighCoeff = rayleigh ? _cfg_float(get(RD, "DampingCoeff", 0.0)) : 0.0
    check(rayleigh && !velVMix,
          "RayleighDamping Enable without VelVertMixTendencyEnable (Omega aborts)")
    check(rayleigh && rayleighCoeff < 0, "RayleighDamping.DampingCoeff < 0 (Omega aborts)")
    St = get(O, "State", Dict())
    for key in ("PrescribeVelocityType", "PrescribeThicknessType")
        v = lowercase(string(get(St, key, "None")))
        check(v != "none", "State.$key = $v (multilayer)")
    end

    isempty(unsupported) || error("Omega options not yet supported by UnstructuredOceans.jl:\n  - " *
                                  join(unsupported, "\n  - "))

    opts = (stepper=stepper, pv=pv, del2=del2, del4=del4, thickFlux=thickFlux,
            thickVAdv=on("ThicknessVertAdvTendencyEnable"; default=true),
            velVAdv=on("VelocityVertAdvTendencyEnable"; default=true),
            trHAdv=hadvOn ? (hfct ? :fct : :std) : :none,
            trVAdv=vadvOn, trVAdvOrder=vorder, trVAdvFCT=vfct,
            pgrad=pgrad, quadPoints=quad, eos=eos, svDerivs=pgType == "finitevolume",
            sfcStress=on("SfcStressForcingTendencyEnable"),
            restore=restore && !isempty(restoreIdx), restoreIdx=Tuple(restoreIdx),
            velVMix=velVMix, trVMix=trVMix, shear=shear, conv=conv, riSmoothLoops=riLoops,
            drag=drag, iTemp=Int(iTemp), iSalt=Int(iSalt), ke=ke, rayleigh=rayleigh,
            keepTend="NormalVelocityTend" in _layered_history_contents(Config))
    opts = merge(opts, copts)
    # Advection.FCTDerivative (derivative rule of the FCT limiters; values unchanged). The key is
    # added only when not Stock, so the stock options are exactly the former ones.
    fctDeriv = TracerTendency.fct_deriv_option(A)
    fctDeriv === nothing || (opts = merge(opts, (fctDeriv=fctDeriv,)))
    L = OmegaLayered(Config, Mesh, opts; nTracers=nT, eosParams=eosParams,
                     vmixParams=vmixParams, dragCoeff=dragCoeff, piston=piston,
                     colParams=cparams, rayleighCoeff=rayleighCoeff,
                     meshScaling=meshScaling && (del2 || del4))
    return (layered=L,)
end
