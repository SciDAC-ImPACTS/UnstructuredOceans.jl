# ---------------------------------------------------------------------------
# Support for automatic differentiation of whole runs (Enzyme.jl): loss
# functionals, the checkpointed model state, the parameters of the Omega
# multilayer state, and the plain stepping loop used by forward mode. The
# Enzyme-specific parts are in ext/UnstructuredOceansEnzymeExt.jl
# (`ocn_init_shadows(model)`, forward mode) and
# ext/UnstructuredOceansCheckpointingExt.jl (`ocn_run_loop_checkpointed!`).
# ---------------------------------------------------------------------------

# ===========================================================================
# Loss functionals
# ===========================================================================
#
# Every loss adds its value to a 1-element device array `acc` through a
# KernelAbstractions kernel with a single work item that sums sequentially:
# Enzyme differentiates KA kernels like every other kernel of the model, but has
# no rule for a GPU `mapreduce`/`sum`. The sequential sum also makes the value
# (and its adjoint) independent of the launch configuration.

"""
    AbstractLoss

Supertype of the scalar objectives [`ocn_run_loop_checkpointed!`](@ref)
differentiates: [`SshSquared`](@ref), [`WeightedSum`](@ref), [`Misfit`](@ref),
[`RegionTracerContent`](@ref), [`SectionTransport`](@ref),
[`BoundaryLayerDepth`](@ref), [`BottomTracer`](@ref), [`BottomDensity`](@ref),
[`RegionHeatContent`](@ref) and [`TimeIntegrated`](@ref). A loss is
evaluated on the state at the last time level (`Prog.*[end]`) by
[`ocn_loss!`](@ref).
"""
abstract type AbstractLoss end

"""
    SshSquared()

``J = \\sum_i \\mathrm{ssh}_i^2`` over all cells (the paper's loss).
"""
struct SshSquared <: AbstractLoss end

const LOSS_FIELDS = (:ssh, :normalVelocity, :layerThickness, :tracers, :normalBarotropicVelocity)

function _check_loss_field(field::Symbol)
    field in LOSS_FIELDS ||
        throw(ArgumentError("loss field must be one of $(LOSS_FIELDS), got :$field"))
    return field
end

"""
    WeightedSum(field::Symbol, w)

``J = \\sum_i w_i x_i`` where `x = Prog.<field>[end]` (`:ssh`,
`:normalVelocity`, `:layerThickness`, `:tracers` or
`:normalBarotropicVelocity`) and `w` is an array of the same size on the
model's backend. Linear in the state, so it is also the loss of the
forward/reverse dot test.
"""
struct WeightedSum{F, W} <: AbstractLoss
    w::W
end
WeightedSum(field::Symbol, w) = WeightedSum{_check_loss_field(field), typeof(w)}(w)

"""
    Misfit(field::Symbol, ref, w)

``J = \\sum_i w_i (x_i - \\mathrm{ref}_i)^2`` with `x = Prog.<field>[end]`
(data assimilation and calibration against a reference state `ref`).
"""
struct Misfit{F, R, W} <: AbstractLoss
    ref::R
    w::W
end
Misfit(field::Symbol, ref, w) = Misfit{_check_loss_field(field), typeof(ref), typeof(w)}(ref, w)

"""
    RegionTracerContent(mask, tracer::Integer)

Thickness-weighted tracer content
``J = \\sum_c m_c \\sum_{k} h_{k,c}\\, \\phi_{l,k,c}`` of tracer `l = tracer`
over the active layers `minLevelCell[c]:maxLevelCell[c]` of each cell. `mask` is a
per-cell weight on the model's backend: 0/1 for a region, or `areaCell` times
the region indicator for a volume integral.
"""
struct RegionTracerContent{L, M} <: AbstractLoss
    mask::M
end
RegionTracerContent(mask, tracer::Integer) = RegionTracerContent{Int(tracer), typeof(mask)}(mask)

"""
    SectionTransport(edges, signs)

Volume transport across a section of edges (m³ s⁻¹; divide by 1e6 for Sv),
``J = \\sum_{e \\in \\text{edges}} s_e\\, d_{v,e} \\sum_k \\bar h_{k,e}\\, u_{k,e}``,
where `u = Prog.normalVelocity[end]`, ``d_{v,e}`` is `dvEdge`, ``\\bar h_{k,e}``
is the mean of the layer thicknesses of the two cells of the edge (Omega's
centred flux thickness) and the sum runs over the layers active in both cells.
`edges` is an integer vector of edge indices and `signs` a `Float64` vector of
±1 (the orientation of each edge's normal relative to the section's positive
direction), both on the model's backend. Edges on the boundary (one cell
missing) use the thickness of the existing cell. Works on the shallow-water and
the multilayer paths.
"""
struct SectionTransport{E, S} <: AbstractLoss
    edges::E
    signs::S
    function SectionTransport(edges, signs)
        length(edges) == length(signs) ||
            throw(DimensionMismatch("SectionTransport: $(length(edges)) edges, $(length(signs)) signs"))
        return new{typeof(edges), typeof(signs)}(edges, signs)
    end
end

"""
    section_edges(mesh, inR; edge_mask=nothing) -> (edges, signs)

The section of the edges between a set of cells `R` (`inR`, a host `Bool`
vector over the cells) and the other cells: every edge with both cells present
and exactly one of them in `R`, with sign `+1` when its first cell
(`cellsOnEdge[1, e]`, the side the normal velocity points away from) is in `R`.
[`SectionTransport`](@ref)`(edges, signs)` is then the volume transport out of
`R` across the section. `edge_mask` (a host `Bool` vector over the edges)
keeps only part of the cut, e.g. the edges of one strait when `R` is a whole
basin. Returns host vectors (`Int32`, `Float64`); adapt them to the model's
backend before building the loss.
"""
function section_edges(mesh, inR::AbstractVector{Bool}; edge_mask=nothing)
    coe = Array(mesh.HorzMesh.Edges.cellsOnEdge)
    nE = size(coe, 2)
    edge_mask === nothing || length(edge_mask) == nE ||
        throw(DimensionMismatch("section_edges: edge_mask has $(length(edge_mask)) entries, $nE edges"))
    edges = Int32[]; signs = Float64[]
    for e in 1:nE
        c1, c2 = coe[1, e], coe[2, e]
        (c1 > 0 && c2 > 0) || continue
        inR[c1] == inR[c2] && continue
        (edge_mask === nothing || edge_mask[e]) || continue
        push!(edges, e); push!(signs, inR[c1] ? 1.0 : -1.0)
    end
    return edges, signs
end

"""
    BoundaryLayerDepth(mask)

KPP ocean surface boundary-layer depth (m),
``J = \\sum_c m_c\\, h_{\\mathrm{OSBL},c}`` with `mask` a per-cell weight on the
model's backend (e.g. `1/nCells` for the mean). Multilayer model with KPP only;
the depth is the one `updateKPPFields` computed at the end of the last step
(`L.a.kpp.osbl`, after the smoothing if it is on). The depth is interpolated
between layers from the bulk Richardson number, so it is continuous in the
state; its derivative changes where the boundary-layer index moves to another
layer (piecewise smooth, see `OmegaKPP`).
"""
struct BoundaryLayerDepth{M} <: AbstractLoss
    mask::M
end

"""
    BottomTracer(mask, tracer::Integer)

Tracer `tracer` in the deepest active layer of each cell (`maxLevelCell`),
``J = \\sum_c m_c\\, \\phi_{l,\\,k_{\\max}(c),\\,c}`` (bottom-water property, e.g.
the temperature of an overflow plume downstream of the sill). With
`mask = areaCell · indicator / Σ(areaCell · indicator)` it is the area mean.
"""
struct BottomTracer{L, M} <: AbstractLoss
    mask::M
end
BottomTracer(mask, tracer::Integer) = BottomTracer{Int(tracer), typeof(mask)}(mask)

"""
    BottomDensity(mask)

In-situ density (kg m⁻³) of the deepest active layer of each cell,
``J = \\sum_c m_c / v_{k_{\\max}(c),\\,c}`` with `v` the specific volume of the
equation of state (`L.a.sv`, computed for the final state by the auxiliary
state update at the end of the last step). Multilayer model only. Overflow:
density of the plume downstream of the sill.
"""
struct BottomDensity{M} <: AbstractLoss
    mask::M
end

"""
    RegionHeatContent(mask, zmax; tracer=1, rho_cp=RhoSw*Cp0Sw)

Heat content of the upper `zmax` metres of a region (J when `mask` is `areaCell`
times the region indicator),
``J = \\rho_0 c_p \\sum_c m_c \\sum_k f_{k,c}\\, h_{k,c}\\, T_{k,c}``,
where ``f_{k,c} = \\min(1, \\max(0, (z_{\\max} - d_{k,c})/h_{k,c}))`` is the
fraction of layer `k` above the depth `zmax`, ``d_{k,c}`` the depth of the top
of the layer below the free surface (the sum of the thicknesses above it) and
`T` the tracer `tracer` (conservative temperature). `zmax = Inf` gives the
whole column. ``\\rho_0 c_p`` defaults to Omega's reference density times the
TEOS-10 heat capacity. The partial layer is summed as ``(z_{\\max} - d_{k,c}) T_{k,c}``
(branches, no division: no 0·∞ in the adjoint when `zmax = Inf`). The derivative is
piecewise smooth: it changes where a layer interface crosses `zmax`.
"""
struct RegionHeatContent{L, M, P} <: AbstractLoss
    mask::M
    p::P            # [zmax, rho_cp] on the mask's backend (no scalar kernel arguments:
                    # a Float64 field of a Duplicated loss is an Active GPU kernel argument)
end
function RegionHeatContent(mask, zmax::Real; tracer::Integer=1,
                           rho_cp::Real=OmegaConstants.RhoSw * OmegaConstants.Cp0Sw)
    p = similar(mask, Float64, 2)
    copyto!(p, [Float64(zmax), Float64(rho_cp)])
    return RegionHeatContent{Int(tracer), typeof(mask), typeof(p)}(mask, p)
end

"""
    TimeIntegrated(loss::AbstractLoss)

``J = \\sum_{n=1}^{N} J_{\\text{loss}}(x^n)``: `loss` evaluated after every one
of the `N` steps (not on the initial state), accumulated inside the
checkpointed loop. Multiply the weights of `loss` by `dt` for a time integral.
"""
struct TimeIntegrated{L <: AbstractLoss} <: AbstractLoss
    loss::L
end

_loss_field(model, ::Val{:ssh}) = model.Prog.ssh[end]
_loss_field(model, ::Val{:normalVelocity}) = model.Prog.normalVelocity[end]
_loss_field(model, ::Val{:layerThickness}) = model.Prog.layerThickness[end]
_loss_field(model, ::Val{:tracers}) = model.Prog.tracers[end]
_loss_field(model, ::Val{:normalBarotropicVelocity}) = model.Prog.normalBarotropicVelocity[end]

# Single work-item loss kernels: the running sum is kept in a register and stored once
# (same additions in the same order as accumulating into acc[1]), so the reverse kernel
# needs no per-iteration cache (see sum_array).
@kernel function loss_wsum!(acc, x, w, n)
    @inbounds begin
        a = acc[1]
        for j = 1:n
            a = a + w[j] * x[j]
        end
        acc[1] = a
    end
end

@kernel function loss_misfit!(acc, x, ref, w, n)
    @inbounds begin
        a = acc[1]
        for j = 1:n
            d = x[j] - ref[j]
            a = a + w[j] * d * d
        end
        acc[1] = a
    end
end

@kernel function loss_tracer_content!(acc, tr, h, mask, minLC, maxLC, ::Val{L}, nC, N) where {L}
    @inbounds begin
        a = acc[1]
        for c = 1:nC
            s = 0.0
            for k = 1:N
                if k >= minLC[c] && k <= maxLC[c]
                    s += h[k, c] * tr[L, k, c]
                end
            end
            a = a + mask[c] * s
        end
        acc[1] = a
    end
end

@kernel function loss_section_transport!(acc, u, h, edges, signs, geo, minLC, maxLC, nE, N)
    @inbounds begin
        cellsOnEdge, dvEdge = geo
        a = acc[1]
        for j = 1:nE
            e = edges[j]
            c1 = cellsOnEdge[1, e]; c2 = cellsOnEdge[2, e]
            ca = c1 > 0 ? c1 : c2
            cb = c2 > 0 ? c2 : c1
            kmin = max(minLC[ca], minLC[cb]); kmax = min(maxLC[ca], maxLC[cb])
            s = 0.0
            for k = 1:N
                if k >= kmin && k <= kmax
                    s += 0.5 * (h[k, ca] + h[k, cb]) * u[k, e]
                end
            end
            a = a + signs[j] * dvEdge[e] * s
        end
        acc[1] = a
    end
end

@kernel function loss_bottom_tracer!(acc, tr, mask, maxLC, ::Val{L}, nC) where {L}
    @inbounds begin
        a = acc[1]
        for c = 1:nC
            a = a + mask[c] * tr[L, maxLC[c], c]
        end
        acc[1] = a
    end
end

@kernel function loss_bottom_density!(acc, sv, mask, maxLC, nC)
    @inbounds begin
        a = acc[1]
        for c = 1:nC
            a = a + mask[c] / sv[maxLC[c], c]
        end
        acc[1] = a
    end
end

@kernel function loss_heat_content!(acc, tr, h, mask, minLC, maxLC, p, ::Val{L},
                                    nC, N) where {L}
    @inbounds begin
        zmax = p[1]; rho_cp = p[2]
        b = 0.0
        for c = 1:nC
            s = 0.0
            d = 0.0                       # depth of the top of layer k
            for k = 1:N
                if k >= minLC[c] && k <= maxLC[c]
                    hk = h[k, c]
                    r = zmax - d          # thickness of layer k above zmax, if positive
                    if r >= hk
                        s += hk * tr[L, k, c]
                    elseif r > 0.0
                        s += r * tr[L, k, c]
                    end
                    d += hk
                end
            end
            b = b + mask[c] * s
        end
        acc[1] = acc[1] + rho_cp * b
    end
end

"""
    ocn_loss!(acc, loss::AbstractLoss, model::OceanModel)

Add the value of `loss` on the current state of `model` to `acc[1]` (a
1-element array on the model's backend) with a single-work-item KA kernel.
[`TimeIntegrated`](@ref) adds its inner loss (the per-step accumulation).
"""
function ocn_loss!(acc, ::SshSquared, model)
    x = model.Prog.ssh[end]
    sum_array(KernelAbstractions.get_backend(x), 1)(acc, x, length(x), ndrange=1)
    return nothing
end

function ocn_loss!(acc, loss::WeightedSum{F}, model) where {F}
    x = _loss_field(model, Val(F))
    length(loss.w) == length(x) || throw(DimensionMismatch("WeightedSum weights"))
    loss_wsum!(KernelAbstractions.get_backend(x), 1)(acc, x, loss.w, length(x), ndrange=1)
    return nothing
end

function ocn_loss!(acc, loss::Misfit{F}, model) where {F}
    x = _loss_field(model, Val(F))
    length(loss.w) == length(x) == length(loss.ref) || throw(DimensionMismatch("Misfit arrays"))
    loss_misfit!(KernelAbstractions.get_backend(x), 1)(acc, x, loss.ref, loss.w, length(x),
                                                      ndrange=1)
    return nothing
end

function ocn_loss!(acc, loss::RegionTracerContent{L}, model) where {L}
    tr = model.Prog.tracers[end]; h = model.Prog.layerThickness[end]
    VM = model.Mesh.VertMesh
    N, nC = size(h)
    1 <= L <= size(tr, 1) || throw(ArgumentError("RegionTracerContent: no tracer $L"))
    loss_tracer_content!(KernelAbstractions.get_backend(h), 1)(acc, tr, h, loss.mask,
                                                              VM.minLevelCell, VM.maxLevelCell,
                                                              Val(L), nC, N, ndrange=1)
    return nothing
end

function ocn_loss!(acc, loss::SectionTransport, model)
    u = model.Prog.normalVelocity[end]; h = model.Prog.layerThickness[end]
    VM = model.Mesh.VertMesh; E = model.Mesh.HorzMesh.Edges
    N = size(h, 1)
    # MeshArrays (inactive): passed as plain arrays, dvEdge would be shadowed by itself
    # (the shadow model aliases the mesh) and the adjoint would be added into the mesh
    loss_section_transport!(KernelAbstractions.get_backend(h), 1)(
        acc, u, h, loss.edges, loss.signs, MeshArrays((E.cellsOnEdge, E.dvEdge)), VM.minLevelCell,
        VM.maxLevelCell, length(loss.edges), N, ndrange=1)
    return nothing
end

_layered_a(model, what) = haskey(model.physics, :layered) ? model.physics.layered.a :
    throw(ArgumentError("$what needs the Omega multilayer model"))

function ocn_loss!(acc, loss::BoundaryLayerDepth, model)
    a = _layered_a(model, "BoundaryLayerDepth")
    haskey(a, :kpp) || throw(ArgumentError("BoundaryLayerDepth: KPP is off in this configuration"))
    x = a.kpp.osbl
    length(loss.mask) == length(x) || throw(DimensionMismatch("BoundaryLayerDepth mask"))
    loss_wsum!(KernelAbstractions.get_backend(x), 1)(acc, x, loss.mask, length(x), ndrange=1)
    return nothing
end

function ocn_loss!(acc, loss::BottomTracer{L}, model) where {L}
    tr = model.Prog.tracers[end]
    VM = model.Mesh.VertMesh
    nC = size(tr, 3)
    1 <= L <= size(tr, 1) || throw(ArgumentError("BottomTracer: no tracer $L"))
    loss_bottom_tracer!(KernelAbstractions.get_backend(tr), 1)(acc, tr, loss.mask, VM.maxLevelCell,
                                                              Val(L), nC, ndrange=1)
    return nothing
end

function ocn_loss!(acc, loss::BottomDensity, model)
    sv = _layered_a(model, "BottomDensity").sv
    VM = model.Mesh.VertMesh
    loss_bottom_density!(KernelAbstractions.get_backend(sv), 1)(acc, sv, loss.mask, VM.maxLevelCell,
                                                               size(sv, 2), ndrange=1)
    return nothing
end

function ocn_loss!(acc, loss::RegionHeatContent{L}, model) where {L}
    tr = model.Prog.tracers[end]; h = model.Prog.layerThickness[end]
    VM = model.Mesh.VertMesh
    N, nC = size(h)
    1 <= L <= size(tr, 1) || throw(ArgumentError("RegionHeatContent: no tracer $L"))
    loss_heat_content!(KernelAbstractions.get_backend(h), 1)(acc, tr, h, loss.mask, VM.minLevelCell,
                                                            VM.maxLevelCell, loss.p, Val(L), nC, N, ndrange=1)
    return nothing
end

ocn_loss!(acc, loss::TimeIntegrated, model) = ocn_loss!(acc, loss.loss, model)

# the parts of a loss evaluated inside the time loop (after every step) and
# after it (on the final state)
loss_after_step!(acc, ::AbstractLoss, model) = nothing
loss_after_step!(acc, loss::TimeIntegrated, model) = ocn_loss!(acc, loss.loss, model)
loss_final!(acc, loss::AbstractLoss, model) = ocn_loss!(acc, loss, model)
loss_final!(acc, ::TimeIntegrated, model) = nothing

"""
    ocn_loss_value(model, nsteps; loss=SshSquared()) -> Float64

Primal value of `loss` after advancing `model` (in place) `nsteps` steps, as
[`ocn_run_loop_checkpointed!`](@ref) defines it. For finite differences and
Taylor tests.
"""
function ocn_loss_value(model, nsteps::Int; loss::AbstractLoss=SshSquared())
    acc = KernelAbstractions.zeros(KernelAbstractions.get_backend(model.Prog.ssh[end]), Float64, 1)
    for _ in 1:nsteps
        ocn_step!(model)
        loss_after_step!(acc, loss, model)
    end
    loss_final!(acc, loss, model)
    return Array(acc)[1]
end

# ===========================================================================
# Forward mode
# ===========================================================================

"""
    ocn_run_loop_fwd!(model::OceanModel, nsteps)

Advance `model` `nsteps` steps with [`ocn_step!`](@ref) (shallow-water or Omega
multilayer). This is the function forward-mode AD differentiates: with Enzyme
loaded, `ocn_run_loop_fwd!(model, d_model, nsteps)` runs
`autodiff(Forward, ocn_run_loop_fwd!, Const, Duplicated(model, d_model), Const(nsteps))`,
so `d_model.Prog` on return holds the tangent of the final state along the
seed set in `d_model` (e.g. one entry of a parameter of
[`layered_params`](@ref)`(d_model.physics.layered)` set to 1).
"""
function ocn_run_loop_fwd!(model::OceanModel, nsteps::Int)
    for _ in 1:nsteps
        ocn_step!(model)
    end
    return nothing
end

# ===========================================================================
# State of the Omega multilayer model, by role in a checkpointed adjoint
# ===========================================================================
#
# `OmegaLayered.a` holds four kinds of arrays:
#   (a) carry-over state: read by the next step before it is overwritten
#       (listed by `layered_carry_paths`, established empirically by the scramble
#       test in test/enzyme/test_Enzyme_checkpointed.jl);
#   (b) parameters and forcing (`layered_param_paths`): never written by a step,
#       differentiable controls with their own shadows;
#   (c) static mesh-derived data (`layered_static_paths`): never written;
#   (d) scratch: everything else, overwritten before it is read in every step.
# A checkpoint of the model needs Prog, simTime and (a) only
# (`ocn_checkpoint_copy`); (b), (c), (d), Diag and Tend can be shared between
# the live model and its checkpoints.

const LAYERED_STATIC_PATHS = ((:minLC,), (:maxLC,), (:minLET,), (:minLEB,), (:maxLET,), (:maxLEB,),
                              (:eoeT,), (:woeT,), (:botDepth,), (:wts,), (:horz, :minLVT),
                              (:horz, :maxLVB), (:refPML,), (:smTimeScale,), (:provis, :coef))
const LAYERED_PARAM_PATHS = ((:sfcP,), (:tidal,), (:sal,), (:vmixParams,), (:dragParams,),
                             (:normalStress,), (:climo,), (:piston,), (:meshScaling, :del2),
                             (:meshScaling, :del4), (:sflux,), (:kRed,), (:kBlue,), (:swParams,),
                             (:smParams,), (:kpp, :P), (:kpp, :iceFrac), (:kpp, :wind),
                             (:kpp, :stressZ), (:kpp, :stressM))

_haspath(x, p::Tuple{}) = x !== nothing
_haspath(x, p::Tuple) = x isa NamedTuple && haskey(x, p[1]) && _haspath(x[p[1]], Base.tail(p))
_getpath(x, p::Tuple) = foldl((y, k) -> y[k], p; init=x)

"""
    layered_static_paths(L::OmegaLayered) -> Tuple

Paths (tuples of field names below `L.a`) of the static mesh-derived arrays
(class (c)) present in `L`: layer ranges, edge weights, bottom depth, vertical
coordinate weights, and the stepper constants.
"""
layered_static_paths(L::OmegaLayered) = filter(p -> _haspath(L.a, p), LAYERED_STATIC_PATHS)

"""
    layered_param_paths(L::OmegaLayered) -> Tuple

Paths below `L.a` of the parameters and forcing fields (class (b)) present in
`L`; see [`layered_params`](@ref).
"""
layered_param_paths(L::OmegaLayered) = filter(p -> _haspath(L.a, p), LAYERED_PARAM_PATHS)

_pathkey(p) = Symbol(join(p, "_"))

"""
    layered_params(L::OmegaLayered) -> NamedTuple

The parameter and forcing arrays of the multilayer state (class (b)), keyed
by their path below `L.a` joined with `_` (e.g. `vmixParams`, `kpp_P`,
`meshScaling_del2`), plus `eos_coeffs` for a linear EOS. Applied to the shadow
`d_model.physics.layered` after [`ocn_run_loop_checkpointed!`](@ref) it gives
the gradient with respect to each parameter; in forward mode, seed a tangent
by setting an entry of it.
"""
function layered_params(L::OmegaLayered)
    ps = layered_param_paths(L)
    nt = NamedTuple{map(_pathkey, ps)}(map(p -> _getpath(L.a, p), ps))
    L.eos isa OmegaEos.LinearEos && (nt = merge(nt, (eos_coeffs=L.eos.coeffs,)))
    return nt
end

# Carry-over state (class (a)). The first stage of every stepper uses the
# auxiliary state that prepareNextStep (AuxiliaryState::computeAll and
# updateKPPFields) computed at the end of the previous step, so the carry-over
# state is that auxiliary state, the KPP mixing coefficients, the split-explicit
# barotropic pressure anomaly (`btrPANext`, copied to `btrPACur` at the start of
# a step) and the RK4 provisional state (its inactive layers are never written
# and are read as zeros). The scramble test of test/enzyme/test_Enzyme_checkpointed.jl
# found, per configuration, a subset of this list to be read before being
# overwritten (the union over the tested configurations is marked `*`); the
# rest of the auxiliary state is kept as well, so that configurations not yet
# tested cannot silently lose carry-over state.
const LAYERED_CARRY_PATHS = (
    # computeMomVertAux
    (:pInt,), (:pMid,), (:zInt,), (:zMid,), (:sshCell,), (:sv,), (:svDCt,), (:svDSa,),   # *pInt pMid zInt sv svDCt svDSa
    (:svDP,), (:bvf,), (:dmsv,), (:target,), (:mlIdx,), (:mlDepth,),                      # *dmsv
    # kinetic energy, edge thicknesses, vorticity/divergence/Laplacian, vertical velocities
    (:keCell,), (:meanHEdge,), (:fluxHEdge,), (:wMom,), (:wTr,), (:transVel,), (:provH,), # all *
    (:horz, :relVortV), (:horz, :normRelVortV), (:horz, :normPlanetVortV),                 # *relVortV
    (:horz, :normRelVortE), (:horz, :normPlanetVortE), (:horz, :velDivCell),               # all *
    (:horz, :del2Edge), (:horz, :del2DivCell), (:horz, :del2RelVortV),                     # *del2DivCell del2RelVortV
    # submesoscale eddy velocity
    (:gbI,), (:eddyVel,),
    # split-explicit barotropic pressure anomaly
    (:btrPANext,),                                                                          # *
    # KPP (updateKPPFields)
    (:kpp, :osbl), (:kpp, :osblIdx), (:kpp, :diff), (:kpp, :visc), (:kpp, :nonLocal),      # *osblIdx diff visc nonLocal
    # RungeKutta4 provisional state
    (:provis, :h), (:provis, :u), (:provis, :tr))                                          # *u

"""
    layered_carry_paths(L::OmegaLayered) -> Tuple

Paths below `L.a` of the carry-over state (class (a)) present in `L`: the
arrays a step may read before it overwrites them, so a checkpoint must hold
them besides `Prog` and `simTime` (see the comment on `LAYERED_CARRY_PATHS`).
"""
layered_carry_paths(L::OmegaLayered) = filter(p -> _haspath(L.a, p), LAYERED_CARRY_PATHS)

_setpath(nt::NamedTuple, p::Tuple{Symbol}, v) = merge(nt, NamedTuple{(p[1],)}((v,)))
_setpath(nt::NamedTuple, p::Tuple, v) =
    merge(nt, NamedTuple{(p[1],)}((_setpath(nt[p[1]], Base.tail(p), v),)))

"""
    layered_carry(L::OmegaLayered) -> NamedTuple

The carry-over arrays of [`layered_carry_paths`](@ref), keyed by their path
joined with `_`.
"""
function layered_carry(L::OmegaLayered)
    ps = layered_carry_paths(L)
    return NamedTuple{map(_pathkey, ps)}(map(p -> _getpath(L.a, p), ps))
end

"""
    layered_checkpoint_copy(L::OmegaLayered) -> OmegaLayered

`L` with fresh copies of its carry-over arrays and every other array shared.
"""
function layered_checkpoint_copy(L::OmegaLayered{O, A, E}) where {O, A, E}
    a = L.a
    for p in layered_carry_paths(L)
        a = _setpath(a, p, copy(_getpath(a, p)))
    end
    return OmegaLayered{O, A, E}(a, L.eos)
end

_checkpoint_physics(ph::NamedTuple) =
    haskey(ph, :layered) ? merge(ph, (layered=layered_checkpoint_copy(ph.layered),)) : ph

"""
    ocn_checkpoint_copy(model::OceanModel) -> OceanModel

The state a checkpoint of `model` must hold: a copy of `Prog`, `simTime` and, for
the Omega multilayer model, the carry-over arrays of [`layered_carry_paths`](@ref),
with the mesh, `Diag`, `Tend`, `dt`, `viscDel2`, the parameters and the scratch
arrays shared with `model`. A shallow-water model copies `Diag` and `Tend` as
well (its RK4 step reads `Diag.layerThicknessEdge` of the previous step; both
are small). Advancing the copy gives bitwise the same states as
advancing `model` from the same point (the scramble test in
test/enzyme/test_Enzyme_checkpointed.jl), while the scratch arrays of `model`
are overwritten. [`ocn_run_loop_checkpointed!`](@ref) stores these copies
(`snapshot = :state`) instead of deep copies of the whole model.
"""
function ocn_checkpoint_copy(m::OceanModel{TS}) where {TS}
    layered = haskey(m.physics, :layered)
    return OceanModel(TS, deepcopy(m.Prog), layered ? m.Diag : deepcopy(m.Diag),
                      layered ? m.Tend : deepcopy(m.Tend), m.Mesh, m.dt; viscDel2=m.viscDel2,
                      simTime=m.simTime === nothing ? nothing : copy(m.simTime),
                      physics=_checkpoint_physics(m.physics))
end

# ===========================================================================
# Shallow-water models from an Omega/Polaris configuration, and their controls
# ===========================================================================

"""
    ocn_build_model(config_fp; backend=KA.CPU(), viscDel2=nothing) -> (model, Setup)

An [`OceanModel`](@ref) for the configuration file `config_fp` (an Omega
`omega.yml` or an MPAS-style yaml), set up as the driver
(`src/driver/mpas_ocean.jl`) sets up a cold start: `ocn_init`, the time
integrator and the physics of the configuration, the multilayer initialisation
(`layered_init!`) or the split-explicit initialisation (`split_explicit_init!`),
and `simTime = 0`. Stepping `model` with [`ocn_step!`](@ref) gives the driver's
states. `viscDel2` is passed to the model (default: the mesh viscosity). The
input files are read relative to the current directory, as in the driver.
"""
function ocn_build_model(config_fp::AbstractString; backend=KernelAbstractions.CPU(),
                         viscDel2=nothing)
    Setup, Diag, Tend, Prog = ocn_init(config_fp; backend=backend)
    dt_seconds = Dates.value(Dates.Millisecond(Setup.timeManager.timeStep)) / 1000
    dt = KernelAbstractions.zeros(backend, Float64, 1)
    copyto!(dt, [dt_seconds])
    integrator = integrator_from_config(Setup.config, dt_seconds)
    physics = ocn_physics(Setup.config, Setup.mesh)
    layered = get(physics, :layered, nothing)
    if layered !== nothing
        layered_init!(layered, Prog, Setup.mesh, dt)
    elseif integrator <: SplitExplicitRK2
        split_explicit_init!(Prog, Setup.mesh)
    end
    simTime = KernelAbstractions.zeros(backend, Float64, 1)
    model = OceanModel(integrator, Prog, Diag, Tend, Setup.mesh, dt; viscDel2=viscDel2,
                       simTime=simTime, physics=physics)
    return model, Setup
end

const _NV = NormalVelocity
const _LT = LayerThickness

"""
    ocn_expose_controls(model::OceanModel; viscDel2=true, viscDel4=true,
                        windStress=true, manufactured=true) -> OceanModel

`model` (shallow-water path) with its mesh parameters replaced by separate
copies, so that reverse mode ([`ocn_run_loop_checkpointed!`](@ref)) accumulates
their gradients into the shadow's copies (the mesh itself is inactive). The
values are the same, so the forward run is bitwise unchanged. Exposed when
the term is used by the configuration:
- `viscDel2`: the Laplacian viscosity (`model.viscDel2`, a copy of
  `Edges.momentumDel2`; read as `viscDel2[1]`), also when the del2 term is off
  (ν₂ = 0: the gradient is the sensitivity to adding viscosity);
- `viscDel4`: `[ν₄, DivFactor]` (`Edges.momentumDel4`) when `Del4` is in `mixing`;
- `windStress`: `Forcing.windStressEdge` when `WindForcing` is in `forcings`;
- `manufactured`: the manufactured-solution constants `Forcing.manufactured`
  (`[H0, η0, kx, ky, ω, g, ν₂, ν₄]`, see `manufactured_params`) when the
  manufactured forcing is on.
The copies sit in `physics.controls`; [`ocn_controls`](@ref) returns them (of a
model, or of its shadow after an adjoint run: the gradients).
"""
function ocn_expose_controls(m::OceanModel{TS}; viscDel2::Bool=true, viscDel4::Bool=true,
                             windStress::Bool=true, manufactured::Bool=true) where {TS}
    ph = m.physics
    haskey(ph, :layered) && throw(ArgumentError(
        "ocn_expose_controls is for the shallow-water path; the multilayer parameters " *
        "are differentiable already (layered_params)"))
    E = m.Mesh.HorzMesh.Edges; F = m.Mesh.Forcing
    c = haskey(ph, :controls) ? ph.controls : (;)
    mixing = get(ph, :mixing, (_NV.Del2,))
    forcings = get(ph, :forcings, (_NV.WindForcing,))
    tforcings = get(ph, :thicknessForcings, ())
    viscDel4 && any(t -> t === _NV.Del4, mixing) && !haskey(c, :viscDel4) &&
        (c = merge(c, (viscDel4=copy(E.momentumDel4),)))
    windStress && any(t -> t === _NV.WindForcing, forcings) && !haskey(c, :windStress) &&
        (c = merge(c, (windStress=copy(F.windStressEdge),)))
    manufactured && !haskey(c, :manufactured) &&
        (any(t -> t === _NV.ManufacturedSolutionForcing, forcings) ||
         any(t -> t === _LT.ManufacturedThicknessForcing, tforcings)) &&
        (c = merge(c, (manufactured=copy(F.manufactured),)))
    ν2 = (viscDel2 && m.viscDel2 === nothing) ? copy(E.momentumDel2) : m.viscDel2
    ph2 = isempty(c) ? ph : merge(ph, (controls=c,))
    return OceanModel(TS, m.Prog, m.Diag, m.Tend, m.Mesh, m.dt; viscDel2=ν2,
                      simTime=m.simTime, physics=ph2)
end

"""
    ocn_controls(model::OceanModel) -> NamedTuple

The parameter controls of a shallow-water model exposed by
[`ocn_expose_controls`](@ref): `viscDel2` (if the model carries one) and the
arrays of `physics.controls`. Applied to the shadow after
[`ocn_run_loop_checkpointed!`](@ref), the gradients.
"""
function ocn_controls(m::OceanModel)
    c = get(m.physics, :controls, (;))
    return m.viscDel2 === nothing ? c : merge((viscDel2=m.viscDel2,), c)
end
