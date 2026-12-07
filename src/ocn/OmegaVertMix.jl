"""
    OmegaVertMix

Vertical mixing ported from Omega `components/omega/src/ocn/VertMix.{h,cpp}`
(plus `BottomDragOnEdge` from TendencyTerms.h and `TangentialReconOnEdge` from
HorzOperators.h).

Coefficients (`compute_vert_mix!`, VertMix::computeVertMix), on cell
interfaces `(N+1, nCells)`, interface `k` = top of layer `k`:
1. background: `VertDiff = BackDiff`, `VertVisc = BackVisc` on `kmin:kmax+1`;
2. shear (LMD94, if enabled): gradient Richardson number on interior
   interfaces (`grad_richardson_kernel!`, GradRichardsonNum), 1-2-1 smoothed
   `RiSmoothLoops` times (OneTwoOneFilter), then
   `nu = BaseShearValue * (1 - (Ri/RiCrit)^2)^Exponent` for `0 < Ri < RiCrit`,
   `BaseShearValue` for `Ri <= 0`, `0` otherwise, added to both coefficients;
3. convective (if enabled): `+ ConvDiff` where `N^2 < TriggerBVF`;
4. top and bottom interfaces set to 0.
KPP is not ported (Omega's KPP merge step is skipped, as when KPP is off).

Implicit solves (VertMix::applyVelVertMixImplicit / applyTracerVertMixImplicit),
diffusion form solved with `TriDiagSolvers.thomas_diffusion_column!`:

    -G_{k-1} Y_{k-1} + (G_{k-1} + G_k + H_k) Y_k - G_k Y_{k+1} = X_k
    G_k = dt * nu_{k+1/2} / (RhoSw * SpecVol_{k+1/2}) / h~_{k+1/2}
    H_k = h~_k (* (1 + dt*Rayleigh)) (+ dt*Cd*|u|/(RhoSw*SpecVol) at the bottom)
    X_k = h~_k * phi_k

where `nu_{k+1/2}` is the coefficient at interface `k+1`, `SpecVol_{k+1/2}`
the thickness-weighted two-point interpolation and `h~_{k+1/2}` the mean
pseudo-thickness. Implicit bottom drag uses `|u| = sqrt(KE_c0 + KE_c1)` of the
bottom layer (the cell kinetic energy *before* mixing, as Omega refreshes it).

Parameters are passed as one device vector (AD-friendly, never a bare Float64):

    vmix_params = [BackDiff, BackVisc, ConvDiff, ConvTriggerBVF,
                   BaseShearValue, RiCrit, ShearExponent, RiInitValue]

`default_vmix_params()` returns Omega's Default.yml values. Switches are `Val`s.

Non-smooth operations (documented for AD; derivatives are those of the active
branch, i.e. piecewise):
- convective switch `N^2 < TriggerBVF` (step in the coefficient);
- shear branches on `Ri <= 0`, `0 < Ri < RiCrit`, `Ri >= RiCrit` (the
  coefficient is continuous everywhere; C1 at `Ri = 0` and, for
  Exponent > 1, at `RiCrit`);
- `max(0, N^2_edge)` in the edge Richardson number;
- `sqrt(KE_c0 + KE_c1)` in implicit bottom drag (singular derivative at rest).
"""
module OmegaVertMix

using KernelAbstractions
const KA = KernelAbstractions
using ..OmegaConstants
using ..TriDiagSolvers: thomas_diffusion_column!

export default_vmix_params, VertMixWorkspace, compute_tangential_velocity!,
       compute_grad_richardson!, smooth_121!, compute_vert_mix!,
       vel_vert_mix_implicit!, tracer_vert_mix_implicit!, explicit_bottom_drag!

const NTHREADS = 64

"""
    default_vmix_params(; BackDiff=1e-5, BackVisc=1e-4, ConvDiff=1.0, TriggerBVF=0.0,
                        BaseShearValue=0.005, RiCrit=0.7, Exponent=3.0, RiInitValue=100.0)

Omega `Default.yml` `VertMix` values, as a host vector (adapt to the device).
"""
default_vmix_params(; BackDiff=1.0e-5, BackVisc=1.0e-4, ConvDiff=1.0, TriggerBVF=0.0,
                    BaseShearValue=0.005, RiCrit=0.7, Exponent=3.0, RiInitValue=100.0) =
    [BackDiff, BackVisc, ConvDiff, TriggerBVF, BaseShearValue, RiCrit, Exponent, RiInitValue]

"""
    VertMixWorkspace(backend, N, nCells, nEdges; nTracers=0)

Scratch arrays: `RiTmp (N+1,nCells)` for the 1-2-1 filter ping-pong and
`G,H,X,Hw,Xw` tridiagonal workspaces for edges `(N,nEdges)` and cells
`(N,nCells,max(nTracers,1))`.
"""
function VertMixWorkspace(backend, N, nCells, nEdges; nTracers=0, T=Float64)
    z(d...) = KA.zeros(backend, T, d...)
    nT = max(nTracers, 1)
    return (RiTmp=z(N + 1, nCells), RiTmp2=z(N + 1, nCells),
            eG=z(N, nEdges), eH=z(N, nEdges), eX=z(N, nEdges), eHw=z(N, nEdges),
            eXw=z(N, nEdges), eY=z(N, nEdges),
            cG=z(N, nCells, nT), cH=z(N, nCells, nT), cX=z(N, nCells, nT),
            cHw=z(N, nCells, nT), cXw=z(N, nCells, nT), cY=z(N, nCells, nT))
end

# ---------------------------------------------------------------------------
# Tangential velocity (TangentialReconOnEdge)
# ---------------------------------------------------------------------------
@kernel function tangential_kernel!(Vt, @Const(U), @Const(nEdgesOnEdge), @Const(edgesOnEdge),
                                    @Const(weightsOnEdge), ::Val{N}, ::Val{ME}) where {N, ME}
    iEdge = @index(Global, Linear)
    @inbounds for k in 1:N
        acc = zero(eltype(Vt))
        for j in 1:ME
            if j <= nEdgesOnEdge[iEdge]
                jEdge = edgesOnEdge[j, iEdge]
                if jEdge != 0
                    acc += weightsOnEdge[j, iEdge] * U[k, jEdge]
                end
            end
        end
        Vt[k, iEdge] = acc
    end
end

"`Vt[k,e] = sum_j weightsOnEdge[j,e] * U[k, edgesOnEdge[j,e]]` (TRiSK tangential velocity)."
function compute_tangential_velocity!(Vt, U, nEdgesOnEdge, edgesOnEdge, weightsOnEdge;
                                      nthreads=NTHREADS)
    backend = KA.get_backend(Vt)
    N, nEdges = size(Vt)
    tangential_kernel!(backend, nthreads)(Vt, U, nEdgesOnEdge, edgesOnEdge, weightsOnEdge,
                                          Val(N), Val(size(edgesOnEdge, 1)); ndrange=nEdges)
    return Vt
end

# ---------------------------------------------------------------------------
# Gradient Richardson number (GradRichardsonNum)
# ---------------------------------------------------------------------------
@kernel function grad_richardson_kernel!(Ri, @Const(U), @Const(Vt), @Const(BVF),
                                         @Const(GeomZMid), @Const(nEdgesOnCell),
                                         @Const(edgesOnCell), @Const(cellsOnCell),
                                         @Const(dcEdge), @Const(dvEdge),
                                         @Const(maxLayerEdgeTop), @Const(minLayerCell),
                                         @Const(maxLayerCell), @Const(params),
                                         ::Val{N}, ::Val{ME}) where {N, ME}
    iCell = @index(Global, Linear)
    @inbounds begin
        kmin = minLayerCell[iCell]
        kmax = maxLayerCell[iCell]
        RiInit = params[8]
        for k in 1:N+1
            if k >= kmin && k <= kmax + 1
                Ri[k, iCell] = RiInit
            end
        end
        for k in 2:N
            if k >= kmin + 1 && k <= kmax
                norm = 1.0e-12
                acc = RiInit
                for j in 1:ME
                    if j <= nEdgesOnCell[iCell]
                        jEdge = edgesOnCell[j, iCell]
                        jCell = cellsOnCell[j, iCell]
                        # Omega skips edges whose layer k is inactive
                        if jEdge != 0 && jCell != 0 && k <= maxLayerEdgeTop[jEdge]
                            dU = U[k-1, jEdge] - U[k, jEdge]
                            dV = Vt[k-1, jEdge] - Vt[k, jEdge]
                            dz = 0.5 * (GeomZMid[k-1, iCell] + GeomZMid[k-1, jCell] -
                                        (GeomZMid[k, iCell] + GeomZMid[k, jCell]))
                            shear2 = (dU * dU + dV * dV) / (dz * dz)
                            riEdge = max(0.0, 0.5 * (BVF[k, iCell] + BVF[k, jCell])) /
                                     (shear2 + 1.0e-12)
                            w = 0.25 * dcEdge[jEdge] * dvEdge[jEdge]
                            norm += w
                            acc += w * riEdge
                        end
                    end
                end
                Ri[k, iCell] = acc / norm
            end
        end
        if kmax >= kmin + 1
            Ri[kmin, iCell]   = Ri[kmin+1, iCell]
            Ri[kmax+1, iCell] = Ri[kmax, iCell]
        end
    end
end

"""
    compute_grad_richardson!(Ri, U, Vt, BVF, GeomZMid, nEdgesOnCell, edgesOnCell,
                             cellsOnCell, dcEdge, dvEdge, maxLayerEdgeTop,
                             minLayerCell, maxLayerCell, params)

GradRichardsonNum (+ the boundary copies of VertMix::computeVertMix). Note
Omega seeds the area-weighted sum with `RiInitValue` (weight 0) and the norm
with `1e-12`; this is reproduced exactly.
"""
function compute_grad_richardson!(Ri, U, Vt, BVF, GeomZMid, nEdgesOnCell, edgesOnCell,
                                  cellsOnCell, dcEdge, dvEdge, maxLayerEdgeTop,
                                  minLayerCell, maxLayerCell, params; nthreads=NTHREADS)
    backend = KA.get_backend(Ri)
    N, nCells = size(GeomZMid)
    grad_richardson_kernel!(backend, nthreads)(Ri, U, Vt, BVF, GeomZMid, nEdgesOnCell,
                                               edgesOnCell, cellsOnCell, dcEdge, dvEdge,
                                               maxLayerEdgeTop, minLayerCell, maxLayerCell,
                                               params, Val(N), Val(size(edgesOnCell, 1));
                                               ndrange=nCells)
    return Ri
end

# ---------------------------------------------------------------------------
# 1-2-1 filter (OneTwoOneFilter)
# ---------------------------------------------------------------------------
@kernel function smooth_121_kernel!(Out, A, B, @Const(In), @Const(minLayerCell),
                                    @Const(maxLayerCell), ::Val{N}, ::Val{NL}) where {N, NL}
    iCell = @index(Global, Linear)
    @inbounds begin
        kmin = minLayerCell[iCell]
        kmax = maxLayerCell[iCell]
        for k in 1:N+1
            if k >= kmin && k <= kmax + 1
                A[k, iCell] = In[k, iCell]
            end
        end
        cur = A
        nxt = B
        for _ in 1:NL
            for k in 2:N
                if k >= kmin + 1 && k <= kmax
                    nxt[k, iCell] = (cur[k-1, iCell] + 2.0 * cur[k, iCell] + cur[k+1, iCell]) / 4.0
                end
            end
            nxt[kmin, iCell]   = cur[kmin, iCell]
            nxt[kmax+1, iCell] = cur[kmax+1, iCell]
            cur, nxt = nxt, cur
        end
        for k in 1:N+1
            if k >= kmin && k <= kmax + 1
                Out[k, iCell] = cur[k, iCell]
            end
        end
    end
end

"OneTwoOneFilter: `nloops` passes of `(x[k-1] + 2x[k] + x[k+1])/4` on interior interfaces."
function smooth_121!(Out, In, work, minLayerCell, maxLayerCell, nloops::Int; nthreads=NTHREADS)
    backend = KA.get_backend(Out)
    NP1, nCells = size(Out)
    smooth_121_kernel!(backend, nthreads)(Out, work.RiTmp, work.RiTmp2, In, minLayerCell,
                                          maxLayerCell, Val(NP1 - 1), Val(nloops);
                                          ndrange=nCells)
    return Out
end

# ---------------------------------------------------------------------------
# Coefficients (VertMix::computeVertMix)
# ---------------------------------------------------------------------------
@inline function shear_coeff(ri, base, ricrit, ex)
    if ri <= 0.0
        return base
    elseif ri < ricrit
        r = ri / ricrit
        return (1.0 - r * r)^ex * base
    else
        return zero(ri)
    end
end

@kernel function vert_mix_coeff_kernel!(VertDiff, VertVisc, @Const(RiSmoothed), @Const(BVF),
                                        @Const(minLayerCell), @Const(maxLayerCell),
                                        @Const(params), ::Val{N}, ::Val{Shear},
                                        ::Val{Conv}) where {N, Shear, Conv}
    iCell = @index(Global, Linear)
    @inbounds begin
        kmin = minLayerCell[iCell]
        kmax = maxLayerCell[iCell]
        backDiff = params[1]; backVisc = params[2]
        convDiff = params[3]; trigger = params[4]
        base = params[5]; ricrit = params[6]; ex = params[7]
        for k in 1:N+1
            if k >= kmin && k <= kmax + 1
                d = backDiff
                v = backVisc
                if k >= kmin + 1 && k <= kmax          # interior interfaces
                    if Shear
                        s = shear_coeff(RiSmoothed[k, iCell], base, ricrit, ex)
                        d += s
                        v += s
                    end
                    if Conv
                        if BVF[k, iCell] < trigger
                            d += convDiff
                            v += convDiff
                        end
                    end
                end
                if k == kmin || k == kmax + 1
                    d = zero(d)
                    v = zero(v)
                end
                VertDiff[k, iCell] = d
                VertVisc[k, iCell] = v
            end
        end
    end
end

"""
    compute_vert_mix!(VertDiff, VertVisc, Ri, RiSmoothed, work, U, Vt, BVF, GeomZMid,
                      mesh_arrays, minLayerCell, maxLayerCell, maxLayerEdgeTop, params;
                      shear=true, convective=true, ri_smooth_loops=2)

VertMix::computeVertMix. `mesh_arrays = (nEdgesOnCell, edgesOnCell, cellsOnCell,
dcEdge, dvEdge)`. `Ri`/`RiSmoothed` are only written when `shear=true` (Omega
resets them to `RiInitValue` otherwise; here they are left to the caller).
"""
function compute_vert_mix!(VertDiff, VertVisc, Ri, RiSmoothed, work, U, Vt, BVF, GeomZMid,
                           mesh_arrays, minLayerCell, maxLayerCell, maxLayerEdgeTop, params;
                           shear::Bool=true, convective::Bool=true, ri_smooth_loops::Int=2,
                           nthreads=NTHREADS)
    backend = KA.get_backend(VertDiff)
    N, nCells = size(GeomZMid)
    nEdgesOnCell, edgesOnCell, cellsOnCell, dcEdge, dvEdge = mesh_arrays
    if shear
        compute_grad_richardson!(Ri, U, Vt, BVF, GeomZMid, nEdgesOnCell, edgesOnCell,
                                 cellsOnCell, dcEdge, dvEdge, maxLayerEdgeTop, minLayerCell,
                                 maxLayerCell, params; nthreads)
        smooth_121!(RiSmoothed, Ri, work, minLayerCell, maxLayerCell, ri_smooth_loops;
                    nthreads)
    end
    vert_mix_coeff_kernel!(backend, nthreads)(VertDiff, VertVisc, RiSmoothed, BVF,
                                              minLayerCell, maxLayerCell, params, Val(N),
                                              Val(shear), Val(convective); ndrange=nCells)
    return nothing
end

# ---------------------------------------------------------------------------
# Implicit velocity mixing (VelVertMixSetupOnEdge + TriDiagDiffSolver)
# ---------------------------------------------------------------------------
@kernel function vel_vmix_kernel!(Unew, G, H, X, Hw, Xw, Y, @Const(U), @Const(SpecVol),
                                  @Const(KECell), @Const(PseudoThick), @Const(VertVisc),
                                  @Const(cellsOnEdge), @Const(minLayerEdgeBot),
                                  @Const(maxLayerEdgeTop), @Const(dt), @Const(dragParams),
                                  n::Val{N}, ::Val{Drag}, ::Val{Rayleigh}) where {N, Drag, Rayleigh}
    iEdge = @index(Global, Linear)
    @inbounds begin
        kmin = minLayerEdgeBot[iEdge]
        kmax = maxLayerEdgeTop[iEdge]
        c0 = cellsOnEdge[1, iEdge]
        c1 = cellsOnEdge[2, iEdge]
        DT = dt[1]
        Cd = dragParams[1]
        Ray = dragParams[2]
        for k in 1:N
            g = 0.0
            h = 1.0
            x = 0.0
            if k >= kmin && k <= kmax
                hk = 0.5 * (PseudoThick[k, c0] + PseudoThick[k, c1])
                h = hk
                if Rayleigh
                    h += DT * Ray * hk
                end
                x = hk * U[k, iEdge]
                if Drag
                    if k == kmax
                        svk = 0.5 * (SpecVol[k, c0] + SpecVol[k, c1])
                        vel = sqrt(KECell[k, c0] + KECell[k, c1])
                        h += DT * Cd * vel / (RhoSw * svk)
                    end
                end
                if k < kmax
                    hkp1 = 0.5 * (PseudoThick[k+1, c0] + PseudoThick[k+1, c1])
                    hbot = 0.5 * (hk + hkp1)
                    svbot = (0.5 * (SpecVol[k, c0] + SpecVol[k, c1]) * hkp1 +
                             0.5 * (SpecVol[k+1, c0] + SpecVol[k+1, c1]) * hk) / (hk + hkp1)
                    viscAlpha = 0.5 * (VertVisc[k+1, c0] + VertVisc[k+1, c1]) / (RhoSw * svbot)
                    g = DT * viscAlpha / hbot
                end
            end
            G[k, iEdge] = g
            H[k, iEdge] = h
            X[k, iEdge] = x
        end
        thomas_diffusion_column!(Y, Hw, Xw, G, H, X, iEdge, n)
        for k in 1:N
            Unew[k, iEdge] = (k >= kmin && k <= kmax) ? Y[k, iEdge] : U[k, iEdge]
        end
    end
end

"""
    vel_vert_mix_implicit!(Unew, U, work, SpecVol, KECell, PseudoThick, VertVisc,
                           cellsOnEdge, minLayerEdgeBot, maxLayerEdgeTop, dt, dragParams;
                           bottom_drag=false, rayleigh=false)

VertMix::applyVelVertMixImplicit for every edge: one implicit step of
`d(h~ u)/dt = d/dz~(nu/(RhoSw alpha) du/dz~)` with optional implicit bottom
drag and Rayleigh damping. `dt` is a 1-element device array,
`dragParams = [BottomDragCoeff, RayleighDampingCoeff]`. `Unew` must not alias
`U`. Inactive layers are copied through unchanged.
"""
function vel_vert_mix_implicit!(Unew, U, work, SpecVol, KECell, PseudoThick, VertVisc,
                                cellsOnEdge, minLayerEdgeBot, maxLayerEdgeTop, dt, dragParams;
                                bottom_drag::Bool=false, rayleigh::Bool=false,
                                nthreads=NTHREADS)
    backend = KA.get_backend(Unew)
    N, nEdges = size(U)
    vel_vmix_kernel!(backend, nthreads)(Unew, work.eG, work.eH, work.eX, work.eHw, work.eXw,
                                        work.eY, U, SpecVol, KECell, PseudoThick, VertVisc,
                                        cellsOnEdge, minLayerEdgeBot, maxLayerEdgeTop, dt,
                                        dragParams, Val(N), Val(bottom_drag), Val(rayleigh);
                                        ndrange=nEdges)
    return Unew
end

# ---------------------------------------------------------------------------
# Implicit tracer mixing (TracerVertMixSetupOnCell + TriDiagDiffSolver)
# tracers are (nTracers, N, nCells) as in PrognosticVars
# ---------------------------------------------------------------------------
@kernel function tracer_vmix_kernel!(TrNew, G, H, X, Hw, Xw, Y, @Const(Tr), @Const(SpecVol),
                                     @Const(PseudoThick), @Const(VertDiff),
                                     @Const(minLayerCell), @Const(maxLayerCell), @Const(dt),
                                     n::Val{N}) where {N}
    iCell, l = @index(Global, NTuple)
    @inbounds begin
        kmin = minLayerCell[iCell]
        kmax = maxLayerCell[iCell]
        DT = dt[1]
        Gl = view(G, :, :, l); Hl = view(H, :, :, l); Xl = view(X, :, :, l)
        Hwl = view(Hw, :, :, l); Xwl = view(Xw, :, :, l); Yl = view(Y, :, :, l)
        for k in 1:N
            g = 0.0
            h = 1.0
            x = 0.0
            if k >= kmin && k <= kmax
                hk = PseudoThick[k, iCell]
                h = hk
                x = hk * Tr[l, k, iCell]
                if k < kmax
                    hkp1 = PseudoThick[k+1, iCell]
                    hbot = 0.5 * (hk + hkp1)
                    svbot = (SpecVol[k, iCell] * hkp1 + SpecVol[k+1, iCell] * hk) / (hk + hkp1)
                    diffAlpha = VertDiff[k+1, iCell] / (RhoSw * svbot)
                    g = DT * diffAlpha / hbot
                end
            end
            Gl[k, iCell] = g
            Hl[k, iCell] = h
            Xl[k, iCell] = x
        end
        thomas_diffusion_column!(Yl, Hwl, Xwl, Gl, Hl, Xl, iCell, n)
        for k in 1:N
            TrNew[l, k, iCell] = (k >= kmin && k <= kmax) ? Yl[k, iCell] : Tr[l, k, iCell]
        end
    end
end

"""
    tracer_vert_mix_implicit!(TrNew, Tr, work, SpecVol, PseudoThick, VertDiff,
                              minLayerCell, maxLayerCell, dt)

VertMix::applyTracerVertMixImplicit for all tracers `Tr (nTracers, N, nCells)`
(zero-flux top and bottom). `TrNew` must not alias `Tr`.
"""
function tracer_vert_mix_implicit!(TrNew, Tr, work, SpecVol, PseudoThick, VertDiff,
                                   minLayerCell, maxLayerCell, dt; nthreads=NTHREADS)
    backend = KA.get_backend(TrNew)
    nT, N, nCells = size(Tr)
    size(work.cG, 3) >= nT || error("VertMixWorkspace built for fewer tracers")
    tracer_vmix_kernel!(backend, nthreads)(TrNew, work.cG, work.cH, work.cX, work.cHw,
                                           work.cXw, work.cY, Tr, SpecVol, PseudoThick,
                                           VertDiff, minLayerCell, maxLayerCell, dt, Val(N);
                                           ndrange=(nCells, nT))
    return TrNew
end

# ---------------------------------------------------------------------------
# Explicit bottom drag (TendencyTerms.h BottomDragOnEdge)
# ---------------------------------------------------------------------------
@kernel function explicit_bottom_drag_kernel!(Tend, @Const(U), @Const(KECell),
                                              @Const(PseudoThickEdge), @Const(cellsOnEdge),
                                              @Const(minLayerEdgeBot), @Const(maxLayerEdgeTop),
                                              @Const(coeff))
    iEdge = @index(Global, Linear)
    @inbounds begin
        kbot = maxLayerEdgeTop[iEdge]
        if kbot >= 1 && kbot >= minLayerEdgeBot[iEdge]
            c0 = cellsOnEdge[1, iEdge]
            c1 = cellsOnEdge[2, iEdge]
            vel = sqrt(KECell[kbot, c0] + KECell[kbot, c1])
            Tend[kbot, iEdge] -= coeff[1] * vel * (1.0 / PseudoThickEdge[kbot, iEdge]) *
                                 U[kbot, iEdge]
        end
    end
end

"""
    explicit_bottom_drag!(Tend, U, KECell, PseudoThickEdge, cellsOnEdge,
                          minLayerEdgeBot, maxLayerEdgeTop, coeff)

`Tend[kbot] -= Cd |u| u / h~_edge` in the bottom active edge layer
(`coeff` = `[BottomDragCoeff]`).
"""
function explicit_bottom_drag!(Tend, U, KECell, PseudoThickEdge, cellsOnEdge,
                               minLayerEdgeBot, maxLayerEdgeTop, coeff; nthreads=NTHREADS)
    backend = KA.get_backend(Tend)
    explicit_bottom_drag_kernel!(backend, nthreads)(Tend, U, KECell, PseudoThickEdge,
                                                    cellsOnEdge, minLayerEdgeBot,
                                                    maxLayerEdgeTop, coeff;
                                                    ndrange=size(Tend, 2))
    return Tend
end

end # module OmegaVertMix
