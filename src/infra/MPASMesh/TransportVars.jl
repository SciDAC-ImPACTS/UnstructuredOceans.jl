# Mesh quantities needed only for tracer transport: the high-order horizontal
# advection stencils and coefficients (Omega `TracerHorzAdvOnCell::init`, which
# runs `SecondDerivativeOnCell` and `MasksAndCoefficients` from HorzOperators.h),
# the vertical-coordinate movement weights (Omega `VertCoord`), and the edge
# geometry used by the prescribed-velocity modes (Omega
# `TimeStepper::prescribeVelocity`). Everything is computed once on the host and
# then moved to the model backend; none of it is differentiated.

# Omega GlobalConstants: REarth = pcd::mean_radius = (2a + b)/3 with the GRS80
# semi-axes of share/util_cxx/pcd_const.h (a = 6378137 m, b = 6356752.3141 m),
# i.e. 6371008.771366667 m. Use the same expression, not a rounded literal: the
# spherical SecondDerivativeOnCell divides the cell/vertex coordinates by this
# radius and its 6x6 least-squares normal matrix has cond ~1e19-1e23 on 60-480 km
# meshes, so a 5e-12 relative change of the radius moves the advection
# coefficients by up to 3e-4 and the transported tracers by ~1e-6.
const OMEGA_REARTH = (2.0 * 6378137.0 + 6356752.3141) / 3.0

"""
    TransportVars

Tracer-transport mesh data (all arrays on the model backend):

- `nAdvCellsForEdge` (`nEdges`), `advCellsForEdge` (`maxAdv × nEdges`) — the
  cells in the high-order flux stencil of each edge (the two cells of the edge and
  their neighbours, sorted by cell index as Omega sorts by global cell ID);
- `advCoefs`, `advCoefs3rd` (`maxAdv × nEdges`) — Skamarock & Gassmann (2011)
  flux coefficients, already multiplied by `dvEdge` (Omega `AdvCoefs`,
  `AdvCoefs3rd`);
- `advMaskHighOrder` (`nVertLevels × nEdges`, 0/1) — 0 where the flux must stay
  2nd order (cells next to a boundary);
- `coef3rd` — `[Coef3rdOrder]` for the horizontal flux (0 for 2nd and 4th order);
- `vertCoef3rd` — `[Coef3rdOrder]` for the 3rd-order vertical flux (Omega `VertAdv`
  reads it whatever the horizontal order);
- `vertCoordMovementWeights` (`nVertLevels`) — Omega `VertCoordMovementWeights`;
- `latEdge`, `lonEdge` (`nEdges`), `sphereRadius` (`[R]`) — geometry for the
  prescribed analytic velocities.
"""
struct TransportVars{IV, IM, FM, FV}
    nAdvCellsForEdge::IV
    advCellsForEdge::IM
    advCoefs::FM
    advCoefs3rd::FM
    advMaskHighOrder::FM
    coef3rd::FV
    vertCoef3rd::FV
    vertCoordMovementWeights::FV
    latEdge::FV
    lonEdge::FV
    sphereRadius::FV
end

function Adapt.adapt_structure(to, x::TransportVars)
    TransportVars((Adapt.adapt(to, getfield(x, f)) for f in fieldnames(TransportVars))...)
end

# --- Omega HorzUtil.h -------------------------------------------------------
# The stencil geometry uses the C library trig functions (libm_*), as Omega's
# Kokkos::cos/sin/acos/asin and std::atan2 do in its CPU build: Base.sin differs
# from glibc sin in the last bit for some stencil angles (801 of 14,400 on the
# overflow mesh), which changed the order-3/4 advection coefficients by 1 ulp.
# (Omega's GPU build evaluates this on the device with the CUDA math library.)

function _sphere_angle(ax, ay, az, bx, by, bz, cx, cy, cz)
    a = libm_acos(max(min(bx * cx + by * cy + bz * cz, 1.0), -1.0))
    b = libm_acos(max(min(ax * cx + ay * cy + az * cz, 1.0), -1.0))
    c = libm_acos(max(min(ax * bx + ay * by + az * bz, 1.0), -1.0))
    ABx, ABy, ABz = bx - ax, by - ay, bz - az
    ACx, ACy, ACz = cx - ax, cy - ay, cz - az
    Dx = (ABy * ACz) - (ABz * ACy)
    Dy = -((ABx * ACz) - (ABz * ACx))
    Dz = (ABx * ACy) - (ABy * ACx)
    s = 0.5 * (a + b + c)
    sin_angle = sqrt(min(1.0, max(0.0, (libm_sin(s - b) * libm_sin(s - c)) / (libm_sin(b) * libm_sin(c)))))
    sa = 2.0 * libm_asin(max(min(sin_angle, 1.0), -1.0))
    (Dx * ax + Dy * ay + Dz * az) < 0.0 && (sa = -sa)
    return sa
end

function _arc_length(ax, ay, az, bx, by, bz)
    cx, cy, cz = bx - ax, by - ay, bz - az
    r = sqrt(ax * ax + ay * ay + az * az)
    c = sqrt(cx * cx + cy * cy + cz * cz)
    return r * 2.0 * libm_asin(c / (2.0 * r))
end

function _arc_bisect(ax, ay, az, bx, by, bz)
    cx, cy, cz = 0.5 * (ax + bx), 0.5 * (ay + by), 0.5 * (az + bz)
    (cx == 0 && cy == 0 && cz == 0) && error("arc_bisect: A and B are diametrically opposite")
    d = sqrt(cx * cx + cy * cy + cz * cz)
    r = sqrt(ax * ax + ay * ay + az * az)
    return r * cx / d, r * cy / d, r * cz / d
end

# Omega elgs/migs (Tao Pang partial-pivoting Gaussian elimination / inverse),
# ported literally so the least-squares coefficients match Omega to roundoff.
function _migs(A0::Matrix{Float64})
    A = copy(A0)
    N = size(A, 1)
    indx = collect(1:N)
    C = zeros(N)
    for i in 1:N, j in 1:N
        C[i] = max(C[i], abs(A[i, j]))
    end
    for j in 1:N-1
        pi1 = 0.0
        k = j
        for i in j:N
            p = abs(A[indx[i], j]) / C[indx[i]]
            if pi1 < p
                pi1 = p
                k = i
            end
        end
        indx[j], indx[k] = indx[k], indx[j]
        for i in j+1:N
            pj = A[indx[i], j] / A[indx[j], j]
            A[indx[i], j] = pj
            for kk in j+1:N
                A[indx[i], kk] -= pj * A[indx[j], kk]
            end
        end
    end
    B = Matrix{Float64}(I_(N))
    for i in 1:N-1, j in i+1:N, k in 1:N
        B[indx[j], k] -= A[indx[j], i] * B[indx[i], k]
    end
    X = zeros(N, N)
    for i in 1:N
        X[N, i] = B[indx[N], i] / A[indx[N], N]
        for j in N-1:-1:1
            X[j, i] = B[indx[j], i]
            for k in j+1:N
                X[j, i] -= A[indx[j], k] * X[k, i]
            end
            X[j, i] /= A[indx[j], j]
        end
    end
    return X
end
I_(N) = [i == j ? 1.0 : 0.0 for i in 1:N, j in 1:N]

# Omega poly_fit_2: B = (PᵀP)⁻¹ Pᵀ for the rows of P
function _poly_fit_2(P::Matrix{Float64})
    AtA = zeros(6, 6)
    rows = size(P, 1)
    for i in 1:6, j in 1:6, k in 1:rows
        AtA[i, j] += P[k, i] * P[k, j]
    end
    Inv = _migs(AtA)
    B = zeros(6, rows)
    for i in 1:6, j in 1:rows, k in 1:6
        B[i, j] += Inv[i, k] * P[j, k]
    end
    return B
end

"""
    second_derivative_on_cell(hm; on_sphere) -> derivTwo

Omega `SecondDerivativeOnCell`: for each cell, a quadratic least-squares fit over
the cell and its neighbours gives, for each of its edges, the second derivative
in the edge-normal direction as weights on the stencil cells. Returns
`derivTwo[j, ind, iEdge]` (`j = 1` the cell itself, `j = i+1` its `i`-th
neighbour; `ind = 1, 2` for `cellsOnEdge[ind, iEdge]`). Cells with a missing
neighbour are skipped (zero weights), as in Omega.
"""
function second_derivative_on_cell(hm; on_sphere::Bool)
    PC, DC, E = hm.PrimaryCells, hm.DualCells, hm.Edges
    nCells, maxEdges = PC.nCells, PC.maxEdges
    nEdgesOnCell = Array(PC.nEdgesOnCell); edgesOnCell = Array(PC.edgesOnCell)
    cellsOnCell = Array(PC.cellsOnCell); cellsOnEdge = Array(E.cellsOnEdge)
    verticesOnEdge = Array(E.verticesOnEdge)
    angleEdge = Array(E.angleEdge); dcEdge = Array(E.dcEdge)
    xC, yC, zC = Array(PC.xᶜ), Array(PC.yᶜ), Array(PC.zᶜ)
    xV, yV, zV = Array(DC.xᵛ), Array(DC.yᵛ), Array(DC.zᵛ)
    derivTwo = zeros(maxEdges + 1, 2, E.nEdges)
    R = OMEGA_REARTH

    for c in 1:nCells
        n = nEdgesOnCell[c]
        cellList = [c; [cellsOnCell[i, c] for i in 1:n]]
        any(==(0), cellList) && continue          # stencil reaches outside the mesh
        xp = zeros(n); yp = zeros(n); angle2D = zeros(n)
        if on_sphere
            XC = [xC[j] / R for j in cellList]
            YC = [yC[j] / R for j in cellList]
            ZC = [zC[j] / R for j in cellList]
            thetaAbs = if ZC[1] == 1.0
                π / 2
            elseif 1 - ZC[1] < 1.0e-6
                π / 2 - (1 - ZC[1]) * libm_atan2(YC[1], XC[1])
            else
                π / 2 - _sphere_angle(XC[1], YC[1], ZC[1], XC[2], YC[2], ZC[2], 0.0, 0.0, 1.0)
            end
            thetat_prev = 0.0; thetav_prev = 0.0
            for i in 0:n-1                       # Omega 0-based I
                ip1 = i + 1; ip2 = i + 2
                n < ip2 && (ip2 = 1)
                thetav = _sphere_angle(XC[1], YC[1], ZC[1], XC[ip1+1], YC[ip1+1], ZC[ip1+1],
                                       XC[ip2+1], YC[ip2+1], ZC[ip2+1])
                dl = R * _arc_length(XC[1], YC[1], ZC[1], XC[ip1+1], YC[ip1+1], ZC[ip1+1])
                thetat = i > 0 ? thetat_prev + thetav_prev : thetaAbs
                thetat_prev = thetat; thetav_prev = thetav
                xp[i+1] = libm_cos(thetat) * dl
                yp[i+1] = libm_sin(thetat) * dl
                e = edgesOnCell[i+1, c]
                v1, v2 = verticesOnEdge[1, e], verticesOnEdge[2, e]
                ec = _arc_bisect(xV[v1] / R, yV[v1] / R, zV[v1] / R,
                                 xV[v2] / R, yV[v2] / R, zV[v2] / R)
                th = _sphere_angle(XC[1], YC[1], ZC[1], XC[ip1+1], YC[ip1+1], ZC[ip1+1],
                                   ec[1], ec[2], ec[3])
                angle2D[i+1] = th + thetat
            end
        else
            for i in 1:n
                e = edgesOnCell[i, c]
                a = angleEdge[e]
                c != cellsOnEdge[1, e] && (a -= π)
                angle2D[i] = a
                xp[i] = dcEdge[e] * libm_cos(a)
                yp[i] = dcEdge[e] * libm_sin(a)
            end
        end
        P = zeros(n + 1, 6)
        P[1, 1] = 1.0
        for i in 1:n
            P[i+1, :] .= (1.0, xp[i], yp[i], xp[i]^2, xp[i] * yp[i], yp[i]^2)
        end
        B = _poly_fit_2(P)
        for i in 1:n
            e = edgesOnCell[i, c]
            ind = c == cellsOnEdge[1, e] ? 1 : 2
            x = libm_cos(angle2D[i]); y = libm_sin(angle2D[i])
            for j in 1:n+1
                derivTwo[j, ind, e] = 2 * x * x * B[4, j] + 2 * x * y * B[5, j] +
                                      2 * y * y * B[6, j]
            end
        end
    end
    return derivTwo
end

"""
    advection_coefficients(hm, nVertLevels; order) -> (nAdv, advCells, coefs, coefs3rd, mask)

Omega `MasksAndCoefficients` (and the `ForceLowOrder` shortcut for order 2):
equation 7 of Skamarock & Gassmann (2011),
``F = u[\\tfrac12(\\psi_1+\\psi_2) - \\tfrac{d_c^2}{12}(\\psi''_1+\\psi''_2)
      + \\mathrm{sign}(u)\\tfrac{\\beta d_c^2}{12}(\\psi''_2-\\psi''_1)]``,
with the second derivatives from [`second_derivative_on_cell`](@ref). Missing
(index-0) cells are dropped from the stencil (their weights are multiplied by a
zero mask in Omega).
"""
function advection_coefficients(hm, nVertLevels::Integer; order::Integer, on_sphere::Bool,
                                minLevelCell=nothing, maxLevelCell=nothing)
    PC, E = hm.PrimaryCells, hm.Edges
    nEdges, maxEdges = E.nEdges, PC.maxEdges
    maxAdv = 2 * maxEdges
    nAdv = zeros(Int32, nEdges)
    advCells = zeros(Int32, maxAdv, nEdges)
    coefs = zeros(maxAdv, nEdges)
    coefs3 = zeros(maxAdv, nEdges)
    mask = zeros(nVertLevels, nEdges)
    order == 2 && return nAdv, advCells, coefs, coefs3, mask   # ForceLowOrder

    nEdgesOnCell = Array(PC.nEdgesOnCell); cellsOnCell = Array(PC.cellsOnCell)
    edgesOnCell = Array(PC.edgesOnCell); cellsOnEdge = Array(E.cellsOnEdge)
    dcEdge = Array(E.dcEdge); dvEdge = Array(E.dvEdge)
    boundaryEdge = Array(E.boundaryEdge)
    # Omega BoundaryCell: cells touching an edge that is inactive (a boundary
    # edge, or, with columns of different depths, a layer outside the edge's
    # [MinLayerEdgeBot, MaxLayerEdgeTop]), or with a missing neighbour
    boundaryCell = falses(PC.nCells)
    for c in 1:PC.nCells, i in 1:nEdgesOnCell[c]
        (boundaryEdge[edgesOnCell[i, c]] == 1 || cellsOnCell[i, c] == 0) && (boundaryCell[c] = true)
    end
    # per layer (only when the columns are not all full depth)
    boundaryCellK = nothing
    if minLevelCell !== nothing &&
       !(all(==(1), minLevelCell) && all(==(nVertLevels), maxLevelCell))
        mn = Array(minLevelCell); mx = Array(maxLevelCell)
        boundaryCellK = falses(nVertLevels, PC.nCells)
        for e in 1:nEdges
            c1, c2 = cellsOnEdge[1, e], cellsOnEdge[2, e]
            kmin = (c1 == 0 || c2 == 0) ? nVertLevels + 1 : max(mn[c1], mn[c2])
            kmax = (c1 == 0 || c2 == 0) ? 0 : min(mx[c1], mx[c2])
            for k in 1:nVertLevels
                (k >= kmin && k <= kmax) && continue
                c1 != 0 && (boundaryCellK[k, c1] = true)
                c2 != 0 && (boundaryCellK[k, c2] = true)
            end
        end
        for c in 1:PC.nCells, i in 1:nEdgesOnCell[c]
            cellsOnCell[i, c] == 0 && (boundaryCellK[:, c] .= true)
        end
    end
    derivTwo = second_derivative_on_cell(hm; on_sphere=on_sphere)

    for e in 1:nEdges
        c1, c2 = cellsOnEdge[1, e], cellsOnEdge[2, e]
        (c1 == 0 || c2 == 0) && continue
        if boundaryCellK === nothing
            m = (boundaryCell[c1] || boundaryCell[c2]) ? 0.0 : 1.0
            mask[:, e] .= m
        else
            for k in 1:nVertLevels
                mask[k, e] = (boundaryCellK[k, c1] || boundaryCellK[k, c2]) ? 0.0 : 1.0
            end
        end
        list = Int[c1, c2]
        for c in (c1, c2), i in 1:nEdgesOnCell[c]
            cc = cellsOnCell[i, c]
            (cc != 0 && !(cc in list)) && push!(list, cc)
        end
        sort!(list)
        n = length(list)
        nAdv[e] = n
        advCells[1:n, e] .= list
        pos(c) = findfirst(==(c), list)
        for (ind, c, sgn) in ((1, c1, 1.0), (2, c2, -1.0))
            p = pos(c)
            coefs[p, e] += derivTwo[1, ind, e]
            coefs3[p, e] += sgn * derivTwo[1, ind, e]
            for i in 1:nEdgesOnCell[c]
                cc = cellsOnCell[i, c]
                cc == 0 && continue
                p = pos(cc)
                coefs[p, e] += derivTwo[i+1, ind, e]
                coefs3[p, e] += sgn * derivTwo[i+1, ind, e]
            end
        end
        f = -dcEdge[e] * dcEdge[e] / 12.0
        coefs[1:n, e] .*= f
        coefs3[1:n, e] .*= f
        coefs[pos(c1), e] += 0.5
        coefs[pos(c2), e] += 0.5
        coefs[1:n, e] .*= dvEdge[e]
        coefs3[1:n, e] .*= dvEdge[e]
    end
    return nAdv, advCells, coefs, coefs3, mask
end

"""
    TransportVars(hm, vm; order=3, coef3rd=0.25, on_sphere=false,
                  movementWeights=ones, latEdge=zeros, lonEdge=zeros,
                  sphereRadius=OMEGA_REARTH, backend=KA.CPU())

Build the tracer-transport mesh data. `order` is Omega's
`Advection.HorzTracerFluxOrder` (2, 3 or 4); `coef3rd` its `Coef3rdOrder`
(used only for order 3, as in Omega `Tendencies::readConfig`).
"""
function TransportVars(hm, vm; order::Integer=3, coef3rd::Real=0.25, on_sphere::Bool=false,
                       vertCoef3rd::Real=coef3rd,
                       movementWeights=nothing, latEdge=nothing, lonEdge=nothing,
                       sphereRadius::Real=OMEGA_REARTH, backend=KA.CPU())
    order in (2, 3, 4) || error("HorzTracerFluxOrder must be 2, 3 or 4 (got $order)")
    nV = vm.nVertLevels
    nE = hm.Edges.nEdges
    nAdv, advCells, coefs, coefs3, mask =
        advection_coefficients(hm, nV; order=order, on_sphere=on_sphere,
                               minLevelCell=vm.minLevelCell, maxLevelCell=vm.maxLevelCell)
    c3 = order == 3 ? Float64(coef3rd) : 0.0
    w = movementWeights === nothing ? ones(nV) : Float64.(collect(movementWeights))
    lat = latEdge === nothing ? zeros(nE) : Float64.(collect(latEdge))
    lon = lonEdge === nothing ? zeros(nE) : Float64.(collect(lonEdge))
    tv = TransportVars(nAdv, advCells, coefs, coefs3, mask, [c3], [Float64(vertCoef3rd)], w, lat, lon,
                       [Float64(sphereRadius)])
    return Adapt.adapt_structure(backend, tv)
end
