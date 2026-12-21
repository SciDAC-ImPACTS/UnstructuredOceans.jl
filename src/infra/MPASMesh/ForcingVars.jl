"""
    ForcingVars(windStressEdge)
    ForcingVars(nEdges; backend=KA.CPU())

External forcing fields carried on the [`Mesh`](@ref) and applied by the
dispatched forcing tendency terms (see `AbstractForcing` / `WindForcing`).

Presently holds the surface wind stress projected onto edge normals and divided
by the reference density, `windStressEdge` ``[\\mathrm{m^2\\,s^{-2}}]`` per unit
thickness, dimensioned `(nEdges,)`. It is built from the forcing stream (see
`ocn_setup_mesh`); when wind forcing is disabled the field is left zero so the
wind tendency is a no-op without touching the differentiated timestep path.

Additional forcings (surface fluxes, restoring, tidal) add fields here and a
matching `AbstractForcing` method. Being part of the (Enzyme-inactive) `Mesh`,
these arrays are read as constants by the differentiated kernels.
`Adapt.adapt` moves the struct between host and device.
"""
struct ForcingVars{FV}
    # edge-normal wind stress / rho [m^2 s^-2 per unit thickness]; dim (nEdges,)
    windStressEdge::FV
    # manufactured-solution parameters (Omega CustomTendencyTerms), empty when the
    # term is off: [H0, Eta0, Kx, Ky, AngFreq, g, ViscDel2·use, ViscDel4·use]
    manufactured::FV
end

ForcingVars(windStressEdge) = ForcingVars(windStressEdge, similar(windStressEdge, 0))

"""
    manufactured_params(; H0, amplitude, wavelength_x, wavelength_y, gravity,
                        visc_del2=0.0, visc_del4=0.0) -> Vector{Float64}

Constants of Omega's manufactured shallow-water solution (Bishnu et al. 2024),
`CustomTendencyTerms.cpp`: wavenumbers ``k_x = 2\\pi/\\lambda_x``, ``k_y``, and
angular frequency ``\\omega = \\sqrt{H_0 g (k_x^2+k_y^2)}``. Pass the viscosities
only when the matching del2/del4 term is enabled (Omega adds their source terms
only then).
"""
function manufactured_params(; H0, amplitude, wavelength_x, wavelength_y, gravity,
                             visc_del2=0.0, visc_del4=0.0)
    kx = 2π / wavelength_x
    ky = 2π / wavelength_y
    ω  = sqrt(H0 * gravity * (kx^2 + ky^2))
    return Float64[H0, amplitude, kx, ky, ω, gravity, visc_del2, visc_del4]
end

# Empty (zeroed) forcing — used by the backward-compatible Mesh constructors and
# whenever no forcing stream is configured.
ForcingVars(nEdges::Integer; backend = KA.CPU()) =
    ForcingVars(KA.zeros(backend, Float64, nEdges))

"""
    build_forcing(horzMesh, forcing_fp; rho=1000.0, use_wind_stress=true,
                  backend=KA.CPU()) -> ForcingVars

Build the [`ForcingVars`](@ref) for a horizontal mesh by reading the forcing
stream file `forcing_fp` and projecting its surface wind stress
(`windStressZonal`/`windStressMeridional`, at cell centres) onto the edge normals,
divided by the reference density `rho`. Returns zeroed forcing when
`use_wind_stress=false` or the wind fields are absent — so the wind tendency
becomes a no-op without touching the differentiated timestep path (mirrors the
`momentumDel2 = 0` gate for mixing).

`interp` selects the cell→edge interpolation of the stress components, as Omega's
`SfcStress.InterpType`: `:anisotropic` is the two-cell mean (the historical
MPAS-style choice and this function's default), `:isotropic` the kite-area
weighted mean over the cells around both edge vertices
([`interp_cell_to_edge_isotropic`](@ref), Omega's default).

The projection uses the host-side edge geometry (`angleEdge`, `cellsOnEdge`) of
`horzMesh` and the C library `cos`/`sin`, as `cos(AngleEdge) * Zonal + sin(AngleEdge) *
Meridional` (Omega's `SfcStressForcingVars::computeVarsOnEdge`, whose `Kokkos::cos/sin` are
the C library's in its CPU build); the result is moved to `backend`.
"""
function build_forcing(horzMesh, forcing_fp::AbstractString;
                       rho::Float64 = 1000.0, use_wind_stress::Bool = true,
                       manufactured::Vector{Float64} = Float64[],
                       interp::Symbol = :anisotropic,
                       backend = KA.CPU())
    edges       = horzMesh.Edges
    nEdges      = edges.nEdges
    angleEdge   = Adapt.adapt(Array, edges.angleEdge)
    cellsOnEdge = Adapt.adapt(Array, edges.cellsOnEdge)

    windStressEdge = zeros(Float64, nEdges)

    if use_wind_stress
        ds = open_model_dataset(forcing_fp)
        if haskey(ds, "windStressZonal") && haskey(ds, "windStressMeridional")
            τz_c = Float64.(read_first_time(ds["windStressZonal"], 1))
            τm_c = Float64.(read_first_time(ds["windStressMeridional"], 1))
            if interp === :isotropic
                τz_e = interp_cell_to_edge_isotropic(horzMesh, τz_c)
                τm_e = interp_cell_to_edge_isotropic(horzMesh, τm_c)
                for iEdge in 1:nEdges
                    # Omega SfcStressForcingVars::computeVarsOnEdge, in its order
                    windStressEdge[iEdge] = (libm_cos(angleEdge[iEdge]) * τz_e[iEdge] +
                                             libm_sin(angleEdge[iEdge]) * τm_e[iEdge]) / rho
                end
            elseif interp === :anisotropic
                for iEdge in 1:nEdges
                    c1 = cellsOnEdge[1, iEdge]
                    c2 = cellsOnEdge[2, iEdge]
                    τz_e = (c1 == 0 ? τz_c[c2] : (c2 == 0 ? τz_c[c1] : 0.5*(τz_c[c1] + τz_c[c2])))
                    τm_e = (c1 == 0 ? τm_c[c2] : (c2 == 0 ? τm_c[c1] : 0.5*(τm_c[c1] + τm_c[c2])))
                    windStressEdge[iEdge] = (libm_cos(angleEdge[iEdge]) * τz_e +
                                             libm_sin(angleEdge[iEdge]) * τm_e) / rho
                end
            else
                throw(ArgumentError("unknown cell-to-edge interpolation $interp " *
                                    "(expected :isotropic or :anisotropic)"))
            end
        end
        close(ds)
    end

    return ForcingVars(Adapt.adapt(backend, windStressEdge),
                       Adapt.adapt(backend, manufactured))
end

"""
    interp_cell_to_edge_isotropic(horzMesh, cellField) -> Vector{Float64}

Omega `InterpCellToEdge::interpolateIsotropic` (HorzOperators.h), on the host: the
edge value is ``\\sum_{v\\in\\{v_1,v_2\\}}\\sum_{l} A^{kite}_{l,v}\\, \\phi_{c(l,v)} /
\\sum A^{kite}_{l,v}`` over the cells around both vertices of the edge. As in
Omega, a missing cell (index 0 here, Omega's zero-filled dummy cell) contributes
its kite area with a zero value.
"""
function interp_cell_to_edge_isotropic(horzMesh, cellField::AbstractVector)
    E = horzMesh.Edges; D = horzMesh.DualCells
    verticesOnEdge    = Adapt.adapt(Array, E.verticesOnEdge)
    cellsOnVertex     = Adapt.adapt(Array, D.cellsOnVertex)
    kiteAreasOnVertex = Adapt.adapt(Array, D.kiteAreasOnVertex)
    vertexDegree = D.vertexDegree
    out = zeros(Float64, E.nEdges)
    for iEdge in 1:E.nEdges
        acc = 0.0; area = 0.0
        for j in 1:2
            v = verticesOnEdge[j, iEdge]
            v == 0 && continue
            for l in 1:vertexDegree
                a = kiteAreasOnVertex[l, v]
                c = cellsOnVertex[l, v]
                acc  += (c == 0 ? 0.0 : cellField[c]) * a
                area += a
            end
        end
        # Omega interpolateIsotropic: InvAreaAccum = 1 / AreaAccum; Accum * InvAreaAccum
        # (1 ulp from acc / area on about a quarter of the edges)
        out[iEdge] = area > 0 ? acc * (1.0 / area) : 0.0
    end
    return out
end

function Adapt.adapt_structure(backend, x::ForcingVars)
    return ForcingVars(Adapt.adapt(backend, x.windStressEdge),
                       Adapt.adapt(backend, x.manufactured))
end
