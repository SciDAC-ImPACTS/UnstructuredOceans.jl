# Milestone 3: OmegaPGrad vs the Polaris horiz_press_grad Python
# implementations (pgrad_<case>.nc from make_oracles.py), plus a resting-state
# exactness check of the FiniteVolume scheme.
#
# Each oracle file holds a two-column state (T, S, pseudo-thickness, surface
# pressure, bottom depth) and Polaris' centered and finite-volume HPGA computed
# from gsw specific volume. The Julia chain is the full M3 diagnostic path:
# OmegaVertCoord pressure -> OmegaEos TEOS-10 (Roquet polynomial) specvol and
# derivatives -> OmegaVertCoord geometric z -> OmegaPGrad.
using Test, NCDatasets
using UnstructuredOceans
const PG = UnstructuredOceans.OmegaPGrad
const VC = UnstructuredOceans.OmegaVertCoord
const E  = UnstructuredOceans.OmegaEos
const OC = UnstructuredOceans.OmegaConstants

nan0(a) = map(x -> isnan(x) ? 0.0 : x, a)

"Run the Julia diagnostic chain + both PGrad schemes on a 2-column state."
function julia_hpga(h, T, S, ps, bd, mx, dx; zI_in=nothing, sv_in=nothing, nq=2)
    N = size(h, 1)
    mn = Int32[1, 1]
    pI = zeros(N + 1, 2); pM = zeros(N, 2)
    VC.compute_pressure!(pI, pM, h, ps, mn, mx)
    sv = zeros(N, 2); dT = zeros(N, 2); dS = zeros(N, 2); dP = zeros(N, 2)
    E.compute_specvol_and_derivs!(sv, dT, dS, dP, E.Teos10Eos(), T, S, pM, mn, mx)
    zI = zeros(N + 1, 2); zM = zeros(N, 2); ssh = zeros(2)
    VC.compute_geom_z!(zI, zM, ssh, h, sv, bd, mn, mx)
    sv_use = sv_in === nothing ? sv : sv_in
    zI_use = zI_in === nothing ? zI : zI_in
    coe = reshape(Int32[1, 2], 2, 1)
    _, minBot, maxTop, _ = VC.edge_layer_ranges(coe, mn, mx, N)
    z0 = zeros(2)
    tc = zeros(N, 1)
    PG.pgrad_centered!(tc, pM, pI, zI_use, sv_use, z0, z0, coe, [dx], minBot, maxTop)
    tf = zeros(N, 1)
    work = PG.PGradFVWorkspace(E.KA.CPU(), N, 2, 1)
    PG.pgrad_finite_volume!(tf, work, pM, pI, zI_use, T, S, sv_use, dT, dS, dP, z0, z0, coe,
                            [dx], mn, mx, minBot, maxTop; quadrature_points=nq)
    return (; tc=tc[:, 1], tf=tf[:, 1], pI, pM, sv, zI, kmax=Int(minimum(mx)))
end

@testset "OmegaPGrad" begin
    @testset "vs Polaris Python: $case" for case in ("temperature_gradient", "salinity_gradient",
                                                     "surface_pressure_gradient",
                                                     "ztilde_gradient", "bathymetry_step")
        ds = NCDataset(joinpath(@__DIR__, "pgrad_$case.nc"))
        g(v) = nomissing(ds[v][:, :], NaN)   # python (nCells, nV) reads as (nV, nCells)
        h = nan0(g("PseudoThickness")); T = nan0(g("Temperature")); S = nan0(g("Salinity"))
        pIpy = g("PressureInterface"); pMpy = g("PressureMid"); svpy = g("SpecVol")
        zIpy = g("GeomZInterface")
        ps = Float64.(ds["SurfacePressure"][:]); bd = Float64.(ds["BottomGeomDepth"][:])
        mx = Int32.(ds["MaxLayerCell"][:])
        hc = nomissing(ds["HPGACentered"][:], NaN); hf = nomissing(ds["HPGAFiniteVolume"][:], NaN)
        dx = ds.attrib["dx"]
        close(ds)
        r = julia_hpga(h, T, S, ps, bd, mx, dx)
        K = 1:r.kmax
        for c in 1:2
            a = 1:mx[c]
            @test r.pI[1:mx[c]+1, c] ≈ pIpy[1:mx[c]+1, c] rtol = 1e-14
            @test r.sv[a, c] ≈ svpy[a, c] rtol = 1e-12
            @test maximum(abs.(r.zI[1:mx[c]+1, c] .- zIpy[1:mx[c]+1, c])) < 1e-9
        end
        scale = maximum(abs.(hc[K]))
        ec = maximum(abs.(r.tc[K] .- hc[K])); ef = maximum(abs.(r.tf[K] .- hf[K]))
        # same scheme on Python's (gsw) specvol and z: isolates the PGrad arithmetic
        r2 = julia_hpga(h, T, S, ps, bd, mx, dx; zI_in=nan0(zIpy), sv_in=nan0(svpy))
        ec2 = maximum(abs.(r2.tc[K] .- hc[K]))
        @info "PGrad vs Polaris ($case)" max_hpga = scale centered_maxabs = ec fv_maxabs = ef centered_same_inputs = ec2 fv_vs_centered = maximum(abs.(hf[K] .- hc[K]))
        @test ec < 1e-10            # Polaris omega_vs_polaris_rms_threshold = 1e-10
        @test ef < 1e-10
        @test ec2 < 1e-13
    end

    @testset "FiniteVolume exact at rest under coordinate tilt" begin
        # same water (T, S linear in pressure), same total pseudo-thickness and
        # flat floor, different layer partitions -> true HPGA = 0
        N = 20
        h = zeros(N, 2)
        h[:, 1] .= 25.0
        h[:, 2] .= 25.0 .* (1 .+ 0.4 .* sin.(2π .* ((1:N) .- 0.5) ./ N))
        h[:, 2] .*= sum(h[:, 1]) / sum(h[:, 2])
        mx = Int32[N, N]
        pI = zeros(N + 1, 2); pM = zeros(N, 2)
        VC.compute_pressure!(pI, pM, h, zeros(2), Int32[1, 1], mx)
        T = 20.0 .- 3e-6 .* pM; S = 34.5 .+ 2e-7 .* pM
        r = julia_hpga(h, T, S, zeros(2), [500.0, 500.0], mx, 1000.0)
        @info "resting state |HPGA|" centered = maximum(abs.(r.tc)) finite_volume = maximum(abs.(r.tf))
        @test maximum(abs.(r.tf)) < 1e-11
        @test maximum(abs.(r.tc)) > 1e3 * maximum(abs.(r.tf))
    end

    @testset "find_layer_for_press" begin
        PI = reshape([0.0, 1.0, 3.0, 6.0, 10.0], 5, 1)
        f(p) = PG.find_layer_for_press(PI, 1, 1, 4, p, Val(4))
        @test f(-1.0) == 1 && f(0.5) == 1 && f(1.0) == 2 && f(2.9) == 2
        @test f(3.0) == 3 && f(7.0) == 4 && f(12.0) == 4
        g(p) = PG.find_layer_for_press(PI, 1, 2, 3, p, Val(4))
        @test g(0.5) == 2 && g(5.0) == 3 && g(100.0) == 3
    end
end
