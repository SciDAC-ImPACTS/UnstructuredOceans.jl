# Milestone 3: OmegaVertCoord unit tests.
using Test, Random
using UnstructuredOceans
const VC = UnstructuredOceans.OmegaVertCoord
const OC = UnstructuredOceans.OmegaConstants

@testset "OmegaVertCoord" begin
    rng = MersenneTwister(1)
    N, nC = 12, 4
    kmin = Int32[1, 2, 1, 1]; kmax = Int32[12, 12, 9, 1]
    h = 5.0 .+ 10 .* rand(rng, N, nC)
    ps = [0.0, 1e5, 2.5e3, 0.0]
    bd = [200.0, 180.0, 120.0, 10.0]
    sv = (1 / OC.RhoSw) .* (1 .+ 1e-3 .* randn(rng, N, nC))

    pI = fill(NaN, N + 1, nC); pM = fill(NaN, N, nC)
    VC.compute_pressure!(pI, pM, h, ps, kmin, kmax)
    zI = fill(NaN, N + 1, nC); zM = fill(NaN, N, nC); ssh = zeros(nC)
    VC.compute_geom_z!(zI, zM, ssh, h, sv, bd, kmin, kmax)
    tot = zeros(nC); VC.compute_total_pseudo_thickness!(tot, h, kmin, kmax)
    for c in 1:nC
        r = kmin[c]:kmax[c]
        @test pI[kmin[c], c] == ps[c]
        @test pI[kmax[c]+1, c] ≈ ps[c] + OC.Gravity * OC.RhoSw * sum(h[r, c]) rtol = 1e-14
        @test pM[r, c] ≈ 0.5 .* (pI[r, c] .+ pI[r.+1, c]) rtol = 1e-14
        @test zI[kmax[c]+1, c] == -bd[c]
        @test zI[kmin[c], c] ≈ -bd[c] + sum(OC.RhoSw .* sv[r, c] .* h[r, c]) rtol = 1e-13
        @test zM[r, c] ≈ 0.5 .* (zI[r, c] .+ zI[r.+1, c]) rtol = 1e-13
        @test ssh[c] == zI[kmin[c], c]
        @test tot[c] ≈ sum(h[r, c]) rtol = 1e-14
        # untouched outside the active range
        @test all(isnan, pM[setdiff(1:N, r), c])
    end

    gp = zeros(N, nC)
    VC.compute_geopotential!(gp, zM, zeros(nC), fill(0.5, nC), kmin, kmax)
    @test gp[3, 1] == OC.Gravity * zM[3, 1] + 0.0 + 0.5

    # target thickness: conserves column (p_bot - p_top)/(g RhoSw) and moves
    # layers in proportion to w_k * h_ref_k
    href = fill(10.0, N, nC); w = collect(range(1.0, 0.1; length=N))
    tgt = zeros(N, nC)
    VC.compute_target_thickness!(tgt, pI, href, w, kmin, kmax)
    for c in 1:3
        r = kmin[c]:kmax[c]
        col = (pI[kmax[c]+1, c] - pI[kmin[c], c]) / (OC.Gravity * OC.RhoSw)
        @test sum(tgt[r, c]) ≈ col rtol = 1e-13
        d = tgt[r, c] .- href[r, c]
        @test d ./ (w[r] .* href[r, c]) ≈ fill(d[1] / (w[r[1]] * href[r[1], c]), length(r)) rtol = 1e-10
    end

    # edge ranges: edge 1 between cells 1,3; edge 2 boundary (cell 0)
    coe = Int32[1 2; 3 0]
    minTop, minBot, maxTop, maxBot = VC.edge_layer_ranges(coe, kmin, kmax, N)
    @test (minTop[1], minBot[1], maxTop[1], maxBot[1]) == (1, 1, 9, 12)
    @test (minBot[2], maxTop[2]) == (N + 1, 0)
end
