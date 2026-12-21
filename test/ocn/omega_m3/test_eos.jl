# Milestone 3: OmegaEos unit tests.
#   - Omega EosTest.cpp published check values (TEOS-10, linear, constant,
#     Brunt-Vaisala TEOS-10 and linear);
#   - TEOS-10 value and derivatives vs GSW (gsw-python, eos_gsw.nc from
#     make_oracles.py) on Omega's 6x6x6 derivative grid;
#   - kernel masking / displacement / derivative-kernel consistency.
using Test, NCDatasets
using UnstructuredOceans
const E = UnstructuredOceans.OmegaEos
const OC = UnstructuredOceans.OmegaConstants

const DATA = joinpath(@__DIR__)

isapprox_at(a, b; rtol, atol=0.0) = abs(a - b) <= atol + rtol * abs(b)

@testset "OmegaEos" begin
    Sa, Ct, P = 30.0, 10.0, 1000.0 * OC.Db2Pa
    @testset "Omega check values" begin
        @test isapprox_at(E.specvol_teos10(Ct, Sa, P), 0.0009732819628; rtol=1e-10)
        @test isapprox_at(E.specvol_linear(Ct, Sa, -0.2, 0.8, 1000.0), 0.0009784735812133072;
                          rtol=1e-10)
        sv = zeros(3, 1); one3 = fill(1.0, 3, 1)
        E.compute_specvol!(sv, E.ConstantEos(), one3, one3, one3, Int32[1], Int32[3])
        @test all(sv .== 1 / OC.RhoSw)
    end

    @testset "TEOS-10 vs GSW-C (gsw-python)" begin
        ds = NCDataset(joinpath(DATA, "eos_gsw.nc"))
        sa = Float64.(ds["Sa"][:]); ct = Float64.(ds["Ct"][:]); pdb = Float64.(ds["Pdbar"][:])
        gsv = Float64.(ds["specvol"][:]); gdS = Float64.(ds["dSa"][:]); gdT = Float64.(ds["dCt"][:]); gdP = Float64.(ds["dP_per_Pa"][:])
        close(ds)
        maxrel = zeros(4)
        nbad = 0
        for i in eachindex(sa)
            sv, dT, dS, dP = E.specvol_teos10_and_derivs(ct[i], sa[i], pdb[i] * OC.Db2Pa)
            ok = isapprox_at(sv, gsv[i]; rtol=1e-12) &&
                 isapprox_at(dT, gdT[i]; rtol=1e-12, atol=1e-19) &&
                 isapprox_at(dS, gdS[i]; rtol=1e-12) &&
                 isapprox_at(dP, gdP[i]; rtol=1e-10)
            nbad += !ok
            maxrel .= max.(maxrel, abs.([sv - gsv[i], dT - gdT[i], dS - gdS[i], dP - gdP[i]]) ./
                                   abs.([gsv[i], gdT[i] + 1e-30, gdS[i], gdP[i]]))
            @test sv == E.specvol_teos10(ct[i], sa[i], pdb[i] * OC.Db2Pa)
        end
        @info "TEOS-10 vs GSW max rel err [sv, dCt, dSa, dP]" maxrel
        @test nbad == 0
    end

    @testset "derivatives vs finite differences" begin
        for (ct, sa, p) in ((10.0, 30.0, 1e7), (-1.5, 34.9, 4e7), (25.0, 5.0, 1e5))
            sv, dT, dS, dP = E.specvol_teos10_and_derivs(ct, sa, p)
            f(c, s, q) = E.specvol_teos10(c, s, q)
            @test isapprox(dT, (f(ct + 1e-4, sa, p) - f(ct - 1e-4, sa, p)) / 2e-4; rtol=1e-7)
            @test isapprox(dS, (f(ct, sa + 1e-4, p) - f(ct, sa - 1e-4, p)) / 2e-4; rtol=1e-7)
            @test isapprox(dP, (f(ct, sa, p + 1e3) - f(ct, sa, p - 1e3)) / 2e3; rtol=1e-6)
            # alpha/beta used by BVF are dCt/sv and -dSa/sv
            @test isapprox(E.teos10_alpha(sa, ct, p * OC.Pa2Db, sv), dT / sv; rtol=1e-13)
            @test isapprox(E.teos10_beta(sa, ct, p * OC.Pa2Db, sv), -dS / sv; rtol=1e-13)
        end
    end

    N, nC = 60, 5
    kmin = Int32[1, 1, 3, 1, 2]; kmax = Int32[60, 40, 60, 1, 59]
    ct = [10.0 - 0.15 * (k - 1) + 0.1 * c for k in 1:N, c in 1:nC]
    sa = [30.0 + 0.1 * (k - 1) for k in 1:N, c in 1:nC]
    pp = [(100.0 + 150.0 * (k - 1)) * OC.Db2Pa for k in 1:N, c in 1:nC]

    @testset "kernels: masking, displacement, derivatives" begin
        for eos in (E.Teos10Eos(), E.LinearEos(), E.ConstantEos())
            sv = fill(-1.0, N, nC)
            E.compute_specvol!(sv, eos, ct, sa, pp, kmin, kmax)
            sv2 = fill(-1.0, N, nC); dT = similar(sv2); dS = similar(sv2); dP = similar(sv2)
            E.compute_specvol_and_derivs!(sv2, dT, dS, dP, eos, ct, sa, pp, kmin, kmax)
            for c in 1:nC, k in 1:N
                if kmin[c] <= k <= kmax[c]
                    ref = eos isa E.Teos10Eos ? E.specvol_teos10(ct[k, c], sa[k, c], pp[k, c]) :
                          eos isa E.LinearEos ? E.specvol_linear(ct[k, c], sa[k, c], -0.2, 0.8, 1000.0) :
                          1 / OC.RhoSw
                    @test sv[k, c] == ref
                    @test sv2[k, c] == ref
                else
                    @test sv[k, c] == -1.0
                end
            end
            if eos isa E.LinearEos
                @test all(dP[kmin[1]:kmax[1], 1] .== 0)
                @test dT[5, 1] ≈ 0.2 * sv[5, 1]^2
            end
        end
        # displaced (KDisp = 1): pressure from layer min(k+1, kmax)
        svd = zeros(N, nC)
        E.compute_specvol!(svd, E.Teos10Eos(), ct, sa, pp, kmin, kmax; kdisp=1)
        @test svd[10, 1] == E.specvol_teos10(ct[10, 1], sa[10, 1], pp[11, 1])
        @test svd[40, 2] == E.specvol_teos10(ct[40, 2], sa[40, 2], pp[40, 2])
    end

    @testset "Brunt-Vaisala: Omega check values" begin
        # EosTest.cpp testBruntVaisalaFreqSq{Teos,Linear}: K = 0,1,2 (Julia 1,2,3)
        N = 60; nC = 2
        zmid = [k == 1 ? -992.1173890198451 : k == 2 ? -993.1071379053125 :
                k == 3 ? -994.0968821072275 : -994.0968821072275 - 0.1 * (k - 1)
                for k in 1:N, c in 1:nC]
        S = [k == 1 ? Sa - 1 : k == 2 ? Sa : k == 3 ? Sa + 1 : Sa + 1 + 0.1 * (k - 1)
             for k in 1:N, c in 1:nC]
        T = [k == 1 ? Ct + 15 : k == 2 ? Ct + 10 : k == 3 ? Ct + 5 : Ct + 5 - 0.01 * (k - 1)
             for k in 1:N, c in 1:nC]
        Pdb = P * OC.Pa2Db
        Pt = [(k == 1 ? Pdb : k == 2 ? Pdb + 1 : k == 3 ? Pdb + 2 : Pdb + 2 + 0.1 * (k - 1)) *
              OC.Db2Pa for k in 1:N, c in 1:nC]
        Pl = [k == 1 ? P : k == 2 ? P + 1 : k == 3 ? P + 2 : P + 2 + 0.1 * (k - 1)
              for k in 1:N, c in 1:nC]
        mn = Int32[1, 1]; mx = Int32[N, N]
        sv = zeros(N, nC); bvf = zeros(N + 1, nC)
        teos = E.Teos10Eos()
        E.compute_specvol!(sv, teos, T, S, Pt, mn, mx)
        E.compute_bvf_sq!(bvf, teos, T, S, Pt, sv, zmid, mn, mx)
        @test isapprox_at(bvf[2, 1], 0.020913834194283325; rtol=1e-10)
        @test isapprox_at(bvf[1, 1], 0.020913834194283325; rtol=1e-10)
        @info "TEOS-10 BVF" bvf[2, 1] omega = 0.020913834194283325 gsw = 0.02081197958166906
        lin = E.LinearEos()
        E.compute_specvol!(sv, lin, T, S, Pl, mn, mx)
        E.compute_bvf_sq!(bvf, lin, T, S, Pl, sv, zmid, mn, mx)
        @test isapprox_at(bvf[2, 2], 0.017382842633545097; rtol=1e-10)
        @test isapprox_at(bvf[1, 2], 0.017382842633545097; rtol=1e-10)
        @test bvf[N+1, 1] == bvf[N, 1]
        @test all(isfinite, bvf)
    end

    @testset "depth-mean specific volume" begin
        # Omega EosTest: z spans 2x the pressure thickness -> 2
        zI = [-(k - 1) * 2.0 for k in 1:4, c in 1:1]
        pI = [(k - 1) * OC.Gravity * OC.RhoSw * 1.0 for k in 1:4, c in 1:1]
        d = zeros(1)
        E.compute_depth_mean_specvol!(d, zI, pI, Int32[1], Int32[3])
        @test d[1] ≈ 2 / OC.RhoSw
    end
end
