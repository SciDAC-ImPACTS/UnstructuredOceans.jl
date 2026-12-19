# Omega multilayer split-explicit dynamics (src/forward/omega_layered.jl) against
# real Omega e17561c output, on the Polaris ocean/column inputs:
#   inertial/                Coriolis, implicit bottom drag, del4, FCT tracer
#                            advection, FiniteVolume pressure gradient, shear and
#                            convective mixing; 6 steps (Omega's first record, 1 h)
#   vmix_stable_restoring/   surface stress, surface salinity restoring, vertical
#                            advection, shear and convective mixing, no pressure
#                            gradient or Coriolis; 144 steps (first record, 1 day)
#   kpp_combined/            (Milestone 4) evaporation and sensible-heat surface
#                            forcing, wind stress, KPP with its non-local flux,
#                            TEOS-10, PV without KE; 6 steps (first record, 1 h),
#                            SimpleShapes and MatchBoth (omega_record_matchboth.nc)
#   thermo/                  (Milestone 4) surface forcing by rain, sea-ice salt and
#                            sensible heat fluxes (forcing_<flux>.nc); 144 steps
#                            (first record, 1 day)
#   shortwave_manizza/       (Milestone 4) penetrating shortwave, three bands with
#                            the Manizza extinction coefficients of Jerlov type 3,
#                            linear EOS; 3 steps (record at 30 min)
# `omega_record.nc` holds that record of Omega's output.nc. The kpp_combined
# records come from Omega develop 0e560b5d30 (same inputs): the KPP changes (#704,
# non-local flux from the full surface tracer flux; #598, #705) changed them by up to 4e-3
# relative from the e17561c records. Also checks that
# unported Omega switches still raise errors.
#
#   julia --project=<repo>/examples <repo>/test/ocn/omega_layered/test_layered.jl
using Test
using Dates
using NCDatasets
using UnstructuredOceans

const UOL = UnstructuredOceans
const LAYERED_DATA = @__DIR__

function layered_case_dir(case; edit=identity)
    tmp = mktempdir()
    src = joinpath(LAYERED_DATA, case)
    for f in readdir(src)
        cp(joinpath(src, f), joinpath(tmp, f))
    end
    yml = joinpath(tmp, "omega.yml")
    write(yml, edit(read(yml, String)))
    return tmp
end

"Run the model in `dir` as the driver does (CPU); returns the output path."
function run_layered(dir)
    cd(dir) do
        Setup, Diag, Tend, Prog = ocn_init("omega.yml")
        clock, simAlarm, outAlarm = ocn_init_alarms(Setup)
        dt = [Dates.value(Millisecond(Setup.timeManager.timeStep)) / 1000]
        integ = UOL.integrator_from_config(Setup.config, dt[1])
        physics = ocn_physics(Setup.config, Setup.mesh)
        @test haskey(physics, :layered)
        UOL.layered_init!(physics.layered, Prog, Setup.mesh, dt)
        ds = io_initialize(Setup, Prog; layered=physics.layered)
        ocn_run_loop(dt, Prog, Diag, Tend, Setup, integ, clock, simAlarm, outAlarm;
                     output_ds=ds, physics=physics, simTime=zeros(1), print_interval=10^6)
        io_finalize(ds)
    end
    return joinpath(dir, "output.nc")
end

const STATE_VARS = ("NormalVelocity", "PseudoThickness", "Temperature", "Salinity", "GeomZMid",
                    "SpecVol")
const KPP_VARS = ("OSBLDepth", "VertNonLocalFlux", "SurfaceBuoyancyFlux", "SurfaceFrictionVelocity",
                  "VertDiff", "VertVisc")
matchboth(s) = replace(s, "MatchTechnique: SimpleShapes" => "MatchTechnique: MatchBoth")

@testset "Omega multilayer dynamics vs Omega e17561c" begin
    # (case, label, yaml edit, Omega record, variables, tolerance)
    cases = [
        ("inertial", "inertial", identity, "omega_record.nc", STATE_VARS, 1e-12),
        ("vmix_stable_restoring", "vmix_stable_restoring", identity, "omega_record.nc",
         STATE_VARS, 1e-11),
        # Milestone 4: surface forcing (evaporation, sensible heat), wind stress,
        # KPP (SimpleShapes / MatchBoth) with its non-local flux; 6 steps
        # (the OSBL-depth interpolation amplifies round-off: up to 5e-12 here)
        ("kpp_combined", "kpp_combined", identity, "omega_record.nc",
         (STATE_VARS..., KPP_VARS...), 1e-11),
        ("kpp_combined", "kpp_combined MatchBoth", matchboth, "omega_record_matchboth.nc",
         (STATE_VARS..., KPP_VARS...), 1e-11),
        # surface tracer/thickness forcing with the three-band penetrating
        # shortwave (Manizza coefficients); 3 steps, bitwise in Polaris runs
        ("shortwave_manizza", "shortwave_manizza", identity, "omega_record.nc", STATE_VARS,
         1e-14),
        # surface thickness and tracer forcing by one flux at a time (rain: the
        # enthalpy of the mass flux, clamped at Ct0Fw; sea-ice salt: salinity and
        # thickness; sensible heat), wind stress, PV and KE, TEOS-10; 144 steps
        [("thermo", "thermo $v", s -> replace(s, "Filename: forcing.nc" => "Filename: forcing_$v.nc"),
          "omega_record_$v.nc", STATE_VARS, 1e-13)
         for v in ("rain_flux", "sea_ice_salinity_flux", "sensible_heat_flux")]...,
    ]
    for (case, label, edit, record, vars, tol) in cases
        @testset "$label" begin
            out = run_layered(layered_case_dir(case; edit=edit))
            ref = NCDataset(joinpath(LAYERED_DATA, case, record))
            ds = NCDataset(out)
            # one record per output interval, no initial record (as Omega)
            @test ds["time"].var[1] == ref.attrib["time"]
            for v in vars
                haskey(ref, v) || continue
                a = Array(ref[v].var)
                b = Array(selectdim(Array(ds[v].var), ndims(ds[v]), 1))
                rel = maximum(abs.(a .- b)) / max(maximum(abs.(a)), floatmin())
                @info "$label $v" max_rel_diff_vs_omega = rel
                @test rel < tol
            end
            if haskey(ref, "OSBLDepthIndex")
                @test Array(ds["OSBLDepthIndex"].var)[:, 1] == Array(ref["OSBLDepthIndex"].var)
            end
            close(ds); close(ref)
        end
    end
end

@testset "Omega multilayer: unported switches raise errors" begin
    edits = [
        # (Rayleigh damping is ported: test/ocn/omega_global/test_global_terms.jl)
        "tracer del4" => s -> replace(s, "EddyDiff4: 0.0" => "EddyDiff4: 1.0e9"),
        "Frazil" => s -> replace(s, "FrazilTendencyEnable: false" => "FrazilTendencyEnable: true"),
        "KE without PV" => s -> replace(s, "PVTendencyEnable: true" => "PVTendencyEnable: false"),
        # Milestone 4 switches that Omega itself rejects
        "KPP MatchTechnique" => s -> replace(replace(s, r"KPP:\n      Enable: false" =>
                                                        "KPP:\n      Enable: true"),
                                             "MatchTechnique: SimpleShapes" =>
                                             "MatchTechnique: MatchInterior"),
        "shortwave without surface tracer forcing" =>
            s -> replace(s, r"PenetratingShortwaveTendency:\n      Enable: false" =>
                            "PenetratingShortwaveTendency:\n      Enable: true"),
    ]
    for (what, edit) in edits
        dir = layered_case_dir("inertial"; edit=edit)
        cd(dir) do
            Setup, Diag, Tend, Prog = ocn_init("omega.yml")
            @test_throws ErrorException ocn_physics(Setup.config, Setup.mesh)
        end
    end
end
