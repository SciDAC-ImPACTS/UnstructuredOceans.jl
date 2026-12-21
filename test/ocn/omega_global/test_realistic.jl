# What the Polaris realistic_global tasks need besides the physics, on the
# committed 16-cell, 100-layer Polaris ocean/column inputs:
#   - a vertical coordinate file without MinLayerCell (the QU240 input): the top
#     layer is used, as Omega's VertCoord::setStreamArrays does;
#   - the run loop's divergence check, on the active layers only;
#   - Omega's GlobalStats analysis group (infra/GlobalStats.jl): the
#     <Filename>_<period>Instants file at every snapshot period, with Omega's
#     mass-weighted spatial statistics, and errors on what is not ported.
#
#   julia --project=<repo>/examples <repo>/test/ocn/omega_global/test_realistic.jl
using Test
using Dates
using NCDatasets
using UnstructuredOceans

const UOR = UnstructuredOceans
const COLUMN_R = joinpath(@__DIR__, "..", "omega_layered", "inertial")

function realistic_dir(; edit=identity)
    tmp = mktempdir()
    for f in readdir(COLUMN_R)
        cp(joinpath(COLUMN_R, f), joinpath(tmp, f))
    end
    yml = joinpath(tmp, "omega.yml")
    write(yml, edit(read(yml, String)))
    return tmp
end

# a copy of `src` without the variable `drop`
function copy_without(src, dst, drop)
    NCDataset(src) do a
        NCDataset(dst, "c") do b
            for (d, n) in a.dim
                defDim(b, d, d == "time" && haskey(a.dim, "time") ? Inf : n)
            end
            for (name, v) in a
                name == drop && continue
                defVar(b, name, Array(v.var), dimnames(v))
            end
        end
    end
end

# the driver's run (CPU), returning the final state and the multilayer state
function run_driver(dir)
    cd(dir) do
        Setup, Diag, Tend, Prog = ocn_init("omega.yml")
        clock, simAlarm, outAlarm = ocn_init_alarms(Setup)
        dt = [Dates.value(Millisecond(Setup.timeManager.timeStep)) / 1000]
        integ = UOR.integrator_from_config(Setup.config, dt[1])
        physics = ocn_physics(Setup.config, Setup.mesh)
        UOR.layered_init!(physics.layered, Prog, Setup.mesh, dt)
        ds = io_initialize(Setup, Prog; layered=physics.layered)
        ocn_run_loop(dt, Prog, Diag, Tend, Setup, integ, clock, simAlarm, outAlarm;
                     output_ds=ds, physics=physics, simTime=zeros(1), print_interval=10^6,
                     histories=UOR.extra_histories(Setup))
        io_finalize(ds)
        return Setup, Prog, physics.layered
    end
end

@testset "Vertical coordinate without MinLayerCell" begin
    dir = realistic_dir()
    vc = joinpath(dir, "vert_coord.nc")
    NCDataset(vc) do ds
        @test haskey(ds, "MinLayerCell")
    end
    _, P0, _ = run_driver(dir)
    copy_without(vc, vc * ".tmp", "MinLayerCell"); mv(vc * ".tmp", vc; force=true)
    NCDataset(vc) do ds
        @test !haskey(ds, "MinLayerCell")
    end
    Setup, P1, L1 = run_driver(dir)
    @test all(Array(Setup.mesh.VertMesh.minLevelCell) .== 1)
    @test Array(L1.a.minLC) == ones(Int32, length(L1.a.minLC))
    @test P1.normalVelocity[end] == P0.normalVelocity[end]
    @test P1.tracers[end] == P0.tracers[end]
end

const GS_ON = s -> replace(s,
    r"GlobalStats:\n      Enable: false" => "GlobalStats:\n      Enable: true",
    "SnapshotPeriod: [1Day]" => "SnapshotPeriod: [20Minutes]",
    "Filename: global.stats.\$Y.nc" => "Filename: global_stats")

@testset "Omega GlobalStats analysis output" begin
    dir = realistic_dir(; edit=GS_ON)
    Setup, Prog, L = run_driver(dir)
    f = joinpath(dir, "global_stats_20MinutesInstants")
    @test isfile(f)
    ds = NCDataset(f)
    @test ds["time"].var[:] == [1200.0, 2400.0, 3600.0]
    @test ds.attrib["SimulationTime"] == "0001-01-01_01:00:00"
    @test ds.attrib["SimulationTime0"] == "0001-01-01_00:20:00"
    fields = ("NormalVelocity", "PseudoThickness", "Temperature", "Salinity",
              "KineticEnergyCell", "SshCell")
    for f in fields, s in ("Max", "Min", "Mean", "StdDev")
        @test haskey(ds, "$(f)_Spatial$(s)")
    end
    @test ds["Temperature_SpatialMean"].attrib["cell_methods"] == "area: depth: mean"
    # the last record against the mass-weighted statistics of the final state
    HM = Setup.mesh.HorzMesh
    A = Array(HM.PrimaryCells.areaCell)
    h = Array(Prog.layerThickness[end])
    minLC = Array(L.a.minLC); maxLC = Array(L.a.maxLC)
    cellmask = [minLC[c] <= k <= maxLC[c] for k in axes(h, 1), c in axes(h, 2)]
    wc = [cellmask[k, c] ? A[c] * h[k, c] : 0.0 for k in axes(h, 1), c in axes(h, 2)]
    T = Array(Prog.tracers[end])[1, :, :]
    meanT = sum(wc .* T) / sum(wc)
    @test ds["Temperature_SpatialMean"].var[1, end] ≈ meanT rtol = 1e-13
    @test ds["Temperature_SpatialStdDev"].var[1, end] ≈
          sqrt(sum(wc .* (T .- meanT) .^ 2) / sum(wc)) rtol = 1e-10
    @test ds["Temperature_SpatialMax"].var[1, end] == maximum(T[cellmask])
    @test ds["PseudoThickness_SpatialMin"].var[1, end] == minimum(h[cellmask])
    # edges: dcEdge dvEdge times the mean of the two cells' pseudo-thickness
    u = Array(Prog.normalVelocity[end])
    E = HM.Edges; coe = Array(E.cellsOnEdge); dc = Array(E.dcEdge); dv = Array(E.dvEdge)
    minLEB = Array(L.a.minLEB); maxLET = Array(L.a.maxLET)
    we = [minLEB[e] <= k <= maxLET[e] ?
          dc[e] * dv[e] * (0.5 * h[k, coe[1, e]] + 0.5 * h[k, coe[2, e]]) : 0.0
          for k in axes(u, 1), e in axes(u, 2)]
    @test ds["NormalVelocity_SpatialMean"].var[1, end] ≈ sum(we .* u) / sum(we) rtol = 1e-12 atol = 1e-18
    ssh = Array(Prog.ssh[end])
    @test ds["SshCell_SpatialMean"].var[1, end] ≈ sum(A .* ssh) / sum(A) rtol = 1e-12 atol = 1e-18
    @test ds["KineticEnergyCell_SpatialMax"].var[1, end] == maximum(Array(L.a.keCell)[cellmask])
    close(ds)

    # not ported: temporal reductions and the other analysis groups
    for bad in (s -> replace(GS_ON(s), "ReductionPeriod: []       # Temporal" =>
                                       "ReductionPeriod: [1Day]       # Temporal"),
                s -> replace(s, r"MOC:\n      Enable: false" => "MOC:\n      Enable: true"))
        cd(realistic_dir(; edit=bad)) do
            Setup, _, _, _ = ocn_init("omega.yml")
            @test_throws ErrorException UOR.extra_histories(Setup)
        end
    end
end

# the run loop's divergence check (every print_interval steps) looks at the
# active layers only: with partial columns (QU240 MaxLayerCell 2-60) the
# layers below the sea floor have zero thickness. On the Polaris
# barotropic_channel inputs (2- and 3-layer columns).
@testset "Divergence check on partial columns" begin
    src = joinpath(@__DIR__, "..", "omega_layered", "barotropic_channel")
    dir = mktempdir()
    for f in readdir(src)
        cp(joinpath(src, f), joinpath(dir, f))
    end
    cd(dir) do
        Setup, Diag, Tend, Prog = ocn_init("omega.yml")
        L = ocn_physics(Setup.config, Setup.mesh).layered
        h = Prog.layerThickness[end]
        @test any(==(0.0), h)                                 # inactive layers
        @test minimum(Array(L.a.maxLC)) < size(h, 1)
        diverged, _, _ = UOR._check_diverged(Prog, 500, "t"; layered=L)
        @test !diverged
        diverged, _, _ = UOR._check_diverged(Prog, 500, "t")  # all layers: a false alarm
        @test diverged
        # a collapsed active layer is still caught
        c = findfirst(>(0), Array(L.a.maxLC)); k = Array(L.a.maxLC)[c]
        h[k, c] = 0.0
        diverged, _, _ = UOR._check_diverged(Prog, 500, "t"; layered=L)
        @test diverged
    end
end
