# Sensitivity fields of a Polaris tracer-transport forward step: checkpointed
# reverse-mode gradient of a tracer loss after N steps w.r.t. the initial tracer
# (and the initial velocity when it is the transporting velocity), written to
# netCDF.
#
#   julia --project=<env> scripts/ad/tracer_adjoint.jl <dir> <cpu|cuda> <nsteps> <nsnaps> <tracer> <loss> <out.nc>
#
# <dir>: omega.yml and its input files (a copy of a Polaris forward step).
# <loss>: Region, Misfit or CorrMix (scripts/ad/ADTracers.jl, tracer_losses).
# Output variables: dJdTracer (nVertLevels, nCells; initial tracer), dJdTracerPerVolume
# (the same divided by areaCell h: the adjoint tracer, comparable with the
# backward transport of the region), dJdNormalVelocity (nVertLevels, nEdges; if a
# control), tracerInitial, tracerFinal, regionWeight, layerDepth, layerThickness,
# cell/edge coordinates and areaCell; global attributes J, nsteps, dt, loss, tracer,
# backend, seconds.
using Printf
using Enzyme
using Checkpointing
using NCDatasets
using UnstructuredOceans
import KernelAbstractions as KA

const DIR, BK = ARGS[1], ARGS[2]
const NSTEPS, NSNAPS = parse(Int, ARGS[3]), parse(Int, ARGS[4])
const TRNAME, LOSS, OUT = ARGS[5], ARGS[6], ARGS[7]
if BK == "cuda"
    using CUDA
end
const backend = BK == "cuda" ? CUDA.CUDABackend() : KA.CPU()

include(joinpath(@__DIR__, "ADTracers.jl"))
using .ADTracers
using .ADTracers.ADPolaris

m0, names = build_tracers(DIR; backend=backend)
l = tracer_index(names, TRNAME)
corr = nothing
for (lb, nm) in enumerate(names)
    (lb == l || startswith(nm, "Temperature") || startswith(nm, "Salinity")) && continue
    a, b, res = corr_relation(m0, l, lb)
    if res < 1e-12 && abs(a) > 1e-3
        global corr = (l, lb, a, b)
        break
    end
end
x, y, z, sphere, Rs = cell_coords(m0)
rad = sphere ? 0.35 * Rs : 0.125 * (maximum(x) - minimum(x))
losses, ind = tracer_losses(m0, NSTEPS, l; region_radius=rad, corr=corr)
losses = Dict(losses)
haskey(losses, LOSS) || error("loss $LOSS not one of $(keys(losses))")
J, dm, s = run_adjoint(m0, NSTEPS, losses[LOSS]; nsnaps=NSNAPS)
@printf("%s (%s): J = %.15e after %d steps (%.1f s, %s)\n", LOSS, TRNAME, J, NSTEPS, s, BK)

mfin = final_state(m0, NSTEPS)
C = m0.Mesh.HorzMesh.PrimaryCells; E = m0.Mesh.HorzMesh.Edges
area = host(C.areaCell); h0 = host(m0.Prog.layerThickness[end])
rm(OUT; force=true)
NCDataset(OUT, "c") do ds
    ds.attrib["J"] = J; ds.attrib["loss"] = LOSS; ds.attrib["tracer"] = TRNAME
    ds.attrib["nsteps"] = NSTEPS; ds.attrib["nsnaps"] = NSNAPS; ds.attrib["dt"] = host(m0.dt)[1]
    ds.attrib["backend"] = BK; ds.attrib["seconds"] = s; ds.attrib["source"] = abspath(DIR)
    defVar(ds, "xCell", x, ("nCells",)); defVar(ds, "yCell", y, ("nCells",))
    defVar(ds, "zCell", z, ("nCells",)); defVar(ds, "areaCell", area, ("nCells",))
    defVar(ds, "xEdge", host(E.xᵉ), ("nEdges",)); defVar(ds, "yEdge", host(E.yᵉ), ("nEdges",))
    defVar(ds, "zEdge", host(E.zᵉ), ("nEdges",))
    dims = ("nVertLevels", "nCells")
    defVar(ds, "layerThickness", h0, dims)
    defVar(ds, "layerDepth", ADTracers.layer_depth(m0), dims)
    defVar(ds, "regionWeight", ind, dims)
    defVar(ds, "tracerInitial", host(m0.Prog.tracers[end])[l, :, :], dims)
    defVar(ds, "tracerFinal", host(mfin.Prog.tracers[end])[l, :, :], dims)
    g = control_grad(dm, tracer_control(l))
    defVar(ds, "dJdTracer", g, dims)
    defVar(ds, "dJdTracerPerVolume", g ./ (reshape(area, 1, :) .* h0), dims)
    if corr !== nothing
        lb = corr[2]
        defVar(ds, "dJdTracerPartner", control_grad(dm, tracer_control(lb)), dims)
        ds.attrib["partner"] = names[lb]
    end
    for c in tracer_controls(m0, l)
        c.kind === :u && defVar(ds, "dJdNormalVelocity", control_grad(dm, c), ("nVertLevels", "nEdges"))
    end
end
println("wrote $OUT")
