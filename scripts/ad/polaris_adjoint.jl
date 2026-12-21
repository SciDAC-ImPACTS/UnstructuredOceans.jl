# Sensitivity fields of a Polaris shallow-water forward step: checkpointed
# reverse-mode gradient of a loss after N steps w.r.t. the initial state and the
# exposed parameters, written to netCDF.
#
#   julia --project=<env> scripts/ad/polaris_adjoint.jl <dir> <cpu|cuda> <nsteps> <nsnaps> <loss> <out.nc>
#
# <dir>: omega.yml and its input files (a copy of a Polaris forward step; the
# model is built as the driver builds it). <loss>: SshSquared, WeightedSum(u),
# Misfit(ssh) or RegionIntegral(ssh) (scripts/ad/ADPolaris.jl, sw_losses).
# Output variables: dJdLayerThickness (nVertLevels, nCells; initial h with the
# ssh moved consistently), dJdNormalVelocity (nVertLevels, nEdges), one
# dJd<parameter> per exposed parameter (viscDel2, viscDel4, windStress,
# manufactured), the cell/edge coordinates and areaCell, the final ssh; global
# attributes J, nsteps, dt, loss, backend, seconds.
using Printf
using Enzyme
using Checkpointing
using NCDatasets
using UnstructuredOceans
import KernelAbstractions as KA

const DIR, BK = ARGS[1], ARGS[2]
const NSTEPS, NSNAPS = parse(Int, ARGS[3]), parse(Int, ARGS[4])
const LOSS, OUT = ARGS[5], ARGS[6]
if BK == "cuda"
    using CUDA
end
const backend = BK == "cuda" ? CUDA.CUDABackend() : KA.CPU()

include(joinpath(@__DIR__, "ADPolaris.jl"))
using .ADPolaris

m0 = build(DIR; backend=backend)
losses = Dict(sw_losses(m0, NSTEPS))
haskey(losses, LOSS) || error("loss $LOSS not one of $(keys(losses))")
J, dm, s = run_adjoint(m0, NSTEPS, losses[LOSS]; nsnaps=NSNAPS)
@printf("%s: J = %.15e after %d steps (%.1f s, %s)\n", LOSS, J, NSTEPS, s, BK)

mfin = deepcopy(m0)
for _ in 1:NSTEPS; ocn_step!(mfin); end

C = m0.Mesh.HorzMesh.PrimaryCells; E = m0.Mesh.HorzMesh.Edges
rm(OUT; force=true)
NCDataset(OUT, "c") do ds
    ds.attrib["J"] = J; ds.attrib["loss"] = LOSS; ds.attrib["nsteps"] = NSTEPS
    ds.attrib["nsnaps"] = NSNAPS; ds.attrib["dt"] = host(m0.dt)[1]
    ds.attrib["backend"] = BK; ds.attrib["seconds"] = s; ds.attrib["source"] = abspath(DIR)
    defVar(ds, "xCell", host(C.xᶜ), ("nCells",)); defVar(ds, "yCell", host(C.yᶜ), ("nCells",))
    defVar(ds, "zCell", host(C.zᶜ), ("nCells",)); defVar(ds, "areaCell", host(C.areaCell), ("nCells",))
    defVar(ds, "xEdge", host(E.xᵉ), ("nEdges",)); defVar(ds, "yEdge", host(E.yᵉ), ("nEdges",))
    defVar(ds, "zEdge", host(E.zᵉ), ("nEdges",))
    defVar(ds, "sshFinal", host(mfin.Prog.ssh[end]), ("nCells",))
    for c in sw_controls(m0)
        g = control_grad(dm, c)
        if c.kind === :h
            defVar(ds, "dJdLayerThickness", g, ("nVertLevels", "nCells"))
        elseif c.kind === :u
            defVar(ds, "dJdNormalVelocity", g, ("nVertLevels", "nEdges"))
        else
            name = "dJd" * String(c.key)
            defVar(ds, name, g, ("n_" * String(c.key),))
            ds[name].attrib["value"] = vec(ADPolaris.control_value(m0, c))
            @printf("  dJ/d%-12s %s\n", c.key, length(g) <= 8 ? string(g) :
                    @sprintf("field, max|g| %.3e", maximum(abs, g)))
        end
    end
end
println("wrote $OUT")
