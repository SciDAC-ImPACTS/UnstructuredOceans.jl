# Milestone 3 standalone-physics tests. Run from a scratch directory:
#   julia --project=<repo>/examples <repo>/test/ocn/omega_m3/runtests_m3.jl [eos tridiag vertcoord vertmix pgrad enzyme]
# The oracle files (eos_gsw.nc, pgrad_*.nc) are produced by make_oracles.py.
using Test
const M3_ALL = ["eos", "tridiag", "vertcoord", "vertmix", "pgrad", "enzyme"]
# ARGS select subsets only when this file is the script being run; when it is
# included (e.g. from test/runtests.jl) ARGS belong to the caller.
sel = (abspath(PROGRAM_FILE) == (@__FILE__) && !isempty(ARGS)) ? ARGS : M3_ALL
@testset "Omega M3 standalone physics" begin
    "eos" in sel       && include(joinpath(@__DIR__, "test_eos.jl"))
    "tridiag" in sel   && include(joinpath(@__DIR__, "test_tridiag.jl"))
    "vertcoord" in sel && include(joinpath(@__DIR__, "test_vertcoord.jl"))
    "vertmix" in sel   && include(joinpath(@__DIR__, "test_vertmix.jl"))
    "pgrad" in sel     && include(joinpath(@__DIR__, "test_pgrad.jl"))
    "enzyme" in sel    && include(joinpath(@__DIR__, "test_enzyme_m3.jl"))
end
