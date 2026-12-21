# Sensitivity maps from scripts/ad/polaris_adjoint.jl output: dJ/d(initial h) on
# cells and dJ/d(initial u) on edges, planar (x, y in km) or sphere (longitude,
# latitude), diverging colour scale symmetric about zero.
#
#   julia --project=<env with CairoMakie, NCDatasets> scripts/ad/plot_sensitivity.jl <sens.nc> <out.png> [title]
using CairoMakie
using NCDatasets

const IN, OUT = ARGS[1], ARGS[2]
const TITLE = length(ARGS) >= 3 ? ARGS[3] : basename(IN)

ds = NCDataset(IN)
coords(x, y, z) = maximum(abs, z) > 0 ?
    (mod.(atand.(y, x) .+ 180, 360) .- 180, asind.(z ./ sqrt.(x .^ 2 .+ y .^ 2 .+ z .^ 2)),
     "longitude [°]", "latitude [°]") :
    (x ./ 1e3, y ./ 1e3, "x [km]", "y [km]")
xc, yc, xl, yl = coords(ds["xCell"][:], ds["yCell"][:], ds["zCell"][:])
xe, ye, _, _ = coords(ds["xEdge"][:], ds["yEdge"][:], ds["zEdge"][:])
gh = ds["dJdLayerThickness"][1, :]
gu = ds["dJdNormalVelocity"][1, :]
J = ds.attrib["J"]; loss = ds.attrib["loss"]; n = ds.attrib["nsteps"]; dt = ds.attrib["dt"]
close(ds)

fig = Figure(size=(1200, 520))
Label(fig[0, 1:4], "$TITLE: $loss after $n steps (dt = $(dt) s), J = $(round(J; sigdigits=6))",
      fontsize=16)
for (i, (x, y, g, what)) in enumerate(((xc, yc, gh, "∂J/∂h₀ (cells)"), (xe, ye, gu, "∂J/∂u₀ (edges)")))
    ax = Axis(fig[1, 2i - 1]; title=what, xlabel=xl, ylabel=yl, aspect=DataAspect())
    lim = max(maximum(abs, g), floatmin())
    sc = scatter!(ax, x, y; color=g, colormap=:balance, colorrange=(-lim, lim),
                  markersize=length(x) > 20000 ? 2 : length(x) > 3000 ? 4 : 7)
    Colorbar(fig[1, 2i], sc)
end
save(OUT, fig)
println("wrote $OUT")
