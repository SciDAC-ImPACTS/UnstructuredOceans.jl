# Tracer sensitivity maps from scripts/ad/tracer_adjoint.jl output: initial and
# final tracer with the region, and the adjoint tracer (∂J/∂φ₀ per unit volume);
# sphere: longitude-latitude of the (single) layer; planar vertical slices
# (merry_go_round): x against depth.
#
#   julia --project=<env with CairoMakie, NCDatasets> scripts/ad/plot_tracer_sensitivity.jl <sens.nc> <out.png> [title]
using CairoMakie
using NCDatasets

const IN, OUT = ARGS[1], ARGS[2]
const TITLE = length(ARGS) >= 3 ? ARGS[3] : basename(IN)

ds = NCDataset(IN)
x = ds["xCell"][:]; y = ds["yCell"][:]; z = ds["zCell"][:]
sphere = maximum(abs, z) > 0
depth = ds["layerDepth"][:, :]
nV, nC = size(depth)
fields = [("tracer, initial", ds["tracerInitial"][:, :], :viridis, false),
          ("tracer, final", ds["tracerFinal"][:, :], :viridis, false),
          ("region weight", ds["regionWeight"][:, :], :viridis, false),
          ("∂J/∂φ₀ per unit volume", ds["dJdTracerPerVolume"][:, :], :balance, true)]
J = ds.attrib["J"]; loss = ds.attrib["loss"]; n = ds.attrib["nsteps"]; dt = ds.attrib["dt"]
tr = ds.attrib["tracer"]
close(ds)

if sphere
    px = mod.(atand.(y, x) .+ 180, 360) .- 180
    py = asind.(z ./ sqrt.(x .^ 2 .+ y .^ 2 .+ z .^ 2))
    xl, yl = "longitude [°]", "latitude [°]"
    get(f) = f[1, :]
    ms = nC > 20000 ? 2 : nC > 3000 ? 4 : 7
else
    # vertical slice: x against depth, every layer of every cell (one row of cells
    # per y is enough: take the cells of the smallest y)
    sel = findall(y .<= minimum(y) + 1e-6 * (maximum(y) - minimum(y) + 1))
    px = repeat(x[sel]', nV, 1)[:]; py = -depth[:, sel][:]
    xl, yl = "x [m]", "z [m]"
    get(f) = f[:, sel][:]
    ms = 6
end

fig = Figure(size=(1400, 900))
Label(fig[0, 1:4], "$TITLE: $loss of $tr after $n steps (dt = $(dt) s), J = $(round(J; sigdigits=6))",
      fontsize=16)
for (i, (what, f, cmap, sym)) in enumerate(fields)
    r, c = divrem(i - 1, 2)
    ax = Axis(fig[r + 1, 2c + 1]; title=what, xlabel=xl, ylabel=yl)
    v = get(f)
    # symmetric (sensitivity) panels: colour range at the 98th percentile of |v|,
    # so that a few cells at limiter kinks (FCT) do not hide the pattern; values
    # beyond it are drawn in the end colours (clipped count in the title)
    lim = max(maximum(abs, v), floatmin())
    ttl = what
    if sym
        a = sort(abs.(vec(v))); q = a[clamp(ceil(Int, 0.98 * length(a)), 1, length(a))]
        if q > 0 && q < lim / 3
            ttl = "$what (clipped at ±$(round(q; sigdigits=2)): $(count(>(q), a)) cells, max $(round(lim; sigdigits=2)))"
            lim = q
        end
    end
    ax.title = ttl
    cr = sym ? (-lim, lim) : (minimum(v), max(maximum(v), minimum(v) + 1e-12))
    sc = scatter!(ax, px, py; color=v, colormap=cmap, colorrange=cr, markersize=ms, marker=:rect,
                  highclip=sym ? last(Makie.to_colormap(cmap)) : nothing,
                  lowclip=sym ? first(Makie.to_colormap(cmap)) : nothing)
    Colorbar(fig[r + 1, 2c + 2], sc)
end
save(OUT, fig)
println("wrote $OUT")
