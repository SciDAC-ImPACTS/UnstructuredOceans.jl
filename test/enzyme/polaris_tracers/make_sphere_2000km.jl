# Make test/enzyme/polaris_tracers/sphere_2000km (test_Enzyme_polaris_tracers.jl)
# from the icosahedral 2000 km Polaris inputs of test/enzyme/polaris_sw/geo_2000km:
# the same mesh with a cosine_bell-like state: one layer of 300 m at rest, ssh 0,
# solid-body rotation about an axis tilted by 45° (period 12 days), Debug1 = cosine
# bell on 0, Debug2 = 0.1 + 0.9 x cosine bell (another centre), Debug3 = -0.8 Debug2²
# + 0.9 (the correlated pair of sphere_transport), T = 15, S = 35.
#   julia --project=<env with NCDatasets> make_sphere_2000km.jl <geo_2000km dir> <out dir>
using NCDatasets
src = ARGS[1]; dst = ARGS[2]
mkpath(dst)
cp(joinpath(src, "mesh.nc"), joinpath(dst, "mesh.nc"); force=true)
cp(joinpath(src, "init.nc"), joinpath(dst, "init.nc"); force=true)
cp(joinpath(src, "vert_coord.nc"), joinpath(dst, "vert_coord.nc"); force=true)
chmod(joinpath(dst, "init.nc"), 0o660); chmod(joinpath(dst, "vert_coord.nc"), 0o660)
H = 300.0
NCDataset(joinpath(dst, "vert_coord.nc"), "a") do ds
    ds["BottomGeomDepth"][:] = fill(H, size(ds["BottomGeomDepth"]))
    ds["RefPseudoThickness"][:, :] = fill(H, size(ds["RefPseudoThickness"]))
end
m = NCDataset(joinpath(dst, "mesh.nc"))
R = m.attrib["sphere_radius"]
latC = m["LatCell"][:]; lonC = m["LonCell"][:]
latE = m["LatEdge"][:]; lonE = m["LonEdge"][:]; ang = m["AngleEdge"][:]
close(m)
u0 = 2π * R / (12 * 86400); α = π / 4
u = @. u0 * (cos(latE) * cos(α) + sin(latE) * cos(lonE) * sin(α))
v = @. -u0 * sin(lonE) * sin(α)
un = @. u * cos(ang) + v * sin(ang)
gc(lat1, lon1, lat2, lon2) = acos(clamp(sin(lat1) * sin(lat2) + cos(lat1) * cos(lat2) * cos(lon1 - lon2), -1, 1))
bell(lat0, lon0, rb) = [(r = gc(latC[i], lonC[i], lat0, lon0); r < rb ? 0.5 * (1 + cos(π * r / rb)) : 0.0) for i in eachindex(latC)]
d1 = bell(0.0, π, 0.5)
d2 = 0.1 .+ 0.9 .* bell(π / 6, π / 2, 0.6)
d3 = -0.8 .* d2 .^ 2 .+ 0.9
nC = length(latC)
NCDataset(joinpath(dst, "init.nc"), "a") do ds
    ds["NormalVelocity"][1, :, 1] = un
    ds["NormalVelocity"].attrib["units"] = "m s-1"
    for k in ("PseudoThickness", "layerThickness", "restingThickness")
        ds[k][1, :, 1] = fill(H, nC)
    end
    ds["SshCell"][:, 1] = zeros(nC)
    ds["GeomZMid"][1, :, 1] = fill(-H / 2, nC)
    ds["GeomZInterface"][1, :, 1] = zeros(nC); ds["GeomZInterface"][2, :, 1] = fill(-H, nC)
    ds["Temperature"][1, :, 1] = fill(15.0, nC); ds["Salinity"][1, :, 1] = fill(35.0, nC)
    for k in ("velocityZonal", "velocityMeridional")
        haskey(ds, k) && (ds[k][1, :, 1] = zeros(nC))
    end
    for (name, x) in (("Debug1", d1), ("Debug2", d2), ("Debug3", d3))
        v = defVar(ds, name, Float64, ("NVertLayers", "NCells", "time"))
        v[1, :, 1] = x
        v.attrib["units"] = "1"; v.attrib["long_name"] = "debug tracer $(name[end])"
    end
end
println("wrote $dst: nCells $nC, max|u| $(maximum(abs, un)), D1 cells > 0: $(count(>(0), d1)), D2 cells > 0.1: $(count(>(0.1), d2))")
