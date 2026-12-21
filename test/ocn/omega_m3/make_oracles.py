"""
Generate reference data for the milestone-3 Julia tests (test/ocn/omega_m3/).

1. eos_gsw.nc: GSW-C (gsw-python) specific volume and first derivatives on the
   6x6x6 (Sa, Ct, P) grid of Omega's EosTest.cpp.
2. pgrad_<case>.nc: two-column states in the style of Polaris'
   horiz_press_grad task, with the HPGA computed by Polaris' own Python
   implementations (centered: hpga_from_shift(centered_shift(ds)); finite
   volume: finite_volume_hpga(ds, dx, order=2)).

Run with the Polaris pixi environment, e.g.

    /pscratch/sd/s/snarayan/polaris_julia/pixi-env/.pixi/envs/default/bin/python3 \
        make_oracles.py <outdir>
"""
import sys

import gsw
import numpy as np
import xarray as xr

from polaris.ocean.vertical.ztilde import pressure_from_z_tilde
from polaris.tasks.ocean.horiz_press_grad import eos_expansion
from polaris.tasks.ocean.horiz_press_grad import finite_volume as fv

Gravity = 9.80665
RhoSw = 1026.0

outdir = sys.argv[1] if len(sys.argv) > 1 else '.'

# ---------------------------------------------------------------- EOS oracle
sa = np.array([0.0, 5.0, 20.0, 30.0, 35.0, 38.5])
ct = np.array([-2.0, 0.0, 4.0, 10.0, 25.0, 35.0])
pdb = np.array([0.0, 100.0, 1000.0, 4000.0, 8000.0, 10000.0])
S, T, P = np.meshgrid(sa, ct, pdb, indexing='ij')
sv = gsw.specvol(S, T, P)
dsa, dct, dp = gsw.specvol_first_derivatives(S, T, P)
xr.Dataset(
    {
        'Sa': (('n',), S.ravel()),
        'Ct': (('n',), T.ravel()),
        'Pdbar': (('n',), P.ravel()),
        'specvol': (('n',), sv.ravel()),
        'dSa': (('n',), dsa.ravel()),
        'dCt': (('n',), dct.ravel()),
        'dP_per_Pa': (('n',), dp.ravel()),
    }
).to_netcdf(f'{outdir}/eos_gsw.nc')


# ------------------------------------------------------------ PGrad oracles
def piecewise(z, znodes, vals):
    # znodes decreasing (0 .. -576); np.interp needs increasing x
    return np.interp(z, znodes[::-1], vals[::-1])


def make_case(name, dx, nlev, ztilde_bot, ps, bottom_depth, tgrad, sgrad,
              nactive=None, zt_ints=None, attrs=None, ssh=None):
    """Two columns at x = -dx/2, +dx/2. ztilde_bot, ps, bottom_depth are
    (2,) arrays; T/S piecewise linear in z~ with horizontal gradients.
    zt_ints: optional explicit z~ interfaces per column (overrides
    ztilde_bot/nactive; zt_ints[c][0] must equal -ps[c]/(RhoSw*Gravity)).
    ssh: optional target geometric sea-surface heights; if given,
    bottom_depth is replaced by the depth that yields them."""
    bottom_depth = np.array(bottom_depth, dtype=float)
    znodes = np.array([0.0, -48.0, -144.0, -288.0, -576.0])
    tmid = np.array([22.0, 20.0, 14.0, 8.0, 5.0])
    smid = np.array([35.6, 35.4, 35.0, 34.8, 34.75])
    xs = np.array([-0.5 * dx, 0.5 * dx]) / 1e3  # km
    if zt_ints is not None:
        nactive = [len(z) - 1 for z in zt_ints]
    nactive = nactive or [nlev, nlev]

    h = np.full((2, nlev), np.nan)
    temp = np.full((2, nlev), np.nan)
    salt = np.full((2, nlev), np.nan)
    pint = np.full((2, nlev + 1), np.nan)
    pmid = np.full((2, nlev), np.nan)
    specvol = np.full((2, nlev), np.nan)
    zint = np.full((2, nlev + 1), np.nan)
    for c in range(2):
        na = nactive[c]
        ztop = -ps[c] / (RhoSw * Gravity)
        if zt_ints is None:
            zt_int = np.linspace(ztop, ztilde_bot[c], na + 1)
        else:
            zt_int = np.asarray(zt_ints[c], dtype=float)
            assert zt_int[0] == ztop and np.all(np.diff(zt_int) < 0)
        h[c, :na] = zt_int[:-1] - zt_int[1:]
        zt_mid = 0.5 * (zt_int[:-1] + zt_int[1:])
        # layer values: point values at mid z~ (a valid, smooth state)
        temp[c, :na] = piecewise(zt_mid, znodes, tmid + np.array(tgrad) * xs[c])
        salt[c, :na] = piecewise(zt_mid, znodes, smid + np.array(sgrad) * xs[c])
        # Omega VertCoord::computePressure
        inc = Gravity * RhoSw * h[c, :na]
        acc = np.cumsum(inc)
        pint[c, 0] = ps[c]
        pint[c, 1:na + 1] = ps[c] + acc
        pmid[c, :na] = ps[c] + acc - 0.5 * inc
        specvol[c, :na] = gsw.specvol(salt[c, :na], temp[c, :na],
                                      pmid[c, :na] * 1e-4)
        # Omega VertCoord::computeGeomZHeight (bottom-up)
        dz = RhoSw * specvol[c, :na] * h[c, :na]
        if ssh is not None:
            bottom_depth[c] = np.sum(dz) - ssh[c]
        zint[c, na] = -bottom_depth[c]
        zint[c, :na] = -bottom_depth[c] + np.cumsum(dz[::-1])[::-1]

    ds = xr.Dataset(
        {
            'temperature': (('Time', 'nCells', 'nVertLevels'), temp[None]),
            'salinity': (('Time', 'nCells', 'nVertLevels'), salt[None]),
            'pressure': (('Time', 'nCells', 'nVertLevels'), pmid[None]),
            'SpecVol': (('Time', 'nCells', 'nVertLevels'), specvol[None]),
            'PseudoThickness': (('Time', 'nCells', 'nVertLevels'), h[None]),
            'GeomZInterface': (('Time', 'nCells', 'nVertLevelsP1'), zint[None]),
            'ZTildeInterface': (('Time', 'nCells', 'nVertLevelsP1'),
                                (-pint / (RhoSw * Gravity))[None]),
            'maxLevelCell': (('nCells',), np.array(nactive, dtype=np.int32)),
        }
    )
    centered = fv.hpga_from_shift(fv.centered_shift(ds), dx)
    finite = fv.finite_volume_hpga(ds, dx, order=2)
    # the exact inputs Polaris' finite-volume code works from
    pint_polaris = pressure_from_z_tilde(ds.ZTildeInterface).isel(Time=0).values
    coeffs = eos_expansion.specvol_coefficients(
        ds.temperature, ds.salinity, ds.pressure).isel(Time=0)

    out = xr.Dataset(
        {
            'PseudoThickness': (('nCells', 'nVertLevels'), h),
            'Temperature': (('nCells', 'nVertLevels'), temp),
            'Salinity': (('nCells', 'nVertLevels'), salt),
            'SurfacePressure': (('nCells',), np.asarray(ps, dtype=float)),
            'BottomGeomDepth': (('nCells',), np.asarray(bottom_depth, float)),
            'MaxLayerCell': (('nCells',), np.array(nactive, dtype=np.int32)),
            'PressureInterface': (('nCells', 'nVertLevelsP1'), pint),
            'PressureMid': (('nCells', 'nVertLevels'), pmid),
            'SpecVol': (('nCells', 'nVertLevels'), specvol),
            'GeomZInterface': (('nCells', 'nVertLevelsP1'), zint),
            'HPGACentered': (('nVertLevels',),
                             np.asarray(centered.values).reshape(-1)),
            'HPGAFiniteVolume': (('nVertLevels',),
                                 np.asarray(finite.values).reshape(-1)),
            'PressureInterfacePolaris': (('nCells', 'nVertLevelsP1'),
                                         pint_polaris),
            'SpecVolDCt': (('nCells', 'nVertLevels'),
                           coeffs.alpha_theta.values),
            'SpecVolDSa': (('nCells', 'nVertLevels'), coeffs.alpha_s.values),
            'SpecVolDP': (('nCells', 'nVertLevels'), coeffs.alpha_p.values),
        },
        attrs={'dx': dx, 'name': name, **(attrs or {})},
    )
    out.to_netcdf(f'{outdir}/pgrad_{name}.nc')
    print(name, 'centered', out.HPGACentered.values[:4],
          'fv', out.HPGAFiniteVolume.values[:4])


zero5 = [0.0] * 5
dx = 1000.0
nlev = 24
# temperature_gradient / salinity_gradient analogues (level layers)
make_case('temperature_gradient', dx, nlev, [-576.0, -576.0], [0.0, 0.0],
          [500.0, 500.0], [3.0, 1.0, 0.3, 0.2, 0.1], zero5)
make_case('salinity_gradient', dx, nlev, [-576.0, -576.0], [0.0, 0.0],
          [500.0, 500.0], zero5, [0.8, 0.5, 0.3, 0.2, 0.1])
# surface_pressure_gradient analogue: 8.99e3 Pa/km about 8.99e5 Pa
ps = [8.99e5 - 0.5 * 8.99e3, 8.99e5 + 0.5 * 8.99e3]
make_case('surface_pressure_gradient', dx, nlev, [-576.0, -576.0], ps,
          [500.0, 500.0], [3.0, 1.0, 0.3, 0.2, 0.1], zero5)
# ztilde_gradient analogue, steeper tilt (10 m/km) and a T gradient so the
# matched-pressure lookup crosses layers
make_case('ztilde_gradient', dx, nlev, [-576.0 - 5.0, -576.0 + 5.0],
          [0.0, 0.0], [500.0, 500.0], [3.0, 1.0, 0.3, 0.2, 0.1],
          [0.8, 0.5, 0.3, 0.2, 0.1])
# bathymetry step: different numbers of active layers
make_case('bathymetry_step', dx, nlev, [-576.0, -528.0], [0.0, 0.0],
          [500.0, 460.0], [3.0, 1.0, 0.3, 0.2, 0.1], zero5,
          nactive=[24, 22])


# ------------------------------------------------- steep-slope cases (e17561c)
# Floors several layers apart in pressure at the edge's deepest interface
# KBot+1 (0-based KBot = min(MaxLayerCell) - 1): the shallower column's floor
# lies in the deeper column's layer KDeep < KBot, so Omega's anchor
# (bbdf6170cc) compares the shallower floor with the deeper column's own
# interface KDeep+1, then carries the anchor down to KBot+1 with the
# matched-pressure integrand. Offsets of 2.5 and 3.5 layers give KDeep =
# KBot-2 and KBot-3. Both T and S vary horizontally so every integral is
# non-trivial.
tg = [3.0, 1.0, 0.3, 0.2, 0.1]
sg = [0.8, 0.5, 0.3, 0.2, 0.1]


def zstar_case(name, offset_layers, deep_cell):
    """z-star-like: 24 layers in each column, stretched uniformly from the
    surface to the column's own floor; deep floor at z~ = -576 (24 m layers),
    shallow floor offset_layers deep-column layers above it."""
    bots = [-576.0, -576.0]
    bots[1 - deep_cell] = -576.0 + 24.0 * offset_layers
    depth = [500.0, 500.0]
    depth[1 - deep_cell] = 500.0 + bots[1 - deep_cell] + 576.0
    kdeep = int(np.floor(-bots[1 - deep_cell] / 24.0))
    make_case(name, dx, nlev, bots, [0.0, 0.0], depth, tg, sg, ssh=[0.0, 0.0],
              attrs={'kdeep_expected': kdeep, 'kbot': nlev - 1,
                     'layout': 'zstar', 'deep_cell': deep_cell})


def zlevel_case(name, ssh_layers, deep_cell):
    """z-level-like: 24 m levels; one column has a thick top layer
    (24 + ssh_layers*24 m, as when a surface-height offset is absorbed in the
    top layer), 24 m levels beneath it, 20 layers and a 14 m partial bottom
    cell; the other has 24 full 24 m layers to 576 m. At interface 20
    (= KBot+1) the 24-layer column is the shallower one in pressure, and its
    interface lies in the other column's layer KBot - floor(ssh_layers).
    Both columns get the same geometric SSH (see below), so the offset is
    carried by the bathymetry rather than by a barotropic gradient."""
    ssh = 24.0 * ssh_layers
    zt_deep = np.concatenate([[0.0], -(ssh + 24.0 * np.arange(1, 20)),
                              [-(ssh + 24.0 * 19 + 14.0)]])
    zt_flat = -24.0 * np.arange(25)
    zt = [None, None]
    zt[deep_cell] = zt_deep
    zt[1 - deep_cell] = zt_flat
    depth = [576.0, 576.0]
    depth[deep_cell] = 24.0 * 19 + 14.0
    kdeep = int(np.floor((480.0 - ssh) / 24.0))
    make_case(name, dx, nlev, None, [0.0, 0.0], depth, tg, sg, zt_ints=zt,
              ssh=[0.0, 0.0], attrs={'kdeep_expected': kdeep, 'kbot': 19,
                     'layout': 'zlevel', 'deep_cell': deep_cell})


zstar_case('steep_zstar_2', 2.5, deep_cell=0)
zstar_case('steep_zstar_3', 3.5, deep_cell=1)
zlevel_case('steep_zlevel_2', 2.5, deep_cell=0)
zlevel_case('steep_zlevel_3', 3.5, deep_cell=1)
# Every steep case has the same geometric sea-surface height (0) in both
# columns (bottom depth derived from the column's own sum of rho0*alpha*h), so
# its HPGA is the baroclinic part the anchor and recurrence are responsible
# for, rather than a barotropic SSH contrast.
# terrain-following over a very steep slope: floors 11 layers apart
zstar_case('steep_zstar_11', 11.5, deep_cell=1)
