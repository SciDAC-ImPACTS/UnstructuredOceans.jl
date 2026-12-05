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
              nactive=None):
    """Two columns at x = -dx/2, +dx/2. ztilde_bot, ps, bottom_depth are
    (2,) arrays; T/S piecewise linear in z~ with horizontal gradients."""
    znodes = np.array([0.0, -48.0, -144.0, -288.0, -576.0])
    tmid = np.array([22.0, 20.0, 14.0, 8.0, 5.0])
    smid = np.array([35.6, 35.4, 35.0, 34.8, 34.75])
    xs = np.array([-0.5 * dx, 0.5 * dx]) / 1e3  # km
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
        zt_int = np.linspace(ztop, ztilde_bot[c], na + 1)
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
        },
        attrs={'dx': dx, 'name': name},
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
