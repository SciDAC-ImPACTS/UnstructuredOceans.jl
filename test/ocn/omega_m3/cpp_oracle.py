"""
Evaluate Omega's own C++ PGrad (omega_pgrad_oracle/libomegapgrad.so, built by omega_pgrad_oracle/build.sh
from Omega e17561c's PGrad.h/PGrad.cpp/PGradRecon.h/PGradFiniteVolume.h) on
every pgrad_<case>.nc written by make_oracles.py, and add to each file

  HPGACenteredCpp            Omega PressureGradCentered
  HPGAFiniteVolumeCpp        Omega PressureGradFiniteVolume, QuadraturePoints=2
  HPGAFiniteVolumeCpp_q{1,3,4}   same with 1, 3, 4 quadrature points
  DeltaZFixedPCpp            the column scan's fixed-pressure height difference
  attrs kdeep_cpp, kbot_cpp  the anchor layer Omega's findLayerForPress picks

The C++ sees exactly the inputs Polaris' finite_volume.py works from:
PressureInterfacePolaris, PressureMid, GeomZInterface, Temperature, Salinity
and the gsw SpecVol / SpecVolDCt / SpecVolDSa / SpecVolDP. Inactive layers
are passed as NaN, so any out-of-range read would show up in the result.

Usage: python3 cpp_oracle.py <dir with pgrad_*.nc> [path/to/libomegapgrad.so]
"""
import ctypes
import glob
import os
import sys

import numpy as np
import xarray as xr

outdir = sys.argv[1]
lib_path = sys.argv[2] if len(sys.argv) > 2 else os.path.join(
    os.path.dirname(os.path.abspath(__file__)), 'omega_pgrad_oracle', 'libomegapgrad.so')
lib = ctypes.CDLL(lib_path)
dp = np.ctypeslib.ndpointer(dtype=np.float64, flags='C_CONTIGUOUS')
ip = np.ctypeslib.ndpointer(dtype=np.int32, flags='C_CONTIGUOUS')
lib.omega_pgrad.restype = ctypes.c_int
lib.omega_pgrad.argtypes = ([ctypes.c_int] * 4 + [dp] * 9 + [ip] * 3 + [dp]
                            + [dp] * 3 + [ip])


def run(ds, nq):
    f = lambda v: np.ascontiguousarray(ds[v].values, dtype=np.float64)
    ncells, nlev = ds.sizes['nCells'], ds.sizes['nVertLevels']
    assert ncells == 2
    tc = np.zeros((1, nlev))
    tf = np.zeros((1, nlev))
    dz = np.zeros((1, nlev + 1))
    kdeep = np.zeros(1, dtype=np.int32)
    lib.omega_pgrad(
        ncells, 1, nlev, nq, f('PressureMid'), f('PressureInterfacePolaris'),
        f('GeomZInterface'), f('SpecVol'), f('SpecVolDCt'), f('SpecVolDSa'),
        f('SpecVolDP'), f('Temperature'), f('Salinity'),
        np.zeros(2, dtype=np.int32),
        np.ascontiguousarray(ds.MaxLayerCell.values.astype(np.int32) - 1),
        np.array([0, 1], dtype=np.int32), np.array([float(ds.attrs['dx'])]),
        tc, tf, dz, kdeep)
    kbot = int(ds.MaxLayerCell.values.min()) - 1
    # outside the edge's active layers Omega leaves Tend untouched; mark NaN
    # like the Python oracle
    for a in (tc, tf):
        a[0, kbot + 1:] = np.nan
    dz[0, kbot + 2:] = np.nan
    return tc[0], tf[0], dz[0], int(kdeep[0]), kbot


for path in sorted(glob.glob(os.path.join(outdir, 'pgrad_*.nc'))):
    with xr.open_dataset(path) as src:
        ds = src.load()
    if 'PressureInterfacePolaris' not in ds:
        print(f'{path}: no PressureInterfacePolaris (old-format file), skipped')
        continue
    tc, tf, dz, kdeep, kbot = run(ds, 2)
    ds['HPGACenteredCpp'] = (('nVertLevels',), tc)
    ds['HPGAFiniteVolumeCpp'] = (('nVertLevels',), tf)
    ds['DeltaZFixedPCpp'] = (('nVertLevelsP1',), dz)
    for nq in (1, 3, 4):
        ds[f'HPGAFiniteVolumeCpp_q{nq}'] = (('nVertLevels',), run(ds, nq)[1])
    ds.attrs['kdeep_cpp'] = kdeep
    ds.attrs['kbot_cpp'] = kbot
    ds.to_netcdf(path + '.tmp')
    os.replace(path + '.tmp', path)
    k = slice(0, kbot + 1)
    scale = np.nanmax(np.abs(ds.HPGAFiniteVolume.values[k]))
    dfv = np.nanmax(np.abs(tf[k] - ds.HPGAFiniteVolume.values[k]))
    dce = np.nanmax(np.abs(tc[k] - ds.HPGACentered.values[k]))
    print(f'{os.path.basename(path):40s} kbot={kbot:2d} kdeep={kdeep:2d} '
          f'(expected {ds.attrs.get("kdeep_expected", "-")}) '
          f'max|FV|={scale:.3e} |FV cpp-py|={dfv:.3e} (rel {dfv/scale:.2e}) '
          f'|centered cpp-py|={dce:.3e}')
