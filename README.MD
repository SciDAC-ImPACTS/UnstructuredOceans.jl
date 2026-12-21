# `UnstructuredOceans.jl`: a differentiable, performance-portable ocean dynamical core

[![Docs](https://img.shields.io/badge/docs-stable-blue.svg)](https://SciDAC-ImPACTS.github.io/UnstructuredOceans.jl/)
[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.7493065.svg)](https://doi.org/10.5281/zenodo.7493065)

An ocean model capable of running on irregular, non-rectilinear, TRiSK-based meshes. Inspired by MPAS-Ocean in Fortran and Omega in C++.

## Quickstart

```bash
git clone https://github.com/SciDAC-ImPACTS/UnstructuredOceans.jl UnstructuredOceans.jl
cd UnstructuredOceans.jl
julia --project=. -e 'using Pkg; Pkg.instantiate()'
julia --project=examples -e 'using Pkg; Pkg.instantiate()'   # examples, GPU (CUDA) and AD
```

Run the wind-driven barotropic gyre example (a verification case) on the CPU,
or append `cuda` to run on an NVIDIA GPU. On first use `run.sh` generates the
10 km mesh and initial state with [Polaris](https://github.com/E3SM-Project/polaris)
(set `POLARIS_LOAD_SCRIPT` to your `load_polaris_*.sh` if `python` cannot import
`polaris`), writes `examples/barotropic_gyre/10km/config.yml`, and runs the
730-day spin-up:

```bash
bash examples/barotropic_gyre/run.sh
bash examples/barotropic_gyre/run.sh cuda
```

Once the inputs exist, the driver can also be run directly:

```bash
julia --project=examples src/driver/mpas_ocean.jl examples/barotropic_gyre/10km/config.yml
julia --project=examples src/driver/mpas_ocean.jl examples/barotropic_gyre/10km/config.yml cuda
```

## Features

- **Unstructured grids** — TRiSK discretization on MPAS Voronoi meshes.
- **Performance portable** — one KernelAbstractions.jl kernel set runs on CPU and
  on NVIDIA (CUDA), AMD (ROCm), and Intel (oneAPI) GPUs, selected at runtime via
  package extensions.
- **Differentiable** — forward- and checkpointed reverse-mode gradients via
  Enzyme.jl and Checkpointing.jl, validated against finite differences.

## Omega and Polaris configurations

The model also runs the configurations of
[Omega](https://github.com/E3SM-Project/Omega), E3SM's C++/Kokkos ocean model,
as set up by E3SM's test system [Polaris](https://github.com/E3SM-Project/polaris).
It reads Omega's `omega.yml` and input files and writes Omega-named output, so
Polaris can run it through a stand-in `omega.exe` and apply its own analysis.
Validation details and every number below: [docs/src/validation.md](docs/src/validation.md).

- **Coverage.** All 56 Omega-supported Polaris tasks: shallow water
  (manufactured solution, geostrophic, barotropic gyre), tracer transport
  (merry-go-round, cosine bell, sphere transport), single columns, pressure
  gradient, barotropic and baroclinic channels, seamount, overflow, KPP and
  surface-forcing columns, mixed-layer eddies, and the realistic global
  QU240 / u-oi240 oceans. Steppers: Forward-Backward, RK4 and split-explicit
  (single-layer and multilayer) and unsplit RK2 (single-layer). The Polaris suite, analysis
  steps included, passes with the Julia model.
- **Agreement with Omega** (develop `0e560b5d30`). On the CPU the Julia model is
  bitwise identical to Omega in 40 of the 56 tasks and within 2e-9 in all 56;
  the rest use the legacy single-layer and prescribed-velocity code paths.
- **GPU.** Every configuration runs on one NVIDIA GPU from the same source
  (CUDA.jl). On an A100, single-layer cases run 2–25× faster per step than
  Omega's own GPU build; the 3-D kernels are restructured for the GPU
  (QU240, 60 levels, RK4: 14.2 ms/step; Omega on the A100: 11.9 ms/step).
- **Gradients.** Whole-run reverse mode (Revolve checkpointing) and forward mode
  for all steppers, with respect to the initial state and the model parameters
  (viscosity, wind stress, vertical mixing, KPP, drag, surface fluxes, EOS),
  on the CPU and the GPU. Checked with Taylor, forward/reverse dot and
  CPU-vs-GPU tests. A whole-run GPU adjoint of the overflow (16 steps) or QU240
  (3 split-explicit steps) takes 1.4 s and 1.2 s after compilation
  (the first call compiles for about 23 and 65 minutes; about 12 and 17 minutes
  with the follow-up PR #29).
  `Advection: FCTDerivative: Band` gives flux-limited tracer gradients that agree
  between CPU and GPU (3e-9 on overflow), with GPU forward/reverse dot tests at
  1e-14. A KPP parameter calibration and QU240 sensitivity maps are in the
  follow-up PR #30.
- **Not included.** MPI decomposition (one node or one GPU per run), tracer
  del2/del4 diffusion, frazil ice (separate branch).

## Acknowledgement
This material is based upon work supported by the the U.S. Department of Energy, Office of Science, Office of Advanced Scientific Computing Research Applied Mathematics and SciDAC programs, and Office of Biological and Environmental Research SciDAC program under Contract No. DE-AC02-06CH11357. 
Additional support was provided through NSF Cyberinfrastructure for Sustained Scientific Innovation (CSSI) award numbers: 2104068, 2103942 (DJ4Earth).

We gratefully acknowledge the computing resources provided and operated by the Joint Laboratory for System Evaluation (JLSE) at Argonne National Laboratory. This research used resources of the Argonne Leadership Computing Facility, which is a U.S. Department of Energy Office of Science User Facility operated under contract DE-AC02-06CH11357. This research used resources of the National Energy Research Scientific Computing Center (NERSC), a Department of Energy User Facility using NERSC award BER-ERCAP0035456.

This package was developed in part with the help of Claude Code from Anthropic.

If using this code in an academic setting, please cite the following papers. 

This paper describes rewrite of the Julia code so as to use `KernelAbstractions.jl` for CPUs and GPUs (NVidia, AMD, and Intel) and to make it differentiable using `Enzyme.jl`. 
```
@inproceedings{10.1109/SCW72768.2026.00235,
 author = { Seth, Arjit and Kump, Joseph and Nolan, Andrew and Schanen, Michel and Brus, Steven and Narayanan, Sri Hari Krishna and Van Roekel, Luke and Nadiga, Balasubramanya and Heimbach, Patrick and Churavy, Valentin and Moses, William },
 booktitle = { SC26-W: Workshops of the International Conference for High Performance Computing, Networking, Storage and Analysis },
 title = {{ Portable, High-Performance and Differentiable Ocean Simulations with Unstructured Grids in Julia }},
 year = {2026},
 volume = {},
 ISSN = {},
 pages = {1983-1992},
 doi = {10.1109/SCW72768.2026.00235},
 url = {https://doi.ieeecomputersociety.org/10.1109/SCW72768.2026.00235},
 publisher = {IEEE Computer Society},
 address = {Los Alamitos, CA, USA},
 month =Nov
}
```

This paper describes the original Julia code. 

```
@article{gmd-16-5539-2023,
 author = {Bishnu, S. and Strauss, R. R. and Petersen, M. R.},
 title = {Comparing the Performance of Julia on CPUs versus GPUs and Julia-MPI versus Fortran-MPI: a case study with  MPAS-Ocean (Version 7.1)},
 journal = {Geoscientific Model Development},
 volume = {16},
 year = {2023},
 number = {19},
 pages = {5539--5559},
 url = {https://gmd.copernicus.org/articles/16/5539/2023/},
 doi = {10.5194/gmd-16-5539-2023}
}
```
