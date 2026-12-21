# `UnstructuredOceans.jl`: a differentiable, performance-portable ocean dynamical core

[![Docs](https://img.shields.io/badge/docs-stable-blue.svg)](https://SciDAC-ImPACTS.github.io/UnstructuredOceans.jl/)
[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.7493065.svg)](https://doi.org/10.5281/zenodo.7493065)

An ocean model capable of running on irregular, non-rectilinear, TRiSK-based meshes. Inspired by MPAS-Ocean in Fortran.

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

## Acknowledgement
This material is based upon work supported by the the U.S. Department of Energy, Office of Science, Office of Advanced Scientific Computing Research Applied Mathematics and SciDAC programs, and Office of Biological and Environmental Research SciDAC program under Contract No. DE-AC02-06CH11357. 
Additional support was provided through NSF Cyberinfrastructure for Sustained Scientific Innovation (CSSI) award numbers: 2104068, 2103942 (DJ4Earth).
We gratefully acknowledge the computing resources provided and operated by the Joint Laboratory for System Evaluation (JLSE) at Argonne National Laboratory. This research used resources of the Argonne Leadership Computing Facility, which is a U.S. Department of Energy Office of Science User Facility operated under contract DE-AC02-06CH11357.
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
