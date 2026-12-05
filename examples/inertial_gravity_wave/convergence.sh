#!/bin/bash

#SBATCH -N 1
#SBATCH -C cpu
#SBATCH -q regular
#SBATCH -J inertial_gravity_wave
#SBATCH -A m4259
#SBATCH -t 02:00:00

# Spatial convergence study for the doubly-periodic inertial gravity wave,
# analysed by compare.jl.
#
# Usage:  bash convergence.sh [cuda]     (from any directory)
#         sbatch convergence.sh [cuda]   (submit from this directory)
#
# Runs the driver in the examples environment; instantiate it once from the
# repository root with  julia --project=examples -e 'using Pkg; Pkg.instantiate()'
#
# Meshes are generated with Polaris only when <res>/initial_state.nc is missing.
# If `python` cannot import polaris, set POLARIS_LOAD_SCRIPT to your
# load_polaris_*.sh. Set JULIA_NUM_THREADS for threaded CPU runs and
# RESOLUTIONS (e.g. "200km 100km") to restrict the sweep.

# Locate the case directory from the script's own path. Under sbatch the
# script runs from a spooled copy, so fall back to the submit directory.
casedir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
if [[ ! -f "${casedir}/setup.py" && -n "${SLURM_SUBMIT_DIR:-}" ]]; then
    casedir="${SLURM_SUBMIT_DIR}"
fi
if [[ ! -f "${casedir}/setup.py" ]]; then
    echo "ERROR: cannot find the case directory (setup.py); with sbatch, submit from the script's directory." >&2
    exit 1
fi
gitdir="$(cd "${casedir}/../.." && pwd)"
execut="${gitdir}/src/driver/mpas_ocean.jl"
backend="${1:-}"

command -v julia >/dev/null 2>&1 || module load julia/1.12.1 || exit 1

# Generate <dir>/initial_state.nc with Polaris if it is missing.
make_mesh() {
    local dir=$1
    [[ -f "${dir}/initial_state.nc" ]] && return 0
    echo "Generating mesh for ${dir}"
    (
        if ! python -c 'import polaris, mpas_tools' >/dev/null 2>&1; then
            if [[ -z "${POLARIS_LOAD_SCRIPT:-}" ]]; then
                echo "ERROR: polaris is not importable; set POLARIS_LOAD_SCRIPT." >&2
                exit 1
            fi
            source "${POLARIS_LOAD_SCRIPT}" >/dev/null || exit 1
        fi
        python setup.py --res "${dir%km}" --dir "${dir}"
    )
}

cd "${casedir}" || exit 1

for dir in ${RESOLUTIONS:-200km 100km 50km 25km}; do
    make_mesh "${dir}" || exit 1

    cd "${dir}" || exit 1
    cp ../UnstructuredOceans.yaml ./config.yml

    # Scale dt linearly with cell width at constant CFL ≈ 0.24 (c=√(gH)≈99 m/s).
    # RK4's temporal error is 4th order only asymptotically; at larger CFL it is
    # pre-asymptotic and pollutes the O(Δx²) spatial measurement, so keep CFL
    # modest. This is still ~10x cheaper at 25 km than the old quadratic dt∝Δx²
    # (600 steps vs 6000). dt must divide the 10 h run duration (36000 s).
    case $dir in
        200km) dt="0000_00:08:00" ;;  # 480 s  (CFL 0.24)
        100km) dt="0000_00:04:00" ;;  # 240 s  (CFL 0.24)
        50km)  dt="0000_00:02:00" ;;  # 120 s  (CFL 0.24)
        25km)  dt="0000_00:01:00" ;;  #  60 s  (CFL 0.24)
        *) echo "ERROR: no dt defined for ${dir}" >&2; exit 1 ;;
    esac
    sed -i.bak "s/config_dt:.*/config_dt: ${dt}/" config.yml && rm -f config.yml.bak

    start=$(date +%s.%N)

    julia --color=yes --project="${gitdir}/examples" -- "${execut}" config.yml ${backend} || exit 1

    end=$(date +%s.%N)
    runtime=$(echo "$end - $start" | bc)
    echo "${dir} ran in ${runtime} secs"

    cd ..
done
