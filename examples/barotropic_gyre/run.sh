#!/bin/bash

#SBATCH -N 1
#SBATCH -C cpu
#SBATCH -q regular
#SBATCH -J barotropic_gyre
#SBATCH -A m4259
#SBATCH -t 02:00:00

# Single 10 km spin-up of the Munk barotropic gyre, compared against the
# analytical streamfunction by analysis.jl.
#
# Usage:  bash run.sh [cuda]          (from any directory)
#         sbatch run.sh [cuda]        (submit from this directory)
#
# Runs the driver in the examples environment; instantiate it once from the
# repository root with  julia --project=examples -e 'using Pkg; Pkg.instantiate()'
#
# Meshes are generated with Polaris only when <res>/initial_state.nc is missing.
# If `python` cannot import polaris, set POLARIS_LOAD_SCRIPT to your
# load_polaris_*.sh. Set JULIA_NUM_THREADS for threaded CPU runs and
# RESOLUTIONS (e.g. "10km 5km") to change the resolutions run.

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

for dir in ${RESOLUTIONS:-10km}; do
    make_mesh "${dir}" || exit 1

    cd "${dir}" || exit 1
    cp ../UnstructuredOceans.yaml ./config.yml

    start=$(date +%s.%N)

    julia --color=yes --project="${gitdir}/examples" -- "${execut}" config.yml ${backend} || exit 1

    end=$(date +%s.%N)
    runtime=$(echo "$end - $start" | bc)
    echo "${dir} ran in ${runtime} secs"

    cd ..
done
