#!/bin/bash

#SBATCH -N 1
#SBATCH -C cpu
#SBATCH -q regular
#SBATCH -J barotropic_gyre
#SBATCH -A m4259
#SBATCH -t 04:00:00

# Spatial convergence study for the Munk barotropic gyre.  Each resolution is spun
# up to the same 730-day (2-year) steady state and compared against the analytical Munk
# streamfunction by convergence.jl.  Only resolutions that resolve
# the ~58 km Munk boundary layer (>= ~3 cells) are in the asymptotic regime
# (see the warning printed by setup.py).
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
# RESOLUTIONS (e.g. "40km 20km") to restrict the sweep.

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

for dir in ${RESOLUTIONS:-40km 20km 10km 5km 2.5km}; do
    make_mesh "${dir}" || exit 1

    cd "${dir}" || exit 1
    cp ../UnstructuredOceans.yaml ./config.yml

    # Scale dt linearly with cell width to hold the surface-gravity-wave CFL
    # constant (c = sqrt(gH) ~ 221 m/s; at 10 km / 40 s the CFL is ~0.89).  Each dt
    # divides the 730-day (63 072 000 s) run duration exactly.
    case $dir in
        40km) dt="0000_00:02:40" ;;  # 160 s (CFL 0.89)
        20km) dt="0000_00:01:20" ;;  # 80 s  (CFL 0.89)
        10km) dt="0000_00:00:40" ;;  # 40 s  (CFL 0.89)
        5km)  dt="0000_00:00:20" ;;  # 20 s  (CFL 0.89)
        2.5km) dt="0000_00:00:10" ;;  # 10 s  (CFL 0.89)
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
