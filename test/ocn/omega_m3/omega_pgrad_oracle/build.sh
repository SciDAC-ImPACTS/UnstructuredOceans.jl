#!/bin/bash
# Build the standalone Omega PGrad oracle (libomegapgrad.so).
#
# The PGrad code is taken verbatim from an Omega source tree:
#   ocn/PGradRecon.h, ocn/PGradFiniteVolume.h    #included unmodified
#   ocn/PGrad.h      class PressureGradCentered, class PressureGradFiniteVolume
#   ocn/PGrad.cpp    computeReconSlopes, computeColumnScan, functor constructors
#   ocn/VertCoord.h  vertRange, vertRangeChunked, chunkStart, chunkLength
# extracted by line pattern into gen/ (no edits). Kokkos is replaced by the
# serial host stubs in stubs/ (DataTypes.h, OmegaKokkos.h).
#
# Usage: ./build.sh [OMEGA_SRC]   (default: polaris_e17561c's Omega submodule)
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
OMEGA_SRC=${1:-/pscratch/sd/s/snarayan/polaris_e17561c/e3sm_submodules/Omega/components/omega/src}
ocn=$OMEGA_SRC/ocn
gen=$here/gen
mkdir -p "$gen"

# PGrad.h: from "class PressureGradCentered {" to the line before the
# barotropic functor's comment
awk '/^class PressureGradCentered \{/{p=1} /^\/\/ Barotropic pressure anomaly gradient functor/{p=0} p' \
    "$ocn/PGrad.h" > "$gen/functors.inc"
# PGrad.cpp: computeReconSlopes .. end computeColumnScan
awk '/^void PressureGrad::computeReconSlopes\(/{p=1} p{print} /^\} \/\/ end computeColumnScan/{p=0}' \
    "$ocn/PGrad.cpp" > "$gen/scan.inc"
# PGrad.cpp: the centered and finite-volume functor constructors
awk '/^PressureGradCentered::PressureGradCentered\(/{p=1} /^\/\/ Constructor for barotropic/{p=0} p' \
    "$ocn/PGrad.cpp" > "$gen/ctors.inc"
# VertCoord.h chunk helpers
awk '/^KOKKOS_INLINE_FUNCTION int vertRange\(/{p=1} /^class VertCoord/{p=0} p' \
    "$ocn/VertCoord.h" > "$gen/chunks.inc"
for f in functors scan ctors chunks; do
   [ -s "$gen/$f.inc" ] || { echo "extraction of $f.inc failed" >&2; exit 1; }
done
( cd "$OMEGA_SRC" && git rev-parse HEAD 2>/dev/null || echo unknown ) > "$gen/omega_commit.txt"
sha256sum "$ocn"/PGrad.h "$ocn"/PGrad.cpp "$ocn"/PGradRecon.h "$ocn"/PGradFiniteVolume.h \
    "$ocn"/VertCoord.h > "$gen/source_sha256.txt"

g++ -std=c++17 -O2 -ffp-contract=off -fPIC -shared -Wall -Wno-unused-variable \
    -I"$here/stubs" -I"$gen" \
    -include "$here/stubs/OmegaKokkos.h" \
    -o "$here/libomegapgrad.so" "$here/omega_pgrad_oracle.cpp" \
    -iquote "$ocn"
echo "built $here/libomegapgrad.so from Omega $(cat "$gen/omega_commit.txt")"
