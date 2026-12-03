#! /bin/bash

# Build the planner images used for testing from the source archives in vendor/:
#
#   base.sif         planning libraries the planners build on
#   siwr-ground.sif  ground SIWR planner
#   siwr-lifted.sif  lifted SIWR planner
#   lama-first.sif   LAMA baseline (Fast Downward), from planners/lama
#   dual-bfws.sif    DUAL-BFWS baseline (LAPKT), from planners/bfws
#
# The two baselines are not built from vendor/: their definitions install
# packages from the Ubuntu archive (see planners/README.md).
#
# This is the planners' half of apptainer/build.sh; it is the build script of
# code/test in the Zenodo upload (see apptainer/make-zenodo-dir.sh).
#
# PPP_BUILD_JOBS sets the parallel compile jobs for the native libraries
# (default 4; each job can need several GB of memory).

set -euo pipefail

cd "$(dirname "$0")/.."

missing=0
while read -r _ path; do
    if [ ! -f "vendor/$path" ]; then
        echo "missing vendor/$path" >&2
        missing=1
    fi
done < vendor/SHA256SUMS
if [ "$missing" -ne 0 ]; then
    echo "Copy the missing files from the Zenodo archive." >&2
    exit 1
fi

(cd vendor && sha256sum --check --quiet SHA256SUMS)

apptainer build --force --build-arg "JOBS=${PPP_BUILD_JOBS:-4}" base.sif apptainer/base.def
apptainer build --force siwr-ground.sif apptainer/siwr-ground.def
apptainer build --force siwr-lifted.sif apptainer/siwr-lifted.def
(cd planners/lama && apptainer build --force ../../lama-first.sif lama-first.def)
(cd planners/bfws && apptainer build --force ../../dual-bfws.sif dual-bfws.def)
