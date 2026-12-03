#! /bin/bash

# Pack the tree assembled by apptainer/make-zenodo-dir.sh into the files of
# the Zenodo record and of the GitHub release:
#
#   drexler-et-al-aaai2027a-code-learn.zip   code/learn/
#   drexler-et-al-aaai2027a-code-test.zip    code/test/
#   drexler-et-al-aaai2027a-data-learn.zip   data/learn/
#   drexler-et-al-aaai2027a-data-test.zip    data/test/
#   README.md and LICENSE
#   SHA256SUMS                               checksums of the files above
#
# The archives are zip files because Zenodo lists the contents of zip files.
# Paths inside them start with code/ or data/, so unpacking all four in one
# directory recreates the tree that README.md describes. The data archives
# are stored uncompressed: their members are already compressed.
#
# The extended version of the paper is uploaded to the Zenodo record
# separately and is not listed in SHA256SUMS.
#
#   apptainer/make-zenodo-upload.sh [DIR [OUT]]
#
# DIR is the assembled tree (default: zenodo), OUT the directory that receives
# the upload (default: zenodo-upload).

set -euo pipefail

cd "$(dirname "$0")/.."

name=drexler-et-al-aaai2027a
dir=$(readlink -f "${1:-zenodo}")
out=$(readlink -f "${2:-zenodo-upload}")
halves=(code/learn code/test data/learn data/test)

for half in "${halves[@]}"; do
    if [ ! -d "$dir/$half" ]; then
        echo "missing $dir/$half; run apptainer/make-zenodo-dir.sh first." >&2
        exit 1
    fi
done
(cd "$dir" && sha256sum --check --quiet SHA256SUMS)

mkdir -p "$out"
for half in "${halves[@]}"; do
    archive=$out/$name-${half/\//-}.zip
    case "$half" in
        data/*) level=-0 ;;
        *) level=-6 ;;
    esac
    rm -f "$archive"
    # Sorted member order and no user or group ids (-X) keep the archive
    # independent of who packs it.
    (cd "$dir" && find "$half" | LC_ALL=C sort | zip -q -X -y "$level" "$archive" -@)
    unzip -tq "$archive" > /dev/null
done

cp "$dir/README.md" LICENSE "$out/"

(cd "$out" && find . -maxdepth 1 -type f ! -name SHA256SUMS -printf '%P\0' \
    | LC_ALL=C sort -z | xargs -0 sha256sum > SHA256SUMS)

ls -l "$out"
