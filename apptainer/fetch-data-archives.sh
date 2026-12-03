#! /bin/bash

# Download the data archives of the paper from the GitHub release and put them
# where the experiment scripts and apptainer/make-zenodo-dir.sh expect them:
# runs-*.tar.gz and heldout-*.tar.gz in the repository root, data-*.tar.gz in
# experiments/. Not needed with the Zenodo record, which contains the same
# archives in data/learn and data/test.
#
# Usage: apptainer/fetch-data-archives.sh [TAG]    (default: v1.0.0)
#
# The release packs the archives in two zip files (see
# apptainer/make-zenodo-upload.sh). Releases made before that switch have tar
# files instead; both are supported.
#
# Uses the GitHub CLI if it is installed (required while the repository is
# private) and curl otherwise.

set -euo pipefail

repo=planning-and-learning/drexler-et-al-aaai2027a
name=drexler-et-al-aaai2027a
tag=${1:-v1.0.0}
url=https://github.com/$repo/releases/download/$tag

cd "$(dirname "$0")/.."
tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT

if command -v gh > /dev/null; then
    gh release download "$tag" --repo "$repo" --dir "$tmp" \
        --pattern "$name-data-*.zip" --pattern "$name-data-*.tar" \
        --pattern SHA256SUMS
else
    for half in learn test; do
        archive=$name-data-$half
        if ! curl --fail --silent --show-error --location \
                --output "$tmp/$archive.zip" "$url/$archive.zip"; then
            rm -f "$tmp/$archive.zip"
            curl --fail --location --output "$tmp/$archive.tar" "$url/$archive.tar"
        fi
    done
    curl --fail --location --output "$tmp/SHA256SUMS" "$url/SHA256SUMS"
fi

(cd "$tmp" && sha256sum --check --quiet --ignore-missing SHA256SUMS)

# Both layouts end up as $tmp/data/learn and $tmp/data/test: the zip files
# contain data/<half>/, the tar files <half>/.
for half in learn test; do
    archive=$tmp/$name-data-$half
    if [ -f "$archive.zip" ]; then
        unzip -q "$archive.zip" -d "$tmp"
    else
        mkdir -p "$tmp/data"
        tar -xf "$archive.tar" -C "$tmp/data"
    fi
done
mkdir -p experiments
mv "$tmp"/data/learn/runs-*.tar.gz "$tmp"/data/test/heldout-*.tar.gz .
mv "$tmp"/data/test/data-*.tar.gz experiments/
