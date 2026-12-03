#!/usr/bin/env bash

set -euo pipefail

# Archive or restore the runs-<suffix> and heldout-<suffix> directories. Run
# this script from the repository root.
#
# Pack either or both directories while keeping the originals:
#   ./experiments/scripts/archive-results.sh pack aaai2027submission
#   # creates runs-aaai2027submission.tar.gz
#   #     and heldout-aaai2027submission.tar.gz
#
# Restore either or both archives:
#   ./experiments/scripts/archive-results.sh unpack aaai2027submission
#   # creates runs-aaai2027submission/
#   #     and heldout-aaai2027submission/
#
# Pack only each run's finalize/ directory for clusters with file-count limits:
#   ./experiments/scripts/archive-results.sh pack-finalize aaai2027submission
#   # creates runs-finalize-aaai2027submission.tar.gz
#
# Restore a finalize-only archive:
#   ./experiments/scripts/archive-results.sh unpack-finalize aaai2027submission
#   # creates runs-finalize-aaai2027submission/
#   .venv/bin/python -m experiments.siwr_lifted \
#     --runs-dir runs-finalize-aaai2027submission --all
#
# The no-witness and full-witness variants are archived independently:
#
# Pack both:
#   ./experiments/scripts/archive-results.sh pack aaai2027submission
#   ./experiments/scripts/archive-results.sh pack aaai2027submission-witness-trace-successors
#
# Unpack both:
#   ./experiments/scripts/archive-results.sh unpack aaai2027submission
#   ./experiments/scripts/archive-results.sh unpack aaai2027submission-witness-trace-successors
#
# Pack only finalize/ from both:
#   ./experiments/scripts/archive-results.sh pack-finalize aaai2027submission
#   ./experiments/scripts/archive-results.sh pack-finalize aaai2027submission-witness-trace-successors
#
# Unpack only finalize/ from both:
#   ./experiments/scripts/archive-results.sh unpack-finalize aaai2027submission
#   ./experiments/scripts/archive-results.sh unpack-finalize aaai2027submission-witness-trace-successors
#
# Store additional replicates under runs-multi-<suffix>/<domain>/<run_id>/.
# The existing actions handle them by including "multi-" in the suffix:
#   ./experiments/scripts/archive-results.sh pack multi-aaai2027submission
#   ./experiments/scripts/archive-results.sh pack multi-aaai2027submission-witness-trace-successors
#   ./experiments/scripts/archive-results.sh unpack multi-aaai2027submission
#   ./experiments/scripts/archive-results.sh unpack multi-aaai2027submission-witness-trace-successors
# Use pack-finalize/unpack-finalize with the same suffix for compact archives.
#
# Missing inputs are skipped, but at least one must exist. Existing outputs are
# never overwritten; archive and destination names use the next free -<i>
# suffix instead.

usage() {
  printf 'Usage: %s {pack|unpack|pack-finalize|unpack-finalize} <suffix>\n' "${0##*/}"
}

fail() {
  printf 'Error: %s\n' "$1" >&2
  exit 1
}

if [[ $# -ne 2 ]]; then
  usage >&2
  exit 2
fi

action=$1
suffix=$2

if [[ ! $suffix =~ ^[A-Za-z0-9][A-Za-z0-9._-]*$ ]]; then
  fail "suffix must contain only letters, digits, dots, underscores, and hyphens"
fi

case $action in
  pack)
    inputs=()
    for prefix in runs heldout; do
      directory="$prefix-$suffix"
      if [[ -d $directory ]]; then
        inputs+=("$prefix")
      elif [[ -e $directory ]]; then
        fail "input is not a directory: $directory"
      else
        printf 'Skipping missing directory: %s\n' "$directory"
      fi
    done
    ((${#inputs[@]} > 0)) || fail "no runs or heldout directory found for suffix: $suffix"

    output_suffix=$suffix
    index=1
    while [[ -e runs-$output_suffix.tar.gz || -e heldout-$output_suffix.tar.gz ]]; do
      output_suffix="$suffix-$index"
      ((index += 1))
    done
    if [[ $output_suffix != "$suffix" ]]; then
      printf 'Warning: archive output exists; using suffix %s instead.\n' "$output_suffix" >&2
    fi

    for prefix in "${inputs[@]}"; do
      directory="$prefix-$suffix"
      archive="$prefix-$output_suffix.tar.gz"
      tar -I 'gzip -9' -cf "$archive" -- "$directory"
    done
    ;;
  unpack)
    inputs=()
    for prefix in runs heldout; do
      archive="$prefix-$suffix.tar.gz"
      if [[ -f $archive ]]; then
        inputs+=("$prefix")
      elif [[ -e $archive ]]; then
        fail "input is not a file: $archive"
      else
        printf 'Skipping missing archive: %s\n' "$archive"
      fi
    done
    ((${#inputs[@]} > 0)) || fail "no runs or heldout archive found for suffix: $suffix"

    output_suffix=$suffix
    index=1
    while [[ -e runs-$output_suffix || -e heldout-$output_suffix ]]; do
      output_suffix="$suffix-$index"
      ((index += 1))
    done
    if [[ $output_suffix != "$suffix" ]]; then
      printf 'Warning: destination output exists; using suffix %s instead.\n' "$output_suffix" >&2
    fi

    for prefix in "${inputs[@]}"; do
      archive="$prefix-$suffix.tar.gz"
      directory="$prefix-$output_suffix"
      mkdir "$directory"
      tar -xzf "$archive" -C "$directory" --strip-components=1
    done
    ;;
  pack-finalize)
    directory="runs-$suffix"
    [[ -d $directory ]] || fail "runs directory not found: $directory"

    mapfile -d '' -t finalize_dirs < <(
      find "$directory" -mindepth 3 -maxdepth 3 -type d -name finalize -print0
    )
    ((${#finalize_dirs[@]} > 0)) || fail "no finalize directories found under: $directory"

    output_suffix=$suffix
    index=1
    while [[ -e runs-finalize-$output_suffix.tar.gz ]]; do
      output_suffix="$suffix-$index"
      ((index += 1))
    done
    if [[ $output_suffix != "$suffix" ]]; then
      printf 'Warning: archive output exists; using suffix %s instead.\n' "$output_suffix" >&2
    fi

    tar -I 'gzip -9' -cf "runs-finalize-$output_suffix.tar.gz" -- "${finalize_dirs[@]}"
    ;;
  unpack-finalize)
    archive="runs-finalize-$suffix.tar.gz"
    [[ -f $archive ]] || fail "finalize archive not found: $archive"

    output_suffix=$suffix
    index=1
    while [[ -e runs-finalize-$output_suffix ]]; do
      output_suffix="$suffix-$index"
      ((index += 1))
    done
    if [[ $output_suffix != "$suffix" ]]; then
      printf 'Warning: destination output exists; using suffix %s instead.\n' "$output_suffix" >&2
    fi

    directory="runs-finalize-$output_suffix"
    mkdir "$directory"
    tar -xzf "$archive" -C "$directory" --strip-components=1
    ;;
  *)
    usage >&2
    exit 2
    ;;
esac
