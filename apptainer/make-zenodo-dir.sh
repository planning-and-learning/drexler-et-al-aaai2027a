#! /bin/bash

# Assemble the Zenodo upload as a directory tree in zenodo/ (or the directory
# given as first argument):
#
#   code/learn/   the learning loop: sources, vendored archives, definitions
#                 and the built prompt-prove-patch.sif
#   code/test/    the SIWR planners, the baseline planners LAMA and BFWS and
#                 the held-out experiments: sources, vendored archives,
#                 definitions and the built siwr-*.sif, lama-first.sif and
#                 dual-bfws.sif
#   data/learn/   archived learning runs
#   data/test/    held-out tasks and planner results
#   README.md     layout of the upload
#   SHA256SUMS    checksums of all files above
#
# Each half of code/ has its own apptainer/ and vendor/ and builds without the
# other (apptainer/build-learn.sh, apptainer/build-test.sh). No image is built
# here: the script copies the images that apptainer/build.sh produced.
#
# Files are taken from the working tree: tracked files, untracked files that
# git does not ignore, and the vendored archives that are too large for git.
# Commit first for a reproducible upload; --allow-dirty assembles a preview
# from an uncommitted tree.
#
#   apptainer/make-zenodo-dir.sh [--allow-dirty] [OUT]
#
# apptainer/make-zenodo-upload.sh packs the tree into the files that are
# uploaded to Zenodo and attached to the GitHub release.
# The extended version of the paper is not part of the tree; it is uploaded
# to the Zenodo record separately.

set -euo pipefail

cd "$(dirname "$0")/.."

allow_dirty=0
out=zenodo
while [ $# -gt 0 ]; do
    case "$1" in
        --allow-dirty) allow_dirty=1 ;;
        -*) echo "unknown option: $1" >&2; exit 1 ;;
        *) out=$1 ;;
    esac
    shift
done

learn_images=(prompt-prove-patch.sif)
test_images=(siwr-ground.sif siwr-lifted.sif)
# Built from planners/ (see planners/README.md), not by apptainer/build.sh.
baseline_images=(lama-first.sif dual-bfws.sif)

if [ -n "$(git status --porcelain)" ]; then
    if [ "$allow_dirty" -eq 0 ]; then
        echo "The working tree has uncommitted changes; commit or pass --allow-dirty." >&2
        exit 1
    fi
    echo "warning: assembling from a working tree with uncommitted changes" >&2
fi
for image in "${learn_images[@]}" "${test_images[@]}"; do
    if [ ! -f "$image" ]; then
        echo "missing $image; run apptainer/build.sh first." >&2
        exit 1
    fi
done
for image in "${baseline_images[@]}"; do
    if [ ! -f "$image" ]; then
        if [ "$allow_dirty" -eq 0 ]; then
            echo "missing $image; build it as described in planners/README.md." >&2
            exit 1
        fi
        echo "warning: missing $image; the preview is assembled without it" >&2
    fi
done
(cd vendor && sha256sum --check --quiet SHA256SUMS)

rm -rf "$out"
mkdir -p "$out"/code/learn "$out"/code/test "$out"/data/learn "$out"/data/test

# put <path> <destination directory>...: copy a file, keeping its relative path.
put() {
    local path=$1 dest
    shift
    for dest in "$@"; do
        mkdir -p "$dest/$(dirname "$path")"
        cp --preserve=mode,timestamps "$path" "$dest/$path"
    done
}

learn=$out/code/learn
test=$out/code/test

{
    git ls-files --cached --others --exclude-standard
    # The vendored archives that git ignores because of their size.
    git ls-files --others --ignored --exclude-standard -- vendor
    # The data archives, which are release assets and not tracked in git.
    ls runs-*.tar.gz heldout-*.tar.gz experiments/data-*.tar.gz 2>/dev/null
} | sort -u | while read -r path; do
    [ -f "$path" ] || continue  # deleted in the working tree
    case "$path" in
        # Data archives.
        runs-*.tar.gz) cp --preserve=mode,timestamps "$path" "$out/data/learn/" ;;
        heldout-*.tar.gz) cp --preserve=mode,timestamps "$path" "$out/data/test/" ;;
        experiments/data-*.tar.gz)
            cp --preserve=mode,timestamps "$path" "$out/data/test/" ;;

        # Not part of the upload: repository housekeeping, partial downloads,
        # the repacked learner source (apptainer/build-learn.sh recreates it)
        # and the scripts that only make sense in the undivided repository.
        .*|*.part|vendor/sdist/prompt_prove_patch_code-*.tar.gz) ;;
        apptainer/build.sh|apptainer/make-zenodo-*.sh) ;;

        # Shared by both halves.
        apptainer/base.def|apptainer/use-vendored-native-sources.py) put "$path" "$learn" "$test" ;;
        vendor/sdist/*|vendor/native/*) put "$path" "$learn" "$test" ;;
        LICENSE) put "$path" "$learn" "$test" ;;
        vendor/SHA256SUMS) ;;  # written per half below

        # Planners and held-out experiments.
        experiments/*|planners/*) put "$path" "$test" ;;
        apptainer/siwr-*.def|apptainer/*-siwr.py|apptainer/build-test.sh) put "$path" "$test" ;;

        # Everything else belongs to the learner.
        *) put "$path" "$learn" ;;
    esac
done

# Each half verifies exactly the archives it contains.
cp vendor/SHA256SUMS "$learn/vendor/SHA256SUMS"
grep -v ' data/' vendor/SHA256SUMS > "$test/vendor/SHA256SUMS"
(cd "$learn/vendor" && sha256sum --check --quiet SHA256SUMS)
(cd "$test/vendor" && sha256sum --check --quiet SHA256SUMS)

# The images go where the definitions and run scripts expect them: the root of
# their half.
cp --preserve=mode,timestamps "${learn_images[@]}" "$learn/"
cp --preserve=mode,timestamps "${test_images[@]}" "$test/"
for image in "${baseline_images[@]}"; do
    if [ -f "$image" ]; then
        cp --preserve=mode,timestamps "$image" "$test/"
    fi
done

cat > "$out/README.md" <<'README'
# Code, Data, and Extended Version

Supplementary material for the AAAI 2027 paper "Prompt, Prove, Patch: The
Neuro-Symbolic Loop for General Policy Synthesis".

```text
code/learn/   the learning loop, with its Apptainer image
              prompt-prove-patch.sif; see code/learn/README.md
code/test/    the SIWR planners siwr-ground.sif and siwr-lifted.sif, the
              baseline planners lama-first.sif and dual-bfws.sif with their
              sources in code/test/planners, and the held-out experiments in
              code/test/experiments
data/learn/   learning runs of the paper (runs-aaai2027submission*), their
              final policies with test inputs (runs-finalize-*) and
              additional replicates (runs-multi-*); the suffix
              -witness-trace-successors marks runs with witness traces and
              successor tables enabled
data/test/    held-out tasks with the combined evaluation (heldout-*) and the
              raw results of each planner (data-*)
```

The two halves of `code/` are independent. Each contains the source archives
of everything its images are built from in `vendor/`, so the images can be
rebuilt without network access beyond the Debian base image. The two baseline
planners are the exception: their definitions in `code/test/planners` install
packages from the Ubuntu archive (see `code/test/planners/README.md`).

```console
cd code/learn && apptainer/build-learn.sh
cd code/test && apptainer/build-test.sh
```

The code is released under the GNU General Public License, version 3
(`code/*/LICENSE`), and the data under CC BY 4.0. Third-party sources in
`vendor/` and `planners/`, and the software inside the images, remain under
their own licenses.

`SHA256SUMS` lists the checksums of all files.
README

(cd "$out" && find . -type f ! -name SHA256SUMS -print0 | sort -z \
    | xargs -0 sha256sum > SHA256SUMS)

du -sh "$out"/code/learn "$out"/code/test "$out"/data/learn "$out"/data/test "$out"
