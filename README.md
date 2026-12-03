# Prompt-Prove-Patch Code

## Overview

Learn generalized Runir sketch policies for planning domains. A sketch is a set of DL features plus abstract rules whose effects force progress toward the goal.

## Setup

This project is usually developed inside a shared `planning-and-learning` workspace with sibling checkouts:

```text
planning-and-learning/
  prompt-prove-patch-code/
  runir/
  tyr/
  loki/
  yggdrasil/
```

Install the package:

```console
python -m pip install -e .
```

## Apptainer Images

The learner and the SIWR planners used for testing are packaged as Apptainer
images that are built entirely from source archives; neither pip nor CMake
downloads anything during the build. Only the Debian base image and its apt
packages (compiler, CMake, Ninja, Git, Python 3.13) come from the network.
Git only applies a patch to a vendored source tree; it does not fetch anything.

| Image | Content |
| --- | --- |
| `prompt-prove-patch.sif` | the learning loop |
| `siwr-ground.sif` | ground SIWR sketch search |
| `siwr-lifted.sif` | lifted SIWR sketch search |
| `base.sif` | pyyggdrasil, pypddl, pytyr and pyrunir; the other images build on it |
| `lama-first.sif`, `dual-bfws.sif` | the baseline planners, built from `planners/` (see `planners/README.md`) |

```text
vendor/
  sdist/    Python sdists: pyyggdrasil, pypddl, pytyr, pyrunir, pyrunir-mcp,
            pytyr-mcp, pypddl-datasets, their Python dependencies and every
            build backend
  native/   source archives of pyyggdrasil's native dependencies (Boost,
            MPICH, oneTBB, nanobind, fmt, ...)
  data/     the benchmark data release pinned by pypddl-datasets
  SHA256SUMS
```

Two archives exceed GitHub's 100 MB file limit and are not in the git
repository: `vendor/native/boost_1_84_0.tar.gz` and
`vendor/data/planning-benchmarks-data-v0.0.4.tar.gz`. The Zenodo archive
contains them. In a git checkout, `apptainer/fetch-large-archives.sh` downloads
them from their upstream locations.

The data archives (`runs-*.tar.gz`, `heldout-*.tar.gz` and
`experiments/data-*.tar.gz`) are not tracked in git either. They are attached
to the GitHub release, packed in the `data-learn` and `data-test` zip files, and
are part of the Zenodo record. In a git checkout,
`apptainer/fetch-data-archives.sh` downloads them from the release, verifies
their checksums and puts them in the repository root and in `experiments/`,
where the experiment scripts and `apptainer/make-zenodo-dir.sh` expect them.

Build the learner and SIWR images in the repository root:

```console
apptainer/build.sh
```

The build script verifies every archive against `vendor/SHA256SUMS` and packs
`src/lgp` into `vendor/sdist/`, so the learner image contains the working
tree's version of the loop. Package versions are the ones pinned in `uv.lock`.
`lab` is not part of the images because only `experiments/` uses it. The native
libraries compile with four parallel jobs by default; set `PPP_BUILD_JOBS` to
change that (each job can need several GB of memory).

The learner image contains no LLM CLI. `apptainer/run.sh` binds the host's
`codex` and `claude` executables into the container and forwards its arguments
to `prompt-prove-patch`:

```console
apptainer/run.sh --domain_name blocks_3 --backend codex --model gpt-5.6-sol --reasoning-effort max
apptainer/run.sh --exec prompt-prove-patch-test-data --run-dir runs/blocks_3/<run_id>
```

The SIWR images take a domain, a task, the plan file to write and a sketch:

```console
apptainer run siwr-ground.sif domain.pddl task.pddl plan.out sketch.txt --max-time 1800
```

The experiments in `experiments/` look for planner images in
`LPG_PLANNERS_DIR`; set it to the repository root to use the images built here.

`apptainer/make-zenodo-dir.sh` assembles the Zenodo upload in `zenodo/`, split
into `code/learn`, `code/test`, `data/learn` and `data/test`. Each half of
`code/` has its own `apptainer/` and `vendor/` and builds without the other
(`apptainer/build-learn.sh`, `apptainer/build-test.sh`).
`apptainer/make-zenodo-upload.sh` then packs that tree into the files of the
Zenodo record and the GitHub release in `zenodo-upload/`: one zip file per
part, `README.md`, `LICENSE` and `SHA256SUMS`.

Parameterized domains and generators come from the pinned `pypddl-datasets`
package. Planner experiments can use a separate IPC/test benchmark directory;
override it with `LPG_IPC_BENCHMARKS_DIR` when needed.

## Learning Objective

The objective is to learn a sketch that solves committed solvable training tasks and generalizes across a parameterized domain. The adversary grows an adversarial curriculum; the generator repairs the sketch against accumulated counterexamples.

## Runner

The learning loop is the prompt-prove-patch state machine described in `docs/state_machine.md` and `docs/state_machine.tex`: a generator authors sketches and an adversary searches for solvable tasks that break them.

```console
prompt-prove-patch --domain_name blocks_3 --backend codex --model gpt-5.6-sol --reasoning-effort max
```
Solution witnesses, witness traces, FF plan traces, and successor tables are disabled by default.
Use `--solution-witness`, `--witness-trace`, `--plan-trace`, and `--successors` to enable
each evidence family independently; the effective settings are recorded in the
terminal Ablation table and `result.json` metrics.

`domain_name` must match a bundled
`pypddl_datasets.generators.classical.<domain>` generator. By default, runs
write to `runs/<domain>/<run_id>/`; pass `--run_root` and `--run_id` to
choose a location. To validate orchestration without spending tokens:

```console
prompt-prove-patch --domain_name blocks_3 --backend codex --model gpt-5.6-sol --reasoning-effort max --agent-dry-run-dir /path/to/canned-agent
```

## Output And Code Design

After a clean learning run or a generator-cap stop, run
`prompt-prove-patch-test-data --run-dir runs/<domain>/<run_id>` to generate 100
moderately scaling, generator-valid OOD tasks by default. This standalone phase
does not run solvability, execution, or proof checks and does not change the
sealed learning result or timings. Generator-cap runs use their preserved
winner policy, falling back to the last parser-valid policy. Artifacts are
written under
`finalize/test_data/` for later cluster evaluation; incomplete or errored output
is archived automatically before a rerun.
Learning proposes exactly `--adversary_num_configs` seedless configuration
hypotheses per adversary proposal (five by default). For generators with a
`seed` parameter, the orchestrator assigns each hypothesis a disjoint window
of `--adversary_max_seed_attempts` consecutive seeds from the global cursor;
seedless generators produce one task per hypothesis. Solvable, content-distinct
tasks remain staged until execution or proof identifies a semantic failure.
`--adversary_batch_size` caps the distinct counterexample tasks promoted per
configuration. After `--adversary_max_unverifiable_tasks` resource-limited
probe tasks from one configuration, that configuration stops while the others
continue; without a counterexample, the proposal is inconclusive. The standalone
held-out command separately targets `--test-data-target-tasks` tasks in batches
of up to `--test-data-batch-size`, bounded by `--test-data-max-iters`.

Run output is node-local and append-only, as specified in `docs/output.md`. The run root contains `run.log`, singleton `initialize/`, terminal `finalize/` or `failure/`, and numbered `generator/cycle_N/` and `adversary/cycle_N/` directories. Live `generator/workspace/` and `adversary/workspace/` directories are scratch/editing state only.

Both generator and adversary workspaces contain `.current_cycle`, `.current_refinement`, `.current_node`, `domain.pddl`, `problems/`, `sketch.txt`, `check.sh`, `execute.sh`, `plan.sh`, and `prove.sh`. The adversary additionally has `benchmark.sh`. Durable validation results and pytyr invocation records must live under the node-local `output_dir` that requested them; top-level transient artifacts are invalid. Proposal prompts point the agent at the current sketch, domain/problem paths, and relevant counterexample artifact paths.

## Candidate Syntax

Candidate policies are Runir sketches. The policy syntax and semantics live in [`docs/policy-syntax-semantics.tex`](docs/policy-syntax-semantics.tex), and feature expressions are defined in [`docs/feature-syntax-semantics.tex`](docs/feature-syntax-semantics.tex). Validate or format a candidate through PPPC's typed `pyrunir_mcp` adapter before proof or execution checks.

## Generator Sampling

Inspect a domain generator before choosing problem sizes:

```json
{"domain_name": "blocks_3"}
```

Generated batches should start small, scale meaningful size/frontier parameters independently, and be filtered with `tyr.planning.prove_solvability` before they are used as policy-learning tasks.

## Worked Example

For Blocks_3, use the bundled
`pypddl_datasets.generators.classical.blocks_3.generator`. A typical sketch
check sequence is:

1. Parse/canonicalize `sketch.txt` through the typed policy parser.
2. Run cheap multi-seed typed execution checks.
3. Run typed state-bounded proof checks.

PPPC writes typed validation results, histories, native Runir counterexample artifacts, successor frontiers, and optional FF plan traces under the run output; orchestration should use returned artifact paths instead of parsing logs.

## License

The code in this repository is released under the GNU General Public License,
version 3 (see `LICENSE`). The data archives are released under the Creative
Commons Attribution 4.0 International license (CC BY 4.0). Third-party sources
in `vendor/` and `planners/`, and the software inside the Apptainer images,
remain under their own licenses.
