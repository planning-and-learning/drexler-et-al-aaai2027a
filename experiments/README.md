# Planner Experiments

The four Lab launchers evaluate held-out tasks from the submission archive:

```bash
python -m experiments.bfws
python -m experiments.lama
python -m experiments.siwr_ground
python -m experiments.siwr_lifted
```

Combine their fetched properties and create a shared report with:

```bash
python -m experiments.combine --all
```

This reads the four planner evaluation directories below
`heldout-aaai2027submission` and writes the combined properties and report to
`heldout-aaai2027submission/combined-eval`.

Select another held-out directory with `--heldout-dir`; relative paths are
resolved from the repository root:

```bash
python -m experiments.combine \
  --heldout-dir heldout-aaai2027submission-witness-trace-successors \
  --all
```

The archive must contain exactly one completed run per domain:

```text
runs-aaai2027submission/
  <domain>/
    <run_id>/
      finalize/test_data/
        result.json
        domain.pddl
        winner_policy.txt
        problems/*.pddl
```

The default archive is `runs-aaai2027submission`. All four launchers accept
`--runs-dir` to select another archive; relative paths are resolved from the
repository root:

```bash
python -m experiments.siwr_ground \
  --runs-dir runs-aaai2027submission-obfuscated build
```

`result.json` defines the task list and difficulty ranks. Local runs use only
the unique `difficulty_rank = 1` task from each domain as a smoke suite.
Tetralith runs use every archived task in difficulty order. Tetralith may run
up to 100 BFWS/LAMA tasks or 50 SIWR tasks concurrently. SIWR receives the
colocated `winner_policy.txt`; BFWS and LAMA evaluate the same tasks without it.

- `LPG_PLANNERS_DIR`: Apptainer image root, defaulting to the sibling
  `planner-images` directory.
- `LPG_LAB_PROCESSES`: local Lab parallelism, defaulting to `4`.

The launchers use `dual-bfws.sif`, `lama-first.sif`, `siwr-ground.sif`, and
`siwr-lifted.sif`. Their runner scripts write `plan.out` and validate it with
`Validate` or `validate` from `PATH`. Local planner runs have a 10 second wall
limit; Tetralith runs have a 30 minute wall limit. Every run has an 8 GB memory
limit.
