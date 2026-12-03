# Output Directory Structure

This document is the intended on-disk structure for one
`prompt-prove-patch` run that learns a general policy. It is a restructure spec:
output artifacts should be append-only and nested under the node or loop
iteration that produced them. If the implementation writes an artifact outside
this structure, treat that as a bug.

The learned object is a Runir policy. Use `adversary` for the adversarial
checker side.

## Loop Model

There are two loop levels, and both enumerate directories.

1. The outer adversarial loop alternates between generator and adversary. Each
   visit to a side produces a numbered side-cycle directory.
2. Each side has internal loops. Generator proposal/refinement cycles and
   adversary benchmark/refinement cycles produce numbered refinement
   directories inside that side-cycle.

Singleton bookends do not enumerate:

```text
initialize/
finalize/
failure/
```

Repeated loop nodes do enumerate:

```text
generator/cycle_001/
generator/cycle_002/
adversary/cycle_001/
adversary/cycle_002/

generator/cycle_001/refinement_001/
generator/cycle_001/refinement_002/
adversary/cycle_001/refinement_001/
adversary/cycle_001/refinement_002/
```

Use zero-padded numbers so lexical order is chronological.

## Top Level

```text
runs/<domain>/<run_id>/
  run.log
  initialize/
  generator/
  adversary/
  finalize/               # present on completed runs
  failure/                # present on failed runs that did not complete finalize
```

The top level is a run container, not an artifact dump. Do not write
`result.json`, `agent_transcripts.jsonl`, `policy_<i>.txt`, or `policy.txt` at
the run root. Candidate and winner policies belong to the node/cycle that
produced them.

`run.log` is the only intended top-level file. It is a live chronological index
for humans. Semantic entries use `<Role> <Stage>: <Outcome>` headings and labeled
body lines. Execute and prove use `Batch:`, `Input task:`, `Limits:`, `Outcome:`,
`Details:`, and `Next:` without an attempt field. They emit a start and one
terminal outcome for every input task, followed by one batch completion summary.
A proof wall timeout is `Inconclusive` for the iteration and does not terminate
the run. Low-level MCP and agent transport lines remain interleaved in the same timeline.

## No-Overwrite Invariant

No output artifact should be overwritten. Writers should either:

- allocate a new numbered directory, such as `trial_001`, `trial_002`, or
  `check_001`, `check_002`; or
- write a singleton file only once in a singleton node directory, such as
  `initialize/meta.json` or `finalize/result.json`.

Operational live workspace files are the only exception:

```text
generator/workspace/policy.txt
adversary/workspace/policy.txt
```

`workspace/` is scratch/state for agent ergonomics and script execution. It may
be refreshed or overwritten. It is excluded from the output-artifact invariant.
The corresponding output must be captured as a node-local snapshot before and
after a node uses it. A top-level convenience copy is not allowed; use manifests
and relative paths instead.

## Singleton Nodes

### Initialize

```text
initialize/
  meta.json
  empty_policy.input.txt
  empty_policy.formatted.txt
  generator.py                         # present when readable
  generator_source_error.json          # present only when generator.py is not readable
  generator_description.json           # present when describe_generator succeeds
  generator_description_error.json     # present only when describe_generator fails
  generator/
    _mcp_invocations/
      <timestamp-or-seq>-tyr.planning.describe_generator/
        cmd.json
        args.json
        result.json
        stdout.txt
        stderr.txt
```

`initialize/` is singleton and should not contain `initialize_1/`. Numbered MCP
invocation directories inside initialize are invocation records, not numbered
initialize nodes. The generator source and signature description are captured
here because adversary benchmark proposal reads them on every benchmark attempt.

### Finalize

```text
finalize/
  result.json
  summary.md
  winner_policy.txt
  test_data/                         # optional: prompt-prove-patch-test-data
    domain.pddl
    winner_policy.txt
    training_index.json
    result.json
    summary.md
    problems/
      task_001.pddl
      ...
      task_100.pddl              # default target; configurable
    proposals/
      round_001/
        prompt.md
        response.txt
        proposal.json
        generation/
        outcome.json
```

`finalize/` is singleton and should not contain `finalize_1/`. The completed
run's machine-readable result lives at `finalize/result.json`, not at the run
root. `result.json` is the only machine-readable aggregate for completed runs
and should point to `winner_policy.txt` with a relative path. Do not also write
`finalize/meta.json` or `finalize/summary.json`.


`test_data/` is a standalone post-learning artifact set for clean and
generator-cap runs. Generator-cap runs use the preserved winner policy, or the
last parser-valid policy when no winner was preserved. The adversary proposes
moderately scaling generator configurations, while Python rejects configuration
and normalized-PDDL duplicates from all prior run data. Task-generation seeds
do not distinguish configurations from training, but distinct seeds may sample
the same new held-out configuration. LGP performs no
solvability, policy execution, or proof call on these tasks. Its result and
agentic/non-agentic/total timings are separate from the already sealed learning
`result.json` and five-table `summary.md`.

`summary.md` contains exactly five Markdown metric/value tables: `Generator`,
`Adversary`, `Aggregate`, `Ablation`, and `Winner`. The generator and adversary tables report
artifact or frontier metrics together with agentic, non-agentic, and total wall time.
The adversary table additionally reports `Configuration hypotheses proposed`,
`Task-generation seeds attempted`, `Invalid generated probes`,
`Solvability-rejected probes`, `Solvable probes`, `Executed probes`,
`Execution counterexamples`, `Proof counterexamples`, `Promoted tasks`,
`Passing unpromoted probes`, `Resource-limited probes`,
`Skipped after counterexample cap`, `Skipped after unverifiable-task cap`,
and `Unique learning-pool tasks`. These counts distinguish
raw generation/filtering work, staged validation, and the failure-only learning
pool.
The aggregate table reports run identity, outcome, loop counts, total agent calls,
shared overhead, and total wall time. The Ablation table records whether solution
witnesses, witness traces, plan traces, and successor tables were enabled. The winner table reports
policy size and feature complexity, including separate Boolean and numerical
counts. No LaTeX row is written.

`result.json` stores the same terminal timing snapshot at `metrics.timings`. Generator
and adversary entries contain `agentic_s`, `non_agentic_s`, `total_s`, and
`n_agent_calls`; shared contains non-agentic/total time; aggregate contains all four
fields. Aggregate total time equals top-level `elapsed_s` and generator total plus
adversary total plus shared overhead, modulo two-decimal display rounding.
`metrics.ablation` stores the corresponding Boolean settings under `solution_witness`,
`witness_trace`, `plan_trace`, and `successors`.

### Failure

Failed runs that do not reach finalize write a singleton failure directory:

```text
failure/
  result.json
  error.md
```

`failure/result.json` has the same top-level result shape as
`finalize/result.json`, but includes the failure record. `error.md` is the human
readable failure summary. Do not duplicate the same fields into an additional
`error.json`; put structured failure data in `failure/result.json`.

## Side Structure

Each side has numbered outer-cycle directories. Do not write node artifacts
directly under `generator/` or `adversary/`.

```text
generator/
  workspace/               # live operational files, not output artifacts
  cycle_001/
  cycle_002/

adversary/
  workspace/               # live operational files, not output artifacts
  cycle_001/
  cycle_002/
```

The live workspace contains files the agent or scripts need to run:

```text
workspace/
  .current_cycle
  .current_refinement
  .current_node
  domain.pddl
  problems/
  policy.txt
  check.sh
  execute.sh
  plan.sh
  prove.sh
  benchmark.sh             # adversary only
```

These files are general to the side session, not specific to one refinement.
They may be refreshed, but they are not authoritative output. Node-local
snapshots are authoritative.

`agent_calls/` and backend scratch directories are not part of the output
structure. Backend scratch for agent invocation belongs outside the run output
tree. Node-local `*.prompt.md` and `*.response.txt` files are the authoritative
agent-call record.

The live workspace scripts are diagnostic helpers. If a human or agent runs
them, they write optional node-local diagnostic directories under the currently
marked node, for example `checks/check_NNN/`, `exec_checks/run_NNN/`, or
`plan_checks/run_NNN/`. These are debugging artifacts, not authoritative
orchestrator validation. The authoritative orchestrator checks are the
`reformat/repair_attempt_NNN/check/` and validation `trials/` directories documented below.

## Generator Cycle

```text
generator/cycle_001/
  enter/
    meta.json
    policy.txt
    problem_pool/
      domain.pddl
      problems/
      solvable/
      batches.json
  refinement_001/
  refinement_002/
  exit/
    meta.json
    committed_policy.txt
```

A generator cycle enter snapshots only the current policy and current problem
pool. Generator proposals read the current policy plus any available
counterexample, witness-trace, successor, and plan-trace artifact paths; there is no separate generator
proposal node.

A generator cycle exit owns the committed candidate for that outer-loop visit.
Use `committed_policy.txt`; do not also write `exit/policy.txt`. There should
be no corresponding top-level `policy_<i>.txt` copy.

A generator refinement owns one internal self-improvement attempt:

```text
generator/cycle_001/refinement_001/
  propose/
    meta.json
    propose.prompt.md
    propose.response.txt
    policy.begin.txt
    policy.end.txt
  reformat/
    policy.end.txt       # Node-local formatted policy used by execute/prove when initial parse succeeds
    repair_attempt_001/  # Present only after parser rejection; one outer syntax-repair attempt
      policy.input.txt   # Immutable failed candidate for this repair attempt
      policy.scratch.txt # Agent may edit only this scratch copy in place
      policy.diff        # Diff from policy.input.txt to policy.scratch.txt
      repair.prompt.md
      repair.response.txt
      error.json         # Parser error that motivated this repair
      error.md
      check/
        policy.input.txt     # policy.scratch.txt checked by the parser
        policy.repaired.txt  # Accepted formatted policy; current_sketch_path points here
        result.json          # Typed parser result
        stdout.txt           # Diagnostic script stdout, when applicable
        stderr.txt           # Parser diagnostics, when applicable
  execute/
    trials/
      trial_001/
        meta.json
        execute/
          <problem-stem>/
            _mcp_invocations/
            manifest.json                                # find_solution mode, budgets, rollouts, and evidence paths (JSON only)
            summary.{psv,md,json}                        # unified evidence index
            failures.{psv,md,json}                       # one row per representative failure (index into failures/<id>/)
            successes.{psv,md,json}                      # one row per successful rollout witness trace (index into successes/<id>/)
            dicts/
              features.{psv,md,json}                     # run-global dictionary: f0,f1,… -> feature symbol
              rules.{psv,md,json}                        # run-global dictionary: r0,r1,… -> rule symbol
              actions.{psv,md,json}                      # run-global dictionary: a0,a1,… -> ground action
              atoms.{psv,md,json}                        # run-global dictionary: p0,p1,… -> ground atom (+ kind, including static)
            failures/
              <id>/                                      # one dir per failure; <id> already encodes the category
                witness.{psv,md,json}                    # witness state or cycle
                witness_trace.{psv,md,json}              # path to the witness (when one exists)
                successors.{psv,md,json}                 # 1-step successor frontier of the witness
                plan_trace.{psv,md,json}                 # FF plan trace from an open-state witness, when available
            successes/
              <id>/                                      # one dir per successful rollout
                witness_trace.{psv,md,json}              # complete successful rollout witness trace
        outcome.json
  prove/
    trials/
      trial_001/
        meta.json
        prove/
          <problem-stem>/
            _mcp_invocations/
            manifest.json                                # find_solution mode, budgets, rollouts, and evidence paths (JSON only)
            summary.{psv,md,json}                        # unified evidence index
            failures.{psv,md,json}                       # one row per failure (index into failures/<id>/)
            successes.{psv,md,json}                      # successful witness traces filling unused evidence capacity
            dicts/
              features.{psv,md,json}                     # run-global dictionary: f0,f1,… -> feature symbol
              rules.{psv,md,json}                        # run-global dictionary: r0,r1,… -> rule symbol
              actions.{psv,md,json}                      # run-global dictionary: a0,a1,… -> ground action
              atoms.{psv,md,json}                        # run-global dictionary: p0,p1,… -> ground atom (+ kind, including static)
            failures/
              <id>/                                      # one dir per failure; <id> already encodes the category
                witness.{psv,md,json}                    # witness state or cycle
                witness_trace.{psv,md,json}              # path to the witness (when one exists)
                successors.{psv,md,json}                 # 1-step successor frontier of the witness
                plan_trace.{psv,md,json}                 # FF plan trace from an open-state witness, when available
            successes/
              <id>/
                witness_trace.{psv,md,json}              # successful witness trace when the evidence cap has room
        outcome.json
```

Everything for one failure is local to `failures/<id>/` (`witness`, and — when they
exist — `witness_trace`/`successors`/`plan_trace`), and the run-global alias dictionaries
live under `dicts/`. Successful evidence is witness-trace-only under `successes/<id>/`.
Every produced witness/witness_trace/successor/plan_trace/summary/dictionary artifact is rendered
in all three formats — `.psv` (compact, LLM-facing, the default fed to prompts),
`.md` (aligned, human-readable), and `.json` (machine records); all three live on
disk. The `--output_format` flag selects which suffix the orchestrator references
in prompts (`psv` by default). Artifact files carry only short aliases
(`fK`/`rK`/`aK`/`pK`, and for module programs also `MK`/`mK`) that resolve against
the dictionaries under `dicts/` (`features`/`rules`/`actions`/`atoms`, plus
`modules`/`memory` for module programs).

The four optional evidence families default to disabled. `--solution-witness`,
`--witness-trace`, `--plan-trace`, and `--successors` independently enable construction of
their artifacts. A solution witness is the failing execute/proof state; a witness trace is
the path leading to that state. Disabled fields may remain in internal result dictionaries,
but their values, paths, filenames, and guidance are removed when the Propose prompt is rendered.
`atoms.*` is the run-global atom
vocabulary for emitted and plan-trace states; it includes static atoms, but
`[facts]` rows repeat only per-state dynamic fluent/derived atoms. `plan_trace.*`
is FF planner evidence from an open-state witness, not policy/module-program
execution; its rows use planning-state ids and action aliases only, while
module/memory context remains in the witness headers. Plan-trace states contribute
to `atoms.*` but do not emit `[facts]`. `manifest.json` and the per-node
`_mcp_invocations/` records stay JSON-only.

`generator/cycle_N/refinement_N/propose/policy.end.txt` is the proposed
candidate snapshot for that refinement. `policy.begin.txt` is the input snapshot
for the node that wrote it.

The proposed candidate for the refinement is `propose/policy.end.txt`; after
reformat succeeds, validation uses the node-local formatted
`reformat/policy.end.txt`. The canonical committed candidate for the outer-cycle
visit is `exit/committed_policy.txt`.

`trials/` is for orchestrator-invoked authoritative checks. Each task is checked
with its own `<problem-stem>/` artifact directory because Runir MCP execution and
proof tools are single-task tools. If execution fails on several tasks, the
orchestrator still runs the whole solvable pool and aggregates all failing task
items into one execute verdict.

## Adversary Cycle

```text
adversary/cycle_001/
  enter/
    meta.json
    policy.txt
    problem_pool/
      domain.pddl
      problems/
      solvable/
      batches.json
  refinement_001/
  refinement_002/
  exit/
    meta.json
    verdict.json
```

A adversary cycle exit owns the adversarial verdict for that outer-loop visit.
It should not rewrite the candidate policy as a side-root artifact. If it finds
a counterexample, the exit node records that decision in `verdict.json`; if it
accepts the policy as likely general, it records that decision there too.

An adversary refinement owns one reformat/benchmark/validation attempt:

```text
adversary/cycle_001/refinement_001/
  reformat/
    policy.end.txt       # Node-local formatted policy used by benchmark/execute/prove when initial parse succeeds
    repair_attempt_001/  # Present only after parser rejection; one outer syntax-repair attempt
      policy.input.txt
      policy.scratch.txt
      policy.diff
      repair.prompt.md
      repair.response.txt
      error.json
      error.md
      check/
        policy.input.txt
        policy.repaired.txt
        result.json          # Typed parser result
        stdout.txt           # Diagnostic script stdout, when applicable
        stderr.txt           # Parser diagnostics, when applicable
  benchmark_propose/
    meta.json
    benchmark_propose.prompt.md
    benchmark_propose.response.txt
    benchmark_proposal.json
  benchmark_create/
    attempts/
      attempt_001/
        meta.json
        benchmark_proposal.json        # input config proposal for this attempt
        sample/
          _mcp_invocations/
          summary.json
          summary.md
        solvability/
          <problem-stem>/
            _mcp_invocations/
            summary.json
            summary.md
            task.json
            raw/
              stdout.txt
              stderr.txt
        generated_batch/
          domain.pddl
          problems/
            *.pddl
          solvable/
            *.pddl
          batches.json
        outcome.json                   # accepted/discarded + reason
    staged_batch/                      # solvable, content-distinct probes
      domain.pddl
      problems/
        *.pddl
      solvable/
        *.pddl
      batches.json
    meta.json
  execute/
    trials/
      trial_001/
        meta.json
        execute/
          <problem-stem>/
            _mcp_invocations/
            manifest.json                                # find_solution mode, budgets, rollouts, and evidence paths (JSON only)
            summary.{psv,md,json}                        # unified evidence index
            failures.{psv,md,json}                       # one row per representative failure (index into failures/<id>/)
            successes.{psv,md,json}                      # one row per successful rollout witness trace (index into successes/<id>/)
            dicts/
              features.{psv,md,json}                     # run-global dictionary: f0,f1,… -> feature symbol
              rules.{psv,md,json}                        # run-global dictionary: r0,r1,… -> rule symbol
              actions.{psv,md,json}                      # run-global dictionary: a0,a1,… -> ground action
              atoms.{psv,md,json}                        # run-global dictionary: p0,p1,… -> ground atom (+ kind, including static)
            failures/
              <id>/                                      # one dir per failure; <id> already encodes the category
                witness.{psv,md,json}                    # witness state or cycle
                witness_trace.{psv,md,json}              # path to the witness (when one exists)
                successors.{psv,md,json}                 # 1-step successor frontier of the witness
                plan_trace.{psv,md,json}                 # FF plan trace from an open-state witness, when available
            successes/
              <id>/                                      # one dir per successful rollout
                witness_trace.{psv,md,json}              # complete successful rollout witness trace
        outcome.json
  prove/
    trials/
      trial_001/
        meta.json
        prove/
          <problem-stem>/
            _mcp_invocations/
            manifest.json                                # find_solution mode, budgets, rollouts, and evidence paths (JSON only)
            summary.{psv,md,json}                        # unified evidence index
            failures.{psv,md,json}                       # one row per failure (index into failures/<id>/)
            successes.{psv,md,json}                      # successful witness traces filling unused evidence capacity
            dicts/
              features.{psv,md,json}                     # run-global dictionary: f0,f1,… -> feature symbol
              rules.{psv,md,json}                        # run-global dictionary: r0,r1,… -> rule symbol
              actions.{psv,md,json}                      # run-global dictionary: a0,a1,… -> ground action
              atoms.{psv,md,json}                        # run-global dictionary: p0,p1,… -> ground atom (+ kind, including static)
            failures/
              <id>/                                      # one dir per failure; <id> already encodes the category
                witness.{psv,md,json}                    # witness state or cycle
                witness_trace.{psv,md,json}              # path to the witness (when one exists)
                successors.{psv,md,json}                 # 1-step successor frontier of the witness
                plan_trace.{psv,md,json}                 # FF plan trace from an open-state witness, when available
            successes/
              <id>/
                witness_trace.{psv,md,json}              # successful witness trace when the evidence cap has room
        outcome.json
```

`adversary/benchmark_runs/`, `adversary/generated_batches/`, and side-root
`adversary/trials/` are invalid. Benchmark proposal artifacts belong to
`benchmark_propose/`; sampling, per-problem solvability checks, and staged
benchmark artifacts belong to `benchmark_create/`. Each generated problem is checked
with its own `solvability/<problem-stem>/` artifact directory because
`tyr.planning.prove_solvability` is a single-task tool. Solvable probes are
content-deduplicated and staged outside the learning pool. If validation finds
semantic failures, the execute or prove node owns a `promoted_batch/`
containing only those explicitly named failing tasks. Passing and
resource-limited probes are never promoted; their task files and validation
metadata remain in the staging/validation artifacts.

As on the generator side, `trials/` is for orchestrator-invoked authoritative
checks. Optional workspace diagnostic checks may exist as node-local debugging
artifacts, but they are not used for routing.

## Problem Pool Artifacts

Problem pools are output artifacts whenever a side stages, promotes, or tests a batch.
They should be copied into the node that made the decision instead of relying on
mutable workspace paths.

```text
problem_pool/
  domain.pddl
  problems/
    *.pddl
  solvable/
    *.pddl
  batches.json
```

`batches.json` records each generated or inherited batch with the generator
configuration, solvability status, discarded tasks, and relative artifact paths.
Generated probes keep invalid, unsolvable, duplicate, and over-budget tasks out
of the staged validation set, while retaining those raw tasks and rejection
metadata in the producing refinement for auditability. Each base
configuration's deterministic seed window records `seed_start` and exclusive
`seed_stop`; seedless generators record one concrete task configuration.
Solvability records point to the
single-task `task.json` and `summary.json` artifacts produced for each generated
problem.

## Counterexample Pools

Adversary counterexamples are solvable tasks plus execution/proof artifacts
showing where the current policy fails. Only explicitly named semantic failures
are copied into the cumulative generator learning pool. The pool is
content-deduplicated; there is no whole-batch fallback. Passing and
resource-limited tasks remain unpromoted. If filenames collide with different
content, writers allocate a non-conflicting suffix.

## MCP Invocation Artifacts

Every MCP call should have a durable invocation record under the node that made
the call:

```text
<node-output>/_mcp_invocations/<timestamp-or-seq>-<tool>/
  cmd.json
  args.json
  result.json
  stdout.txt
  stderr.txt
```

Pass a node-local `output_dir` to MCP tools so summaries, witness traces,
counterexamples, and solvability records stay near the node that requested
them. Top-level `_mcp_invocations/` is invalid.

## Parser And Reformat Errors

Parser/reformat errors are node output. For example, if a proposal check fails:

```text
RuntimeError: unexpected token at offset 246.
policy.txt:12:33
            (:rule ...)
                                ^
```

then the parser failure is recorded in the first repair attempt. The repair
attempt directory should contain:

```text
generator/cycle_001/refinement_001/reformat/repair_attempt_001/
  policy.input.txt
  policy.scratch.txt
  policy.diff
  repair.prompt.md
  repair.response.txt
  error.json
  error.md
  result.json              # Typed parser result
  stdout.txt               # Diagnostic stdout, when applicable
  stderr.txt               # Parser diagnostics, when applicable
  check/
    policy.input.txt
    policy.repaired.txt  # present only after the scratch repair parses
    result.json            # Typed parser result
    stdout.txt             # Diagnostic stdout, when applicable
    stderr.txt             # Parser diagnostics, when applicable
```


## Excluded Shapes

These shapes must not be produced:

- top-level `result.json`
- top-level `agent_transcripts.jsonl`
- top-level `policy_<i>.txt` and `policy.txt`
- side-root checks, trials, benchmark runs, generated batches, plan checks,
  prove checks, execute checks, or termination checks
- side-root or top-level `agent_calls/`
- backend scratch directories under `generator/workspace/`, `adversary/workspace/`,
  or either side root
- numbered singleton bookends such as `initialize/initialize_1/` or
  `finalize/finalize_1/`
- duplicated finalize machine-readable aggregates such as `finalize/meta.json`
  or `finalize/summary.json` when `finalize/result.json` already contains the
  data
- duplicate generator exit snapshots such as both `exit/policy.txt` and
  `exit/committed_policy.txt`
- top-level `_mcp_invocations/`
- overwritten output files that should instead live under a fresh numbered
  directory
