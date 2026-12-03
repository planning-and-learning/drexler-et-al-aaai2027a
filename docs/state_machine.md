# State Machine

This document is the natural-language control-flow contract for one run. See `docs/output.md` for the matching artifact layout.

## Learning Objective

Learn a generalized policy that solves a parameterized planning domain. The adversary grows an adversarial curriculum of solvable tasks until it can no longer find a useful counterexample or a run cap forces finalization.

## Learned Artifact

The learned artifact is a Runir policy: DL features plus abstract transition rules whose effects force a well-founded measure to decrease toward the goal. Proposal prompts directly name the current policy, domain/problem paths, generator source, and relevant failure artifacts.

## Agent Contract

Agents are text-return components. They do not call MCP tools, run workspace scripts, edit files, or create tasks directly.

- Generator proposal phases return one complete policy block.
- Adversary benchmark phases return one JSON object with `verdict`, `intent`,
  a `configs` array containing exactly `adversary_num_configs` seedless
  configuration hypotheses (five by default), and optional `notes`. Agents
  never provide `seed`; for seed-capable generators the orchestrator allocates
  disjoint consecutive seed windows, while a seedless generator produces one
  task per configuration.

The state machine writes returned artifacts, calls MCP tools, stores invocation summaries and full counterexample files, and routes based on node return values.


`generator_max_iters` and `adversary_max_iters` bound logical proposal calls over
the complete learning run; neither resets when the GAN re-enters a side. The
first proposal is iteration 1. Malformed, duplicate, unsolvable, rejected, and
timed-out proposals consume their logical iteration, while backend transport
retries and syntax-only repairs use their own limits. A proposal cap is checked
before launching the next agent call.

## Top-Level Flow

```text
policy = initialize_empty_policy()

while true:
    adversary_result = adversary_subflow(policy)
    if adversary_result in {generalize, inconclusive}:
        finalize(policy, adversary_result)
        stop
    policy = generator_subflow(policy, accumulated_counterexamples)
```

Current implementation wiring:

```text
Initialize -> Adversary
Adversary --counterexample--> Generator
Adversary --generalize-----> Finalize
Adversary --inconclusive---> Finalize
Generator --policy--------> Adversary
Finalize --done-----------> stop
```

## Adversary Subflow

The adversary tries to break the current policy by proposing seedless generator
configurations. Python validates the JSON, expands each configuration through
its deterministic seed window when the generator accepts `seed`, samples and
solvability-filters every generated task, and content-deduplicates the survivors.
These tasks remain staged outside the training pool while validation runs.
Only concrete execution or proof failures are promoted into the content-unique,
failure-only learning pool; passing and resource-limited probes remain
unpromoted.

```text
AdversaryEnter -> Reformat -> BenchmarkPropose -> BenchmarkCreate -> Execute -> Prove
Reformat --parse/tool_error--> failed
BenchmarkPropose --retry-----> BenchmarkPropose (next refinement)
BenchmarkCreate --retry------> BenchmarkPropose (next refinement)
BenchmarkCreate --failed-----> failed
Execute --ok----------------> Prove
Execute --unlikely----------> BenchmarkPropose (next refinement)
Execute --unsolved----------> AdversaryExit(counterexample)
Execute --tool_error--------> failed
Prove --unlikely------------> BenchmarkPropose (next refinement)
Execute --inconclusive------> AdversaryExit(inconclusive)
Prove --unsolved------------> AdversaryExit(counterexample)
Prove --likely--------------> AdversaryExit(generalize)
Prove --tool_error----------> failed
Prove --inconclusive--------> AdversaryExit(inconclusive)
```

The first adversary attempt is one refinement: reformat, benchmark proposal, benchmark creation, execution, and proof all share `refinement_001`. Retry edges go back to `Benchmark Propose` and start the next adversary refinement, so the next benchmark proposal sees the latest rejection summary. Rejected benchmark proposals do not count as successful adversary rounds.

## Generator Subflow

The generator hardens the policy against accumulated adversary counterexamples.

```text
GeneratorEnter -> Propose -> Reformat -> Execute -> Prove
Reformat --parse_error--> Propose (syntax repair or next refinement)
Reformat --tool_error---> failed
Execute --unsolved------> Propose (next refinement)
Execute --tool_error----> failed
Prove --unsolved--------> Propose (next refinement)
Prove --tool_error------> failed
Prove --solved----------> GeneratorExit(policy)
```

## Phase Responsibilities

`Initialize` creates the empty baseline policy, records generator source/signature metadata, and starts the adversary.
`AdversaryEnter` snapshots the current policy and current problem pool into the adversary workspace.
`Reformat` validates syntax and may run bounded syntax-only repair before routing.
`BenchmarkPropose` asks for exactly `adversary_num_configs` seedless attack
hypotheses. Each seed-capable configuration receives
`adversary_max_seed_attempts` disjoint consecutive seeds from the global
cursor; `seed_stop` is exclusive. A seedless generator produces exactly one
task per configuration.
Held-out generation uses its own target, batch size, and proposal limit. Each round requests the smaller of the configured batch size and remaining target. Each next learning or held-out proposal receives the immediately prior task outcome so it can resize upward or downward.
`BenchmarkCreate` samples, solvability-filters, content-deduplicates, and stages
the concrete tasks without adding them to the learning pool.
`Adversary Execute` validates staged tasks sequentially until each
configuration reaches its distinct-counterexample or unverifiable-task cap.
Any execution failure skips proof. `Adversary Prove` validates only
execution-passing tasks and uses the same per-configuration caps.
`AdversaryExit` hands promoted failures to the generator or routes a conclusive
or inconclusive result to finalization.
`GeneratorEnter` copies the current policy and accumulated counterexamples into the generator workspace.
`Propose` writes the returned candidate policy.
`Reformat` validates syntax and may run bounded syntax-only repair before routing.
`Generator Execute` cheaply checks the candidate on every accumulated training task.
`Generator Prove` runs the stronger state-bounded proof when execution passes.
`GeneratorExit` commits the solved candidate for the next adversary cycle.
`Finalize` writes the final result and winner policy.

## Validation Semantics

Validation runs parser/format checks, cheap greedy execution rollouts, and
state-bounded proof. `adversary_batch_size` is the per-configuration cap on distinct concrete
semantic counterexample tasks, not a proposal/configuration count. A saturated
configuration is skipped while the remaining configurations continue. Execution
skips proof if it found any failure; otherwise proof uses the same cap. Each task's rollout
seed starts at zero and `validation_num_rollouts` defaults to one. Resource
limits are inconclusive: the task and its metadata remain on disk and it never
enters the learning pool as a policy failure. Validation stops the proposal
after `adversary_max_unverifiable_tasks` resource-limited tasks instead of
spending the per-task budget on every remaining seed. Without a counterexample,
the stopped proposal is inconclusive.

## Generalization Test

A conclusive passing probe advances the verified adversary-round counter.
`LIKELY` or the verified-round cap may then route to normal finalization.
A proposal is unresolved when any base configuration produces no solvable task
or validation reaches a resource bound. Unresolved proposals do not advance
the verified counter and do not establish that the policy held. Reaching
`adversary_max_unverifiable_rounds` consecutive unresolved proposals finalizes
cleanly with `done_reason=inconclusive`; the summary makes no generalization
claim.

## Counterexamples

Counterexamples are solvable tasks with concrete execution/proof failures:
failed rollouts, open proof states, dead-end states, cycles, one-step successor
frontiers, and optional FF plan traces. Only the explicitly named failing tasks
are content-deduplicated into the cumulative generator problem pool.

## Routing Invariants

- Adversary counterexamples flow to the generator.
- Generator committed policies flow back to the adversary.
- Generator parse failures stay inside reformat while bounded syntax repair is available. Each repair attempt edits `policy.scratch.txt` in its own `repair_attempt_NNN/` directory and validates it under `repair_attempt_NNN/check/`; only after the repair budget is exhausted does the flow route back to `Propose`. Generator tool failures route to `failed`.
- Generator execute/prove counterexamples route back to `Propose`.
- Rejected adversary benchmark proposals route back to `BenchmarkPropose` without incrementing the successful adversary round count.
- Solvable adversary probes remain staged; only explicitly named semantic
  failures are promoted into the cumulative learning pool. There is no
  whole-batch fallback.
- Adversary `unlikely` results route back to `BenchmarkPropose`.
- Adversary execute/prove tool failures route to `failed`, not to generator counterexamples.
- Adversary `likely` results route to `Finalize`.
- Durable artifacts are node-owned; `workspace/` is scratch state only.
- Repeated unresolved adversary probes route to clean inconclusive finalization,
  not to a generalization verdict.
