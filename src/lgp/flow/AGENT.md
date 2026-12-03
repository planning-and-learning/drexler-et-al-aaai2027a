# Flow

`flow/` contains the agentic pipeline definition and all phase-specific behavior.
It is the layer that knows about generator/adversary roles, PocketFlow nodes,
phase routing, validation semantics, and prompt resources.

## What belongs here

- Graph assembly and routing: `graph.py`, `flow.py`, and phase-to-phase wiring.
- Phase packages such as `enter/`, `propose/`, `reformat/`,
  `execute/`, `prove/`, `benchmark_refinement/`, `exit/`, `initialize/`, and
  `finalize/`. Adversary benchmark proposal and benchmark creation live as
  separate nodes inside `benchmark_refinement/`.
- Node classes in each phase package's `node.py`.
- Phase implementation code in each phase package's `runtime.py`.
- Phase-local typed payloads/routes in each phase package's `types.py`.
- Flow contracts and shared flow state slices in `contracts.py`.
- Flow-level validation semantics in `validation.py`, including execute/prove
  verdicts, counterexample accumulation, and execute-before-prove control.
- Prompt construction for flow agents in `prompts.py`, phase prompt builders, and
  prompt Markdown under phase-local `prompts/` directories.
- Shared prompt documents under `docs/` and flow prompt templates under
  `templates/`.

## What does not belong here

- Backend process launching, CLI invocation, subprocess handling, or MCP adapter
  mechanics. Put those in `runtime/`.
- Generic filesystem/path helpers that are not specific to a flow phase.
- Workspace shell setup helpers such as `check.sh`, `execute.sh`, `prove.sh`,
  `plan.sh`, or `benchmark.sh` templates. Those are runtime setup resources.
- Global run configuration, run result classification, terminal node plumbing, or
  console output helpers unless they are genuinely flow-specific.
- Duplicate generator/adversary directory trees. Phase packages are flat; role
  differences are represented by role-specific node classes/functions inside the
  same phase package.

## Layering

`flow/` may import from `runtime/` for low-level helpers, setup, configuration,
MCP invocation, workspace construction, logging, and path utilities.

`runtime/` must not import phase packages from `flow/` to implement business
logic. Runtime code should be reusable infrastructure; it should not decide the
pipeline route or own generator/adversary phase semantics.

The intended structure is:

```text
flow/
  graph.py                 # assemble generator/adversary subflows
  flow.py                  # top-level flow construction entry point
  contracts.py             # typed shared-state slices and flow contracts
  prompts.py               # shared flow prompt builders
  validation.py            # execute/prove validation semantics
  docs/                    # shared prompt rules/scope/input-file contracts
  templates/               # flow prompt templates
  <phase>/
    node.py                # PocketFlow node class(es)
    runtime.py             # phase behavior and post-routing helpers
    types.py               # typed prep/result/route payloads
    prompts.py             # only when the phase owns prompt construction
    prompts/*.md           # only when the phase owns prompt text
```

When adding behavior, first ask whether it is a pipeline phase decision. If yes,
put it in `flow/`. If it is reusable setup or IO machinery needed by multiple
phases, put it in `runtime/`.
