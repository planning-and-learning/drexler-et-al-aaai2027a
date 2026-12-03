# Runtime

`runtime/` contains reusable infrastructure and setup code used by the flow. It
must stay free of node-specific orchestration and generator/adversary phase
semantics.

## What belongs here

- Run configuration and result reporting: `config.py`, `run_result.py`,
  `stability.py`.
- CLI/run entry plumbing that initializes shared state and executes the built
  flow: `main.py`.
- Generic shared-state utilities, logging, path allocation, idempotent artifact
  writes, and terminal helpers: `shared.py`, `paths.py`, `terminal.py`,
  `console.py`.
- MCP invocation infrastructure and tool-error normalization: `mcp.py`.
- Agent/backend harness code that launches or resumes an agent process:
  `harness/agent.py`.
- Generic prompt parsing/rendering helpers used by the harness:
  `harness/prompts.py`.
- Workspace setup and reusable shell wrappers: `workspace.py` and
  `templates/*.sh.j2`.
- General text/trace/transcript helpers that do not decide phase routing:
  `common.py`.

## What does not belong here

- PocketFlow node classes.
- Generator/adversary phase implementations.
- Phase post-routing decisions such as `solved`, `unsolved`, `likely`,
  `unlikely`, `failed`, or loop/escalation handling.
- Execute/prove validation policy, counterexample accumulation, benchmark
  refinement semantics, or proposal behavior. Those belong in `flow/`.
- Flow prompt documents or flow prompt templates. Those belong in `flow/docs`,
  `flow/templates`, or phase-local prompt directories.
- Any duplicate shadow implementation of a flow phase.

## Layering

`runtime/` is below `flow/`:

```text
runtime/
  config.py                # run configuration schema/defaults
  main.py                  # build shared state, run the flow, write result
  shared.py                # generic shared-state/artifact/path helpers
  paths.py                 # output/workspace path model
  mcp.py                   # MCP subprocess invocation and errors
  workspace.py             # agent workspace setup
  harness/
    agent.py               # backend agent process harness
    prompts.py             # generic prompt parsing/rendering helpers
  templates/
    *.sh.j2                # workspace setup shell wrappers only
```

Runtime helpers may be called by `flow/`, but they should not need to know which
phase called them except through generic labels used for artifact paths or logs.
If a function must understand generator versus adversary behavior, benchmark
acceptance, proof routing, or proposal semantics, move it up into `flow/`.
