"""Entrypoint: run the prompt-prove-patch flow for a domain.

    prompt-prove-patch --domain_name blocks_3 --backend codex \
        --model gpt-5.6-sol --reasoning-effort max

Use ``--agent-dry-run-dir <dir>`` to exercise the whole orchestration with canned
agent responses and zero LLM calls. The canned file per agent phase is
``<dir>/<phase>.txt``: one file per agent phase, such as ``propose.txt`` or
``benchmark_propose.txt``.

The flow is wrapped so it always ends in a clean, recorded terminal state: any
error/hang is caught, attributed to the current phase, and written to
``result.json``; the watchdog and FSM dead-end guard turn would-be hangs/loops
into recorded reasons. Exit code 0 = clean termination, 2 = pipeline failure.
"""

from __future__ import annotations

import argparse
import os
import sys
import time
import traceback
from pyrunir_mcp.enums import DumpFormat

from lgp.keys import Keys
from lgp.model_profiles import CODEX_REASONING_EFFORTS
from typing import Any

from .config import RunConfig
from lgp.flow.flow import DeadEndError, build_flow
from .run_result import DoneReason, classify
from .shared import WatchdogStop, init_shared, write_result
from .mcp import ToolError


def parse_args(argv: list[str] | None = None) -> RunConfig:
    p = argparse.ArgumentParser(
        description="Run the prompt-prove-patch flow.",
        argument_default=argparse.SUPPRESS,
        allow_abbrev=False,
    )

    general = p.add_argument_group("Run")
    general.add_argument("--domain_name", required=True)
    general.add_argument("--backend", choices=("claude", "codex"))
    general.add_argument("--model")
    general.add_argument(
        "--reasoning_effort", "--reasoning-effort",
        choices=CODEX_REASONING_EFFORTS,
        help="Codex reasoning effort (default: max for the default Sol model).",
    )
    general.add_argument("--python")
    general.add_argument("--unsolvability_classifier_file")

    validation = p.add_argument_group("Validation and task generation")
    validation.add_argument(
        "--validation_max_num_states", "--validation-max-num-states", type=int
    )
    validation.add_argument(
        "--validation_num_rollouts", "--validation-num-rollouts", type=int
    )
    validation.add_argument(
        "--execute_max_time_s", "--execute-max-time-s", type=float
    )
    validation.add_argument("--prove_max_time_s", "--prove-max-time-s", type=float)
    validation.add_argument("--solvability_max_num_states", type=int)
    validation.add_argument(
        "--solvability_max_time_s", "--solvability-max-time-s", type=float
    )

    ablation = p.add_argument_group("Ablation")
    ablation.add_argument(
        "--solution_witness",
        "--solution-witness",
        action=argparse.BooleanOptionalAction,
    )
    ablation.add_argument(
        "--witness_trace",
        "--witness-trace",
        action=argparse.BooleanOptionalAction,
    )
    ablation.add_argument(
        "--plan_trace",
        "--plan-trace",
        action=argparse.BooleanOptionalAction,
    )
    ablation.add_argument(
        "--successors",
        action=argparse.BooleanOptionalAction,
    )

    generator = p.add_argument_group("Generator phase")
    generator.add_argument(
        "--generator_max_iters",
        "--generator-max-iters",
        type=int,
        help="Maximum logical policy proposals over the complete learning run.",
    )
    generator.add_argument(
        "--generator_max_repeat_failures",
        "--generator-max-repeat-failures",
        type=int,
    )
    generator.add_argument(
        "--generator_max_redesign_escalations",
        "--generator-max-redesign-escalations",
        type=int,
    )

    verifier = p.add_argument_group("Adversary/verifier phase")
    verifier.add_argument(
        "--adversary_num_configs", "--adversary-num-configs", type=int,
        help="Number of seedless generator configurations per adversary proposal.",
    )
    verifier.add_argument(
        "--adversary_task_seed_start", "--adversary-task-seed-start", type=int,
        help="First deterministic task-generator seed.",
    )
    verifier.add_argument(
        "--adversary_max_seed_attempts", "--adversary-max-seed-attempts", type=int,
        help="Consecutive task-generator seeds allocated per proposed configuration.",
    )
    verifier.add_argument(
        "--adversary_batch_size", "--adversary-batch-size", type=int,
        help="Maximum distinct counterexample tasks retained per proposed configuration.",
    )
    verifier.add_argument(
        "--adversary_max_unverifiable_tasks",
        "--adversary-max-unverifiable-tasks",
        type=int,
        help="Maximum resource-limited tasks inspected per proposed configuration.",
    )
    verifier.add_argument(
        "--adversary_max_iters",
        "--adversary-max-iters",
        type=int,
        help="Maximum logical benchmark proposals over the complete learning run.",
    )
    verifier.add_argument(
        "--adversary_max_rounds", "--adversary-max-rounds", type=int,
        help="Maximum verified all-pass probe rounds before likely finalization.",
    )
    verifier.add_argument(
        "--adversary_max_unverifiable_rounds",
        "--adversary-max-unverifiable-rounds",
        type=int,
        help="Consecutive unresolved probes before clean inconclusive finalization.",
    )

    guards = p.add_argument_group("Cross-phase learning guards")
    guards.add_argument("--gan_max_rounds", "--gan-max-rounds", type=int)
    guards.add_argument("--run_watchdog_s", "--run-watchdog-s", type=float)
    guards.add_argument("--run_max_node_steps", "--run-max-node-steps", type=int)

    agent = p.add_argument_group("Agent and repair")
    agent.add_argument(
        "--agent_workspace_timeout_s", "--agent-workspace-timeout-s", type=float
    )
    agent.add_argument("--agent_timeout_s", type=float)
    agent.add_argument("--agent_max_retries", "--agent-max-retries", type=int)
    agent.add_argument("--agent_retry_wait_s", type=float)
    agent.add_argument(
        "--agent_session",
        "--agent-session",
        action=argparse.BooleanOptionalAction,
        help="Enable resumed learning-side agent sessions.",
    )
    agent.add_argument(
        "--syntax_repair_max_attempts", "--syntax-repair-max-attempts", type=int
    )

    artifacts = p.add_argument_group("Run isolation and artifacts")
    artifacts.add_argument("--output_format", choices=tuple(item.value for item in DumpFormat))
    artifacts.add_argument("--run_root")
    artifacts.add_argument("--run_id")
    artifacts.add_argument(
        "--agent_dry_run_dir",
        "--agent-dry-run-dir",
        help="Directory of canned per-phase agent responses (no LLM calls).",
    )

    config = RunConfig(**vars(p.parse_args(argv)))
    if config.run_id is None:
        config.run_id = time.strftime("%Y%m%d-%H%M%S") + f"-{os.getpid()}"
    return config

def run_flow(config: RunConfig) -> dict[str, Any]:
    """Run one flow to completion and return the result.json dict.

    Never raises for in-flow problems: errors, hangs (watchdog), and dead-ends
    are caught and recorded. Setup validation errors are raised by the caller
    before this point (fail-fast).
    """
    shared = init_shared(config)
    failure: dict[str, Any] | None = None
    try:
        build_flow(config).run(shared)
    except WatchdogStop as exc:
        shared["done_reason"] = DoneReason.WATCHDOG
        shared.setdefault("boundary_reason", str(exc))
    except DeadEndError as exc:
        shared["done_reason"] = DoneReason.DEAD_END
        failure = {Keys.PHASE: shared.get("current_phase"), Keys.TYPE: "DeadEndError",
                   Keys.MESSAGE: str(exc), Keys.TRACEBACK: traceback.format_exc()}
    except ToolError as exc:
        failure = {Keys.PHASE: shared.get("current_phase"), Keys.TYPE: "ToolError",
                   Keys.MESSAGE: str(exc), Keys.ARTIFACT_DIR: str(exc.artifact_dir) if exc.artifact_dir else None,
                   Keys.TRACEBACK: traceback.format_exc()}
    except Exception as exc:  # noqa: BLE001 - we must never crash the pipeline
        failure = {Keys.PHASE: shared.get("current_phase"), Keys.TYPE: type(exc).__name__,
                   Keys.MESSAGE: str(exc), Keys.TRACEBACK: traceback.format_exc()}
    result = write_result(shared, failure)
    return result


def main(argv: list[str] | None = None) -> int:
    config = parse_args(argv)
    config.validate()  # fail-fast on bad setup, before any run dirs/flow
    result = run_flow(config)
    rr = classify(result)
    print(f"done_reason={rr.done_reason} category={rr.category} phase={rr.phase_at_end}")
    if result.get(Keys.OUTPUT_DIR):
        print(f"output_dir={result[Keys.OUTPUT_DIR]}")
    if rr.failure:
        print(f"failure: {rr.failure[Keys.TYPE]}: {rr.failure[Keys.MESSAGE]}")
    if rr.ok and result.get(Keys.OUTPUT_DIR):
        print(f"summary={result[Keys.OUTPUT_DIR]}/finalize/summary.md")
    return 0 if rr.ok else 2

if __name__ == "__main__":
    sys.exit(main())
