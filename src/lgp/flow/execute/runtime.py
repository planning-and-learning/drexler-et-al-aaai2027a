"""Runtime behavior for execute nodes."""

from __future__ import annotations

import hashlib
from typing import Any, cast

from pyrunir_mcp.keys import Keys as RunirKeys

from lgp.enums import BenchmarkVerdictStatus, ToolCategory
from lgp.flow import prompts
from lgp.flow.benchmark_refinement.runtime import (
    promote_staged_failures,
    release_staged_benchmark,
)
from lgp.flow.execute.types import AdversaryExecuteRoute, GeneratorExecuteRoute
from lgp.flow.validation import (
    Verdict,
    accumulate_counterexamples,
    failing_task_names,
    run_execute_stage,
)
from lgp.keys import Keys
from lgp.runtime.run_result import DoneReason
from lgp.runtime.shared import append_event, note_failure_signature


def exec_generator_execute(shared: dict[str, Any]) -> Verdict | None:
    return run_execute_stage(shared, side="generator", phase_label="generator:execute")


def post_generator_execute(shared: dict[str, Any], verdict: Verdict | None) -> GeneratorExecuteRoute:
    if verdict is None or verdict.solved:
        detail = "Execution passed." if verdict is None else verdict.detail
        append_event(
            shared,
            "Generator Execute",
            "Routing",
            f"Outcome: {detail}\nNext: Prove the retained tasks.",
        )
        return "ok"
    return route_generator_terminal_verdict(shared, verdict)


def route_generator_terminal_verdict(shared: dict[str, Any], verdict: Verdict) -> GeneratorExecuteRoute:
    cfg = shared["config"]
    generator = shared["generator"]
    stage = "Validation" if verdict.stage == "none" else verdict.stage.title()
    phase = f"Generator {stage}"
    if verdict.solved:
        append_event(
            shared,
            phase,
            "Routing",
            f"Outcome: {verdict.detail}.\nNext: Commit the policy.",
        )
        return "solved"
    generator["last_ce_traces"] = verdict.traces
    generator["last_ce_result"] = verdict.result
    sketch = shared.get("current_sketch_text") or ""
    signature = f"gen|{verdict.category}|sketch={hashlib.sha1(sketch.encode()).hexdigest()[:12]}"
    if shared["generator_iters"] >= cfg.generator_max_iters:
        shared["done_reason"] = shared.get("done_reason") or DoneReason.GENERATOR_CAP
        append_event(
            shared,
            phase,
            "Stopped",
            (
                f"Limits: {cfg.generator_max_iters} generator iterations.\n"
                f"Outcome: {verdict.detail}.\n"
                "Next: Finalize without handing the failed policy to the adversary."
            ),
        )
        return "failed"
    if note_failure_signature(shared, signature):
        if shared["redesign_escalations"] < cfg.generator_max_redesign_escalations:
            shared["redesign_escalations"] += 1
            generator["redesign_note"] = prompts.REDESIGN_NOTE
            shared["repeat_failures"] = 0
            shared["last_failure_sig"] = None
            append_event(
                shared,
                phase,
                "Retrying",
                (
                    f"Attempt: redesign {shared['redesign_escalations']} of {cfg.generator_max_redesign_escalations}.\n"
                    "Outcome: The same counterexample class repeated.\n"
                    "Next: Propose a redesigned policy."
                ),
            )
            return "unsolved"
        shared["done_reason"] = shared.get("done_reason") or DoneReason.NO_PROGRESS
        append_event(
            shared,
            phase,
            "Stopped",
            "Outcome: The same counterexample class repeated after all redesign attempts.\nNext: Finalize.",
        )
        return "failed"
    append_event(
        shared,
        phase,
        "Routing",
        (
            f"Attempt: generator iteration {shared['generator_iters']} of {cfg.generator_max_iters}.\n"
            f"Outcome: {verdict.detail}.\n"
            "Next: Propose a revised policy."
        ),
    )
    return "unsolved"


def exec_adversary_execute(shared: dict[str, Any]) -> Verdict | None:
    return run_execute_stage(shared, side="adversary", phase_label="adversary:execute")


def post_adversary_execute(shared: dict[str, Any], verdict: Verdict | None) -> AdversaryExecuteRoute:
    if verdict is None:
        append_event(
            shared,
            "Adversary Execute",
            "Routing",
            "Outcome: Execution passed.\nNext: Prove the retained tasks.",
        )
        return "ok"
    # A concrete execute verdict means no task remains for proof (for example all
    # tasks hit a resource limit). Route it now so the next proposal sees that outcome.
    return route_adversary_terminal_verdict(shared, verdict)


def route_adversary_terminal_verdict(shared: dict[str, Any], verdict: Verdict) -> AdversaryExecuteRoute:
    cfg = shared["config"]
    adversary = shared["adversary"]
    replay_active = bool(shared.get("adversary_replay_active"))
    last_task_outcome = shared.get(Keys.LAST_TASK_OUTCOME)
    if not replay_active and isinstance(last_task_outcome, dict):
        cast(dict[str, Any], last_task_outcome).update({
            Keys.STAGE: verdict.stage,
            RunirKeys.CATEGORY: verdict.category,
            Keys.DETAIL: verdict.detail,
            Keys.VERIFIED: verdict.verified,
            Keys.EXECUTED_FRONTIER: shared.get("executed_frontier"),
            Keys.PROVED_FRONTIER: shared.get("proved_frontier"),
        })
    stage = "Validation" if verdict.stage == "none" else verdict.stage.title()
    phase = f"Adversary {stage}"
    if verdict.category == ToolCategory.TOOL_ERROR:
        release_staged_benchmark(shared)
        shared["adversary_replay_active"] = False
        shared["boundary_reason"] = verdict.detail
        append_event(
            shared,
            phase,
            "Tool Error",
            f"Outcome: {verdict.detail}.\nNext: Stop and report the integration error.",
        )
        return "failed"
    if verdict.counterexample:
        failing = failing_task_names(verdict)
        promoted = promote_staged_failures(shared, failing)
        if promoted is None:
            release_staged_benchmark(shared)
            shared["adversary_replay_active"] = False
            shared["boundary_reason"] = "counterexample verdict named no staged failing task"
            append_event(
                shared,
                phase,
                "Tool Error",
                (
                    "Outcome: The validation result could not be matched to a staged task.\n"
                    "Next: Stop and report the integration error."
                ),
            )
            return "failed"
        shared["adversary_replay_active"] = False
        shared["last_counterexample"] = {
            "traces": verdict.traces,
            "result": verdict.result,
            "detail": verdict.detail,
            "category": verdict.category,
        }
        accumulate_counterexamples(shared, verdict)
        append_event(
            shared,
            phase,
            "Routing",
            f"Outcome: {verdict.detail}.\nNext: Return the counterexample to the generator.",
        )
        return "unsolved"
    release_staged_benchmark(shared)
    shared["adversary_replay_active"] = False
    if replay_active:
        if not verdict.verified:
            shared["done_reason"] = shared.get("done_reason") or DoneReason.INCONCLUSIVE
            shared["boundary_reason"] = verdict.detail
            append_event(
                shared,
                "Adversary Replay",
                "Inconclusive",
                (
                    f"Outcome: Historical replay was resource-limited: {verdict.detail}.\n"
                    "Next: Finalize without a generalization claim."
                ),
            )
            return "inconclusive"
        shared["adversary_inconclusive_streak"] = 0
        append_event(
            shared,
            "Adversary Replay",
            "Complete",
            "Outcome: Every historical probe passed conclusively.\nNext: Propose a fresh adversarial benchmark.",
        )
        return "unlikely"
    retained_resources = int(shared.get(Keys.N_RESOURCE_LIMITED_PROBES, 0))
    if verdict.verified and retained_resources:
        shared["done_reason"] = shared.get("done_reason") or DoneReason.INCONCLUSIVE
        shared["boundary_reason"] = (
            f"{retained_resources} canonical probe task(s) remain resource-limited"
        )
        append_event(
            shared,
            "Adversary Validation",
            "Inconclusive",
            (
                f"Outcome: {shared['boundary_reason']}; a later passing batch does not "
                "reclassify those tasks.\n"
                "Next: Finalize without a generalization claim."
            ),
        )
        return "inconclusive"
    signal = adversary.get("signal", BenchmarkVerdictStatus.PROBE)
    if not verdict.verified:
        streak = int(shared["adversary_inconclusive_streak"]) + 1
        shared["adversary_inconclusive_streak"] = streak
        shared["benchmark_rejection"] = (
            f"{verdict.detail}; propose a smaller instance of the same attack hypothesis"
        )
        if streak >= cfg.adversary_max_unverifiable_rounds:
            shared["done_reason"] = shared.get("done_reason") or DoneReason.INCONCLUSIVE
            shared["boundary_reason"] = verdict.detail
            append_event(
                shared,
                "Adversary Validation",
                "Inconclusive",
                (
                    f"Outcome: {streak} consecutive probes were unresolved; no generalization claim was established.\n"
                    "Next: Finalize the run as inconclusive."
                ),
            )
            return "inconclusive"
        append_event(
            shared,
            "Adversary Validation",
            "Retrying",
            (
                f"Attempt: unresolved probe {streak} of {cfg.adversary_max_unverifiable_rounds}.\n"
                f"Outcome: This probe was inconclusive: {verdict.detail}.\n"
                "Next: Propose a smaller instance of the same attack hypothesis."
            ),
        )
        return "unlikely"

    shared["adversary_inconclusive_streak"] = 0
    shared["adversary_round"] += 1
    if (
        signal == BenchmarkVerdictStatus.LIKELY
        or shared["adversary_round"] >= cfg.adversary_max_rounds
    ):
        why = (
            "the agent requested finalization after a conclusive passing probe"
            if signal == BenchmarkVerdictStatus.LIKELY
            else f"the {cfg.adversary_max_rounds}-round conclusive probe limit was reached"
        )
        append_event(
            shared,
            "Adversary Validation",
            "Routing",
            f"Outcome: Validation passed conclusively and {why}.\nNext: Finalize.",
        )
        return "likely"
    append_event(
        shared,
        "Adversary Validation",
        "Routing",
        (
            f"Attempt: round {shared['adversary_round']} of {cfg.adversary_max_rounds}.\n"
            "Outcome: Validation passed conclusively; the adversary requested another probe.\n"
            "Next: Refine the benchmark."
        ),
    )
    return "unlikely"
