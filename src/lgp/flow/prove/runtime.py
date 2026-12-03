"""Runtime behavior for prove nodes."""

from __future__ import annotations

from typing import Any

from lgp.flow.execute.runtime import route_generator_terminal_verdict, route_adversary_terminal_verdict
from lgp.flow.prove.types import GeneratorProveRoute, AdversaryProveRoute
from lgp.flow.validation import Verdict, run_prove_stage
from lgp.runtime.shared import append_event


def exec_generator_prove(shared: dict[str, Any]) -> Verdict:
    return run_prove_stage(shared, side="generator", phase_label="generator:prove")


def post_generator_prove(shared: dict[str, Any], verdict: Verdict) -> GeneratorProveRoute:
    if verdict.solved:
        append_event(
            shared, "Generator Prove", "Routing",
            f"Outcome: {verdict.detail}.\nNext: Commit the policy.",
        )
        return "solved"
    return route_generator_terminal_verdict(shared, verdict)


def exec_adversary_prove(shared: dict[str, Any]) -> Verdict:
    return run_prove_stage(shared, side="adversary", phase_label="adversary:prove")


def post_adversary_prove(shared: dict[str, Any], verdict: Verdict) -> AdversaryProveRoute:
    return route_adversary_terminal_verdict(shared, verdict)
