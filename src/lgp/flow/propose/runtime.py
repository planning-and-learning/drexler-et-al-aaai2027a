"""Runtime behavior for the generator propose phase."""

from __future__ import annotations

from pathlib import Path
from typing import Any, cast

from lgp.flow.contracts import GeneratorNodeShared
from lgp.keys import Keys
from lgp.flow.propose.prompts import build_proposal_prompt
from lgp.flow.propose.types import ProposePrep, ProposeResult, ProposeRoute
from lgp.runtime.harness.agent import AgentError, AgentResult
from lgp.runtime.harness.prompts import extract_sketch
from lgp.runtime.phase_agent import run_phase_agent
from lgp.runtime.run_result import DoneReason
from lgp.runtime.runir_api import validation_state
from lgp.runtime.shared import (
    append_event,
    node_output_dir,
    write_json_once,
    write_sketch,
    write_sketch_begin,
)


PROPOSE_PHASE = "propose"
PROPOSE_PHASE_LABEL = "generator:propose"


def write_proposal_artifacts(
    output_dir: Path,
    *,
    gan_round: int | None,
    generator_iters: int | None,
    sketch_index: int,
) -> None:
    write_json_once(
        output_dir / "meta.json",
        {
            Keys.GAN_ROUND: gan_round,
            Keys.GENERATOR_ITERS: generator_iters,
            Keys.SKETCH_INDEX: sketch_index,
        },
    )


def prepare_propose(shared: GeneratorNodeShared) -> ProposePrep:
    runtime_shared = cast(dict[str, Any], shared)
    output_dir = node_output_dir(runtime_shared)
    config = shared["config"]
    if shared.get("generator_iters", 0) >= config.generator_max_iters:
        runtime_shared["done_reason"] = runtime_shared.get("done_reason") or DoneReason.GENERATOR_CAP
        append_event(
            runtime_shared,
            "Generator Propose",
            "Stopped",
            (
                f"Limits: {config.generator_max_iters} generator proposals.\n"
                "Outcome: The cumulative proposal limit was reached.\n"
                "Next: Finalize without launching another agent call."
            ),
        )
        return ProposePrep(shared, output_dir, "", False)

    shared["generator_iters"] = shared.get("generator_iters", 0) + 1
    write_sketch_begin(runtime_shared)
    return ProposePrep(
        shared=shared,
        output_dir=output_dir,
        prompt=build_proposal_prompt(shared),
        allowed=True,
    )


def extract_proposed_sketch(shared: GeneratorNodeShared, result: AgentResult | None) -> str:
    body = extract_sketch(result.text) if result is not None else None
    ws = shared["generator"]["ws"]
    if body is None and shared["config"].agent_dry_run_dir is not None and (ws / "policy.txt").exists():
        body = (ws / "policy.txt").read_text(encoding="utf-8")
    if body is None:
        raise AgentError("generator propose produced no sketch return value")
    return body


def exec_propose(prep: ProposePrep) -> ProposeResult | None:
    if not prep.allowed:
        return None
    result = run_phase_agent(
        cast(dict[str, Any], prep.shared),
        "generator",
        PROPOSE_PHASE,
        prep.prompt,
        persist_session=True,
    )
    return ProposeResult(
        agent_result=result,
        sketch_text=extract_proposed_sketch(prep.shared, result),
    )


def commit_generator_proposal(shared: GeneratorNodeShared, prep: ProposePrep, result: ProposeResult) -> int:
    ws = shared["generator"]["ws"]
    body = result.sketch_text
    (ws / "policy.txt").write_text(body.rstrip() + "\n", encoding="utf-8")
    index = shared["sketch_index"] + 1
    runtime_shared = cast(dict[str, Any], shared)
    path = write_sketch(runtime_shared, index, body)
    shared["sketch_index"] = index
    shared["current_sketch_text"] = body
    shared["current_sketch_path"] = path
    validation_state(runtime_shared).current_candidate = None
    shared["patched"] = True
    write_proposal_artifacts(
        prep.output_dir,
        gan_round=shared.get("gan_round"),
        generator_iters=shared.get("generator_iters"),
        sketch_index=index,
    )
    return index


def post_propose(
    shared: GeneratorNodeShared,
    prep: ProposePrep,
    result: ProposeResult | None,
) -> ProposeRoute:
    if result is None:
        return "failed"
    index = commit_generator_proposal(shared, prep, result)
    append_event(
        cast(dict[str, Any], shared), "Generator Propose", "Complete",
        f"Outcome: Policy candidate {index} was emitted.\nNext: Reformat and validate the candidate.",
    )
    return "default"
