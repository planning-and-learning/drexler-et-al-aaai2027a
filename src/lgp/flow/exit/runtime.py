"""Runtime behavior for exit nodes."""

from __future__ import annotations

from typing import Any

from pathlib import Path
from lgp.enums import ExitVerdictStatus
from lgp.keys import Keys
from pytyr_mcp.keys import Keys as TyrKeys

from lgp.flow.exit.types import GeneratorExitRoute, AdversaryExitRoute
from lgp.runtime.run_result import DoneReason
from lgp.runtime.runir_api import validation_state, winner_candidate
from lgp.runtime.shared import write_json_once, write_once, append_event, node_output_dir


def post_generator_exit(shared: dict[str, Any]) -> GeneratorExitRoute:
    path = shared.get("current_sketch_path")
    out = node_output_dir(shared)
    write_json_once(out / "meta.json", {Keys.GAN_ROUND: shared.get("gan_round"), Keys.SKETCH_INDEX: shared.get("sketch_index")})
    if path and Path(path).exists():
        committed = write_once(out / "committed_policy.txt", Path(path).read_text(encoding="utf-8"))
        path = committed
        shared["current_sketch_path"] = committed
    shared["committed_policy_path"] = str(path) if path else None
    shared["committed_policy_text"] = shared.get("current_sketch_text")
    state = validation_state(shared)
    state.committed_candidate = (
        winner_candidate(shared, committed=False) if path else None
    )
    sketch_index = int(shared.get(Keys.SKETCH_INDEX, 0))
    shared["committed_sketch_index"] = sketch_index
    outcomes = shared.setdefault("adversary_task_outcomes", {})
    assert isinstance(outcomes, dict)
    outcomes[sketch_index] = {}
    rec = shared.get("current_batch")
    if rec and rec.get(Keys.SOLVABLE) and shared.get("prove_result") is not None:
        n = len(rec[Keys.SOLVABLE])
        shared["proved_frontier"] = {"batches": [rec[TyrKeys.NAME]], "denominator": n, "proved": n, "resource": 0}
    shared["gan_round"] += 1
    shared["adversary_round"] = 0
    shared["adversary_inconclusive_streak"] = 0
    append_event(
        shared, "Generator Exit", "Complete",
        f"Outcome: Policy {shared.get(Keys.SKETCH_INDEX)} was committed for adversarial round {shared.get(Keys.GAN_ROUND)}.\nNext: Hand the policy to the adversary.",
    )
    return "policy"


def post_adversary_exit(shared: dict[str, Any]) -> AdversaryExitRoute:
    cfg = shared["config"]
    out = node_output_dir(shared)
    write_json_once(out / "meta.json", {Keys.GAN_ROUND: shared.get("gan_round"), Keys.SKETCH_INDEX: shared.get("sketch_index")})
    if shared.get("last_counterexample"):
        counterexample = shared.get("last_counterexample")
        if shared.get("gan_round", 0) >= cfg.gan_max_rounds:
            shared["done_reason"] = shared.get("done_reason") or DoneReason.GAN_CAP
            shared["last_counterexample"] = None
            write_json_once(out / "verdict.json", {Keys.STATUS: ExitVerdictStatus.GENERALIZE, Keys.REASON: DoneReason.GAN_CAP, Keys.DISCARDED_COUNTEREXAMPLE: counterexample})
            append_event(
                shared, "Adversary Exit", "Stopped",
                f"Limits: {cfg.gan_max_rounds} adversarial rounds.\nOutcome: The round limit was reached.\nNext: Finalize the best policy.",
            )
            return "generalize"
        write_json_once(out / "verdict.json", {Keys.STATUS: ExitVerdictStatus.COUNTEREXAMPLE, Keys.COUNTEREXAMPLE: counterexample})
        append_event(
            shared, "Adversary Exit", "Routing",
            "Outcome: A counterexample is available.\nNext: Return it to the generator.",
        )
        return "counterexample"
    reason = shared.get("done_reason") or DoneReason.SUCCESS
    if reason == DoneReason.INCONCLUSIVE:
        write_json_once(
            out / "verdict.json",
            {
                Keys.STATUS: ExitVerdictStatus.INCONCLUSIVE,
                Keys.REASON: reason,
                Keys.DETAIL: shared.get("boundary_reason"),
            },
        )
        append_event(
            shared, "Adversary Exit", "Inconclusive",
            "Outcome: Validation remained unresolved; no generalization claim was established.\nNext: Finalize the run as inconclusive.",
        )
        return "inconclusive"
    write_json_once(out / "verdict.json", {Keys.STATUS: ExitVerdictStatus.GENERALIZE, Keys.REASON: reason})
    append_event(
        shared, "Adversary Exit", "Routing",
        "Outcome: No counterexample remains.\nNext: Finalize the generalizing policy.",
    )
    return "generalize"
