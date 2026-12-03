"""Runtime behavior for reformat nodes."""

from __future__ import annotations

import json
import shutil
from pathlib import Path
from typing import Any, cast

from pyrunir_mcp.keys import Keys as RunirKeys

from lgp.keys import Keys

from lgp.flow.benchmark_refinement.runtime import prepare_adversary_replay
from lgp.flow.reformat.repair import commit_repaired_sketch, run_syntax_repair
from lgp.flow.reformat.types import ReformatResult, ReformatRoute
from lgp.runtime.runir_api import validation_state
from lgp.runtime.shared import write_once, append_event, node_output_dir


def _write_error_files(check_dir: Path, *, category: str, message: str) -> None:
    check_dir.mkdir(parents=True, exist_ok=True)
    text = message if message.endswith("\n") else message + "\n"
    (check_dir / "error.md").write_text(text, encoding="utf-8")
    (check_dir / "error.json").write_text(
        json.dumps(
            {
                RunirKeys.CATEGORY: category,
                Keys.MESSAGE: message,
            },
            indent=2,
            sort_keys=True,
        )
        + "\n",
        encoding="utf-8",
    )


def _side(shared: dict[str, Any]) -> str:
    phase = str(shared.get("current_phase") or "")
    side, _, _node = phase.partition(":")
    return side if side in {"generator", "adversary"} else "generator"


def _check_dir(shared: dict[str, Any]) -> Path:
    return node_output_dir(shared, "checks", "check_001")


def _source_sketch_path(shared: dict[str, Any]) -> Path | None:
    sketch = shared.get("current_sketch_path") or shared.get("empty_sketch_path")
    return Path(sketch) if sketch else None


def ensure_reformat_sketch(shared: dict[str, Any], check_dir: Path) -> Path | None:
    active = shared.get("active_reformat_sketch_path")
    if active:
        return Path(active)
    source = _source_sketch_path(shared)
    if source is None:
        return None
    candidate = node_output_dir(shared) / "policy.end.txt"
    text = source.read_text(encoding="utf-8")
    write_once(candidate, text)
    input_path = check_dir / "policy.input.txt"
    if not input_path.exists():
        write_once(input_path, text)
    shared["active_reformat_sketch_path"] = str(candidate)
    return candidate


def _run_reformat_tool(
    shared: dict[str, Any],
    check_dir: Path | None = None,
    *,
    sketch_path: Path | None = None,
) -> ReformatResult:
    check_dir = check_dir or _check_dir(shared)
    sketch = sketch_path or ensure_reformat_sketch(shared, check_dir)
    if sketch is None:
        return {"ok": True, "error": ""}
    if sketch_path is not None:
        check_dir.mkdir(parents=True, exist_ok=True)
        input_path = check_dir / "policy.input.txt"
        if not input_path.exists():
            write_once(input_path, sketch.read_text(encoding="utf-8"))
    try:
        state = validation_state(shared)
        if state.current_candidate is None:
            state.current_candidate = state.policy(
                shared["paths"].domain_pddl, sketch
            )
        check_dir.mkdir(parents=True, exist_ok=True)
        (check_dir / "result.json").write_text(
            json.dumps(
                {
                    RunirKeys.PRIMARY: {RunirKeys.SUCCESSFUL: True},
                    Keys.SKETCH_FILE: str(sketch),
                },
                indent=2,
                sort_keys=True,
            )
            + "\n",
            encoding="utf-8",
        )
        return {"ok": True, "error": "", "formatted_path": sketch}
    except Exception as exc:
        detail = str(exc).strip()
        _write_error_files(check_dir, category="parser_error", message=detail)
        return {"ok": False, "error": detail, "tool_error": False}


def _adopt_initial_check_for_repair(shared: dict[str, Any], check_dir: Path, attempt: int) -> Path:
    attempt_dir = node_output_dir(shared, f"repair_attempt_{attempt:03d}")
    if check_dir.exists():
        for child in check_dir.iterdir():
            target = attempt_dir / child.name
            if target.exists():
                continue
            shutil.move(str(child), str(target))
        try:
            check_dir.rmdir()
            check_dir.parent.rmdir()
        except OSError:
            pass
    return attempt_dir


def exec_reformat(shared: dict[str, Any]) -> ReformatResult:
    check_dir = _check_dir(shared)
    result = _run_reformat_tool(shared, check_dir)
    if result["ok"] or result.get("tool_error"):
        return result

    side = _side(shared)
    cap = int(getattr(shared["config"], "syntax_repair_max_attempts", 0))
    if cap <= 0:
        return result

    parser_error = result["error"]
    _adopt_initial_check_for_repair(shared, check_dir, 1)
    append_event(
        shared, f"{side} reformat", "Retrying",
        (
            f"Attempt: 1 of {cap}.\n"
            f"Outcome: The candidate did not parse: {parser_error[-1200:] or 'parse failed'}\n"
            "Next: Ask the agent for a syntax-only repair."
        ),
    )
    last_error = parser_error
    repair_candidate = Path(shared["active_reformat_sketch_path"])
    for attempt in range(1, cap + 1):
        repair = run_syntax_repair(shared, last_error, attempt, candidate_path=repair_candidate)
        if not repair["ok"]:
            append_event(
                shared, f"{side} reformat", "Retrying",
                f"Attempt: {attempt} of {cap}.\nOutcome: {repair['error']}\nNext: Try the next bounded repair.",
            )
            continue
        scratch_path = Path(str(repair.get("scratch_path")))
        repair_check_dir = node_output_dir(shared, f"repair_attempt_{attempt:03d}", "check")
        retry = _run_reformat_tool(shared, repair_check_dir, sketch_path=scratch_path)
        if retry["ok"]:
            validated_path = repair_check_dir / "policy.repaired.txt"
            validated_path.write_text(scratch_path.read_text(encoding="utf-8"), encoding="utf-8")
            repaired_path = commit_repaired_sketch(shared, repair, validated_path)
            append_event(
                shared, f"{side} reformat", "Passed",
                f"Attempt: {attempt} of {cap}.\nOutcome: The repaired candidate parsed successfully.\nNext: Commit the repair.",
            )
            return {
                "ok": True,
                "error": "",
                "repaired": True,
                "repair_attempts": attempt,
                "repaired_path": repaired_path,
                "formatted_path": repaired_path,
            }
        repair_candidate = scratch_path
        last_error = retry["error"]
        append_event(
            shared, f"{side} reformat", "Retrying",
            (
                f"Attempt: {attempt} of {cap}.\n"
                f"Outcome: The repair is still invalid: {last_error[-1200:] or 'parse failed'}\n"
                "Next: Try the next bounded repair."
            ),
        )

    return {"ok": False, "error": last_error, "repaired": False, "repair_attempts": cap}


def _commit_formatted_sketch(shared: dict[str, Any], result: ReformatResult) -> None:
    path = result.get("formatted_path") or shared.get("active_reformat_sketch_path")
    if path:
        formatted = Path(path)
        shared["current_sketch_path"] = formatted
        if formatted.exists():
            shared["current_sketch_text"] = formatted.read_text(encoding="utf-8")
    shared.pop("active_reformat_sketch_path", None)


def _clear_active_reformat(shared: dict[str, Any]) -> None:
    shared.pop("active_reformat_sketch_path", None)


def post_generator_reformat(shared: dict[str, Any], result: ReformatResult) -> ReformatRoute:
    if result["ok"]:
        _commit_formatted_sketch(shared, result)
        shared["syntax_error"] = None
        detail = "candidate sketch parsed successfully."
        if result.get("repaired"):
            detail = f"candidate sketch parsed successfully after {result.get('repair_attempts')} syntax repair attempt(s)."
        append_event(shared, "Generator Reformat", "Complete", f"Outcome: {detail}\nNext: Execute the candidate.")
        return "ok"
    if result.get("tool_error"):
        _clear_active_reformat(shared)
        shared["boundary_reason"] = result["error"]
        append_event(
            shared, "Generator Reformat", "Tool Error",
            f"Outcome: {result['error'][-1200:] or 'Reformat tool failed.'}\nNext: Stop and report the integration error.",
        )
        return "failed"
    _clear_active_reformat(shared)
    shared["syntax_error"] = result["error"]
    generator = cast(dict[str, Any], shared["generator"])
    generator["last_ce_traces"] = result["error"]
    generator.pop("last_ce_result", None)
    append_event(
        shared, "Generator Reformat", "Rejected",
        f"Outcome: {result['error'][-1200:] or 'Parse failed.'}\nNext: Ask the generator for another candidate.",
    )
    return "parse_error"


def post_adversary_reformat(shared: dict[str, Any], result: ReformatResult) -> ReformatRoute:
    if result["ok"]:
        _commit_formatted_sketch(shared, result)
        shared["syntax_error"] = None
        detail = "committed sketch parsed successfully."
        if result.get("repaired"):
            detail = f"committed sketch parsed successfully after {result.get('repair_attempts')} syntax repair attempt(s)."
        replay = prepare_adversary_replay(shared)
        next_step = (
            "Replay the historical adversarial probe pool."
            if replay
            else "Propose a fresh adversarial benchmark."
        )
        append_event(shared, "Adversary Reformat", "Complete", f"Outcome: {detail}\nNext: {next_step}")
        return "replay" if replay else "ok"
    if result.get("tool_error"):
        _clear_active_reformat(shared)
        shared["boundary_reason"] = result["error"]
        append_event(
            shared, "Adversary Reformat", "Tool Error",
            f"Outcome: {result['error'][-1200:] or 'Reformat tool failed.'}\nNext: Stop and report the integration error.",
        )
        return "failed"
    _clear_active_reformat(shared)
    shared["syntax_error"] = result["error"]
    append_event(
        shared, "Adversary Reformat", "Rejected",
        f"Outcome: {result['error'][-1200:] or 'Parse failed.'}\nNext: Return to benchmark refinement.",
    )
    return "parse_error"
