"""Prompt construction for the generator propose phase."""

from __future__ import annotations

from pathlib import Path

from lgp.flow.contracts import GeneratorNodeShared
from lgp.runtime.common import format_prove_traces
from lgp.runtime.workspace import WORKSPACE_UNSOLVABILITY_CLASSIFIER

_PROMPT_DIR = Path(__file__).with_name("prompts")
PROPOSE = (_PROMPT_DIR / "PROPOSE.md").read_text(encoding="utf-8")


def _deadend_classifier_path(shared: GeneratorNodeShared, ws: Path) -> str | None:
    path = getattr(shared.get("config"), "unsolvability_classifier_file", None)
    if not path:
        return None
    workspace_copy = ws / WORKSPACE_UNSOLVABILITY_CLASSIFIER
    return workspace_copy.as_posix() if workspace_copy.exists() else WORKSPACE_UNSOLVABILITY_CLASSIFIER


def _series(items: list[str], conjunction: str = "and") -> str:
    if len(items) == 1:
        return items[0]
    if len(items) == 2:
        return f"{items[0]} {conjunction} {items[1]}"
    return f"{', '.join(items[:-1])}, {conjunction} {items[-1]}"


def _artifact_guidance(shared: GeneratorNodeShared) -> str:
    config = shared["config"]
    evidence: list[str] = []
    if config.solution_witness:
        evidence.append("solution-witness")
    if config.witness_trace:
        evidence.append("witness-trace")
    if config.successors:
        evidence.append("successor")
    if config.plan_trace:
        evidence.append("plan-trace")

    parts = [
        "Use the counterexample task, category, and status below."
        if evidence
        else "Use the counterexample task below."
    ]
    if evidence:
        parts.append(f"Read the referenced {_series(evidence)} files before proposing.")
    if config.solution_witness:
        parts.append("Use solution-witness contents as the failing execution or proof state.")
    if config.witness_trace:
        parts.append(
            "Use witness_trace contents to distinguish initial open states, later dead ends, "
            "cycles, and successful policy executions."
        )
    if config.plan_trace:
        parts.append(
            "Treat plan_trace files as FF planner evidence from open policy states: "
            "they show a task-level route to a goal, not policy execution."
        )
    comparisons: list[str] = []
    if config.witness_trace:
        comparisons.append("witness traces")
    if config.successors:
        comparisons.append("successor frontiers")
    if config.plan_trace:
        comparisons.append("plan traces")
    if comparisons:
        parts.extend([
            f"When artifacts include hstar or hlmcut, compare them along {_series(comparisons)}.",
            "hstar is exact when available; hlmcut is an admissible lower bound with hlmcut <= hstar.",
            "Treat hstar=inf as a true dead-end signal; hlmcut=inf detects a relaxed dead end "
            "and is sufficient for deadness, but finite hlmcut may miss real dead ends.",
        ])
    if evidence:
        parts.append(
            "Resolve [facts] pK aliases through dicts/atoms.*, and remember that static atoms "
            "are listed in atoms.* but not repeated in per-state [facts] rows."
        )
    return " ".join(parts)


def build_proposal_prompt(shared: GeneratorNodeShared) -> str:
    generator = shared.get("generator") or {}
    ws = Path(generator.get("ws", ""))
    sketch_path = ws / "policy.txt"
    deadend_classifier_path = _deadend_classifier_path(shared, ws)
    config = shared["config"]
    result = generator.get("last_ce_result")
    traces = (
        format_prove_traces(
            result,
            max_evidence_per_task=config.validation_num_rollouts,
            output_format=config.output_format,
            include_solution_witness=config.solution_witness,
            include_witness_trace=config.witness_trace,
            include_successors=config.successors,
            include_plan_trace=config.plan_trace,
        )
        if isinstance(result, dict)
        else generator.get("last_ce_traces")
    )
    has_evidence = any((
        config.solution_witness,
        config.witness_trace,
        config.successors,
        config.plan_trace,
    ))
    context_instruction = (
        "Before emitting a policy, read the domain/problem paths listed in this message and read the current policy file below. If a dead-end classifier path is listed, read it before proposing because its features may reveal useful dead-end structure. If counterexample evidence paths are listed, read the named files before proposing. If multiple tasks fail, inspect enough task-specific files to determine whether the same abstraction failure explains all of them."
        if has_evidence
        else "Before emitting a policy, read the domain/problem paths listed in this message and read the current policy file below. If a dead-end classifier path is listed, read it before proposing because its features may reveal useful dead-end structure. Use the counterexample tasks below to diagnose the policy."
    )
    parts = [
        "## Required Proposal Context",
        "",
        context_instruction,
        "",
        "## Current Policy Path",
        "",
        "```text",
        sketch_path.as_posix(),
        "```",
    ]
    if deadend_classifier_path:
        parts.extend([
            "",
            "## Dead-End Classifier Path",
            "",
            "Read this classifier before proposing. It is used by execute/prove to mark known dead-end states, and its declared features may reveal useful resource or reachability conditions. Its classifier language differs from the policy language: do not copy classifier syntax, DNF expressions, or `(:classifier ...)` forms verbatim. Translate only the semantic feature ideas into valid policy features and rules.",
            "",
            "```text",
            deadend_classifier_path,
            "```",
        ])
    if traces:
        parts.extend([
            "",
            "## Current Counterexample Evidence" if has_evidence else "## Current Counterexamples",
            "",
            _artifact_guidance(shared),
            "",
            "```text",
            str(traces).strip(),
            "```",
        ])
    else:
        parts.extend([
            "",
            "## Initial Proposal",
            "",
            "No counterexample is available yet. Read the domain and all current problem files before proposing the first non-empty policy.",
        ])
    parts.append(PROPOSE)
    return "\n".join(parts)
