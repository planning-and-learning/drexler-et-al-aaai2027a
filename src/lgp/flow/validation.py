"""Stage-owned validation for Runir sketch policies."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Protocol, cast
from pyrunir_mcp.enums import RunStatus as RunirRunStatus
from pyrunir_mcp.keys import Keys as RunirKeys
from pytyr_mcp.keys import Keys as TyrKeys

from lgp.enums import BatchStatus, ToolCategory
from lgp.flow.validation_types import ToolPrimary, ToolResult, ValidationContext, Verdict
from lgp.keys import Keys


from lgp.runtime.common import format_prove_traces, solvable_problem_dir
from lgp.runtime.mcp import is_resource_status, is_time_limit
from lgp.runtime.runir_api import run_find_solution, task_identity
from lgp.runtime.shared import (
    append_event,
    copy_problem_preserving_conflicts,
    new_batch_rec,
    node_output_dir,
)


class ValidationRunConfig(Protocol):
    validation_max_num_states: int
    validation_num_rollouts: int
    adversary_batch_size: int
    adversary_max_unverifiable_tasks: int
    execute_max_time_s: float
    prove_max_time_s: float
    unsolvability_classifier_file: str | None
    output_format: str
    solution_witness: bool
    witness_trace: bool
    plan_trace: bool
    successors: bool


class ValidationPaths(Protocol):
    domain_pddl: Path


def _primary(result: ToolResult) -> ToolPrimary:
    primary = result.get(RunirKeys.PRIMARY)
    if primary is None:
        typed_primary = ToolPrimary()
        cast(dict[str, Any], result)[RunirKeys.PRIMARY] = typed_primary
        return typed_primary
    return primary


def _is_timeout_exception(exc: Exception) -> bool:
    return getattr(exc, "returncode", None) == -1 and "timed out" in str(exc).lower()


def _artifact_detail(exc: Exception) -> str:
    detail = str(exc).strip()
    artifact_dir = getattr(exc, "artifact_dir", None)
    if artifact_dir is not None:
        detail += f"\nartifact_dir={artifact_dir}"
    return detail




def _record_frontier_counts(
    shared: dict[str, Any],
    rec: dict[str, Any],
    *,
    prove_denominator: int,
    proved: int,
    prove_resource: int,
    execute_denominator: int,
    executed: int,
    execute_resource: int,
) -> None:
    if rec.get(Keys.TASK_IDENTITIES):
        sync_probe_outcome_metrics(shared)
        return
    batch = rec.get(TyrKeys.NAME)
    batches = [batch] if batch else []
    shared["proved_frontier"] = {
        "batches": batches,
        "denominator": max(prove_denominator, 0),
        "proved": max(proved, 0),
        "resource": max(prove_resource, 0),
    }
    shared["executed_frontier"] = {
        "batches": batches,
        "denominator": max(execute_denominator, 0),
        "validated": max(executed, 0),
        "resource": max(execute_resource, 0),
    }




def _task_list_summary(names: list[str], *, limit: int = 5) -> str:
    if not names:
        return "none"
    shown = ", ".join(names[:limit])
    if len(names) > limit:
        shown += f", ... (+{len(names) - limit})"
    return shown


def _log_task_event(
    shared: dict[str, Any],
    phase: str,
    heading: str,
    *,
    batch: object,
    problem: Path,
    index: int,
    total: int,
    limits: str,
    outcome: str,
    details: str | None = None,
    next_step: str | None = None,
) -> None:
    lines = [
        f"Batch: {batch}",
        f"Input task: {problem.name} ({index} of {total})",
        f"Limits: {limits}.",
        f"Outcome: {outcome}",
    ]
    if details:
        lines.append(f"Details: {details}")
    if next_step:
        lines.append(f"Next: {next_step}")
    append_event(shared, phase, heading, "\n".join(lines))


def _log_batch_summary(
    shared: dict[str, Any],
    phase: str,
    batch: object,
    *,
    passed: list[str],
    counterexamples: list[str],
    retained_inconclusive: list[str],
    tool_errors: int = 0,
    next_step: str,
) -> None:
    append_event(
        shared,
        phase,
        "Complete",
        (
            f"Batch: {batch}\n"
            "Outcome: Complete.\n"
            f"Passed: {len(passed)} ({_task_list_summary(passed)}).\n"
            f"Counterexamples: {len(counterexamples)} ({_task_list_summary(counterexamples)}).\n"
            f"Retained inconclusive: {len(retained_inconclusive)} "
            f"({_task_list_summary(retained_inconclusive)}).\n"
            f"Tool errors: {tool_errors}.\n"
            f"Next: {next_step}"
        ),
    )


def _fresh_trial_dir(trials: Path) -> Path:
    trials.mkdir(parents=True, exist_ok=True)
    for index in range(1, 10000):
        candidate = trials / f"trial_{index:03d}"
        try:
            candidate.mkdir()
            return candidate
        except FileExistsError:
            continue
    raise RuntimeError(f"could not allocate fresh trial directory under {trials}")


def write_text_exclusive_once(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8") as fh:
        fh.write(text)


def write_json_once(path: Path, data: dict[str, Any]) -> None:
    write_text_exclusive_once(path, json.dumps(data, indent=2, sort_keys=True) + "\n")


def _problem_files(rec: dict[str, Any], problem_dir: Path) -> list[Path]:
    names = rec.get(Keys.SOLVABLE, [])
    return [problem_dir / name for name in names if (problem_dir / name).exists()]


def _task_output_dir(stage_dir: Path, problem: Path) -> Path:
    output_dir = stage_dir / problem.stem
    output_dir.parent.mkdir(parents=True, exist_ok=True)
    return output_dir


def relativize_execute_result_paths(result: ToolResult, task_output_dir: Path, root: Path) -> ToolResult:
    normalized: ToolResult = {**result}
    normalized_map = cast(dict[str, Any], normalized)
    normalized_map[RunirKeys.OUTPUT_DIR] = root.resolve().as_posix()
    raw_artifacts = normalized.get(RunirKeys.ARTIFACTS)
    artifacts: dict[str, Any] = dict(raw_artifacts) if raw_artifacts is not None else {}
    for key in (Keys.MANIFEST_JSON, Keys.SUMMARY_MD):
        value = artifacts.get(key)
        if isinstance(value, str):
            path = Path(value)
            if not path.is_absolute() and ".." not in path.parts:
                artifacts[key] = (task_output_dir / path).resolve().as_posix()
            elif path.is_absolute():
                artifacts[key] = path.resolve().as_posix()
    if artifacts:
        normalized_map[RunirKeys.ARTIFACTS] = artifacts

    def normalize_items(key: str, path_keys: tuple[str, ...]) -> None:
        normalized_items: list[dict[str, Any]] = []
        raw_items: list[dict[str, Any]] | None
        if key == Keys.ITEMS:
            raw_items = normalized.get(Keys.ITEMS)
        elif key == RunirKeys.SUCCESSES:
            raw_items = normalized.get(RunirKeys.SUCCESSES)
        else:
            raw_items = None
        if raw_items is None:
            if key == Keys.ITEMS:
                normalized_map[Keys.ITEMS] = normalized_items
            elif key == RunirKeys.SUCCESSES:
                normalized_map[RunirKeys.SUCCESSES] = normalized_items
            return
        for item in raw_items:
            copied: dict[str, Any] = dict(item)
            for path_key in path_keys:
                value = copied.get(path_key)
                if isinstance(value, str):
                    path = Path(value)
                    if not path.is_absolute() and ".." not in path.parts:
                        copied[path_key] = (task_output_dir / path).resolve().as_posix()
                    elif path.is_absolute():
                        copied[path_key] = path.resolve().as_posix()
            normalized_items.append(copied)
        if key == Keys.ITEMS:
            normalized_map[Keys.ITEMS] = normalized_items
        elif key == RunirKeys.SUCCESSES:
            normalized_map[RunirKeys.SUCCESSES] = normalized_items

    normalize_items(Keys.ITEMS, (Keys.PATH, RunirKeys.WITNESS_PATH, RunirKeys.WITNESS_TRACE_PATH, RunirKeys.SUCCESSORS_PATH, RunirKeys.PLAN_TRACE_PATH))
    normalize_items(RunirKeys.SUCCESSES, (RunirKeys.WITNESS_TRACE_PATH,))
    return normalized



def _repeat_feedback_text(result: ToolResult) -> str:
    repeat = result.get(Keys.REPEAT_FAILURE)
    if not isinstance(repeat, dict):
        return ""
    text = cast(dict[str, Any], repeat).get(Keys.PROMPT_TEXT)
    return str(text).strip() if text else ""


def _attach_repeat_feedback(shared: dict[str, Any], result: ToolResult) -> None:
    text = _repeat_feedback_text(result)
    if not text:
        shared.pop("last_repeat_failure_feedback", None)
    else:
        shared["last_repeat_failure_feedback"] = text


def _combine_execute_results(
    failures: list[ToolResult], successes: list[ToolResult] | None = None
) -> ToolResult:
    items: list[dict[str, Any]] = []
    success_items: list[dict[str, Any]] = []
    task_statuses: list[dict[str, Any]] = []
    failing_tasks: list[str] = []
    categories: list[str] = []
    artifacts: dict[str, Any] = {}
    output_dir: str | None = None

    for failure in failures:
        primary = _primary(failure)
        task = primary.get(Keys.FAILING_TASK)
        if task and task not in failing_tasks:
            failing_tasks.append(task)
        status = primary.get(RunirKeys.CATEGORY) or primary.get(RunirKeys.STATUS)
        if status and status not in categories:
            categories.append(status)
        task_statuses.append({
            TyrKeys.TASK: task,
            RunirKeys.STATUS: status,
            Keys.FAILURE_CATEGORY: primary.get(Keys.FAILURE_CATEGORY) or status,
        })
        for item in failure.get(Keys.ITEMS, []):
            item_task = item.get(TyrKeys.TASK)
            if isinstance(item_task, str) and item_task not in failing_tasks:
                failing_tasks.append(item_task)
            items.append(item)
        success_items.extend(failure.get(RunirKeys.SUCCESSES, []))
        if output_dir is None:
            output_dir = failure.get(RunirKeys.OUTPUT_DIR)
            failure_artifacts = failure.get(RunirKeys.ARTIFACTS)
            if failure_artifacts is not None:
                artifacts = failure_artifacts

    for success in successes or []:
        task_statuses.extend(_primary(success).get(Keys.TASK_STATUSES, []))
        for item in success.get(RunirKeys.SUCCESSES, []):
            success_items.append(item)
        if output_dir is None:
            output_dir = success.get(RunirKeys.OUTPUT_DIR)
            success_artifacts = success.get(RunirKeys.ARTIFACTS)
            if success_artifacts is not None:
                artifacts = success_artifacts

    status = categories[0] if categories else RunirRunStatus.SUCCESS
    if len(categories) > 1:
        status = ToolCategory.MULTIPLE_EXECUTE_FAILURES
    combined: dict[str, Any] = {
        RunirKeys.PRIMARY: {
            RunirKeys.SUCCESSFUL: not failures,
            RunirKeys.CATEGORY: status,
            RunirKeys.STATUS: status,
            Keys.FAILING_TASK: failing_tasks[0] if failing_tasks else None,
            Keys.FAILING_TASKS: failing_tasks,
            Keys.FAILURE_COUNT: len(failing_tasks),
            Keys.TASK_STATUSES: task_statuses,
        },
        Keys.ITEMS: items,
        RunirKeys.SUCCESSES: success_items,
        RunirKeys.FAILURES: [cast(dict[str, Any], failure) for failure in failures],
        RunirKeys.ARTIFACTS: artifacts,
        RunirKeys.OUTPUT_DIR: output_dir,
    }
    return cast(ToolResult, combined)

def _combine_prove_failures(failures: list[ToolResult]) -> ToolResult:
    items: list[dict[str, Any]] = []
    success_items: list[dict[str, Any]] = []
    task_statuses: list[dict[str, Any]] = []
    failing_tasks: list[str] = []
    categories: list[str] = []
    failure_categories: list[str] = []
    artifacts: dict[str, Any] = {}
    output_dir: str | None = None

    for failure in failures:
        primary = _primary(failure)
        task = primary.get(Keys.FAILING_TASK)
        if task and task not in failing_tasks:
            failing_tasks.append(task)
        category = primary.get(RunirKeys.CATEGORY) or primary.get(RunirKeys.STATUS) or ToolCategory.PROOF_FAILED
        failure_category = primary.get(Keys.FAILURE_CATEGORY) or category
        categories.append(str(category))
        failure_categories.append(str(failure_category))
        task_statuses.append({
            TyrKeys.TASK: task,
            RunirKeys.STATUS: category,
            Keys.FAILURE_CATEGORY: failure_category,
        })
        for item in failure.get(Keys.ITEMS, []):
            item_task = item.get(TyrKeys.TASK)
            if isinstance(item_task, str) and item_task not in failing_tasks:
                failing_tasks.append(item_task)
            items.append(item)
        success_items.extend(failure.get(RunirKeys.SUCCESSES, []))
        if output_dir is None:
            output_dir = failure.get(RunirKeys.OUTPUT_DIR)
            failure_artifacts = failure.get(RunirKeys.ARTIFACTS)
            if failure_artifacts is not None:
                artifacts = failure_artifacts

    category = categories[0] if categories else ToolCategory.PROOF_FAILED
    failure_category = failure_categories[0] if failure_categories else category
    if len(set(failure_categories)) > 1:
        failure_category = ToolCategory.MULTIPLE_PROOF_FAILURES
    combined: dict[str, Any] = {
        RunirKeys.PRIMARY: {
            RunirKeys.SUCCESSFUL: False,
            RunirKeys.CATEGORY: category,
            RunirKeys.STATUS: category,
            Keys.FAILURE_CATEGORY: failure_category,
            Keys.FAILING_TASK: failing_tasks[0] if failing_tasks else None,
            Keys.FAILING_TASKS: failing_tasks,
            Keys.FAILURE_COUNT: len(failing_tasks),
            Keys.TASK_STATUSES: task_statuses,
        },
        Keys.ITEMS: items,
        RunirKeys.SUCCESSES: success_items,
        RunirKeys.FAILURES: [cast(dict[str, Any], failure) for failure in failures],
        RunirKeys.ARTIFACTS: artifacts,
        RunirKeys.OUTPUT_DIR: output_dir,
    }
    return cast(ToolResult, combined)


def start_trial(shared: dict[str, Any], side: str, *, index: int, rec: dict[str, Any], program_path: Path, stage: str = "validation") -> Path:
    trials = node_output_dir(shared, "trials")
    trial = _fresh_trial_dir(trials)
    n = int(trial.name.removeprefix("trial_"))
    if stage == "validation":
        (trial / "execute").mkdir()
        (trial / "prove").mkdir()
    else:
        (trial / stage).mkdir()
    write_json_once(trial / "meta.json", {
        Keys.TRIAL: n,
        Keys.SIDE: side,
        Keys.STAGE: stage,
        Keys.SKETCH_INDEX: index,
        Keys.BATCH: rec.get(TyrKeys.NAME),
        Keys.GAN_ROUND: shared.get("gan_round"),
        Keys.GENERATOR_ITERS: shared.get("generator_iters"),
        Keys.ADVERSARY_ROUND: shared.get("adversary_round"),
    })
    shared["current_trial_dir"] = str(trial)
    return trial


def _finish_trial(shared: dict[str, Any], verdict: Verdict) -> None:
    d = shared.get("current_trial_dir")
    if not d:
        return
    outcome: dict[str, Any] = {
        TyrKeys.SOLVED: verdict.solved,
        Keys.COUNTEREXAMPLE: verdict.counterexample,
        Keys.STAGE: verdict.stage,
        RunirKeys.CATEGORY: verdict.category,
        Keys.VERIFIED: verdict.verified,
        Keys.DETAIL: verdict.detail,
    }
    try:
        write_json_once(Path(d, "outcome.json"), outcome)
    except OSError:
        pass


def _ctx(shared: dict[str, Any]) -> ValidationContext:
    context = shared.setdefault("validation_context", {})
    if not isinstance(context, dict):
        context = {}
        shared["validation_context"] = context
    return cast(ValidationContext, context)


def _setup(shared: dict[str, Any]) -> tuple[ValidationRunConfig, ValidationPaths, dict[str, Any] | None, int]:
    cfg = cast(ValidationRunConfig, shared["config"])
    paths = cast(ValidationPaths, shared["paths"])
    rec_value = shared.get("current_batch")
    sketch_index = shared.get("sketch_index", 0)
    assert rec_value is None or isinstance(rec_value, dict)
    assert isinstance(sketch_index, int)
    rec = cast(dict[str, Any], rec_value) if rec_value is not None else None
    return cfg, paths, rec, sketch_index


def _counterexample_cap(cfg: ValidationRunConfig, side: str) -> int:
    if side == "adversary":
        return cfg.adversary_batch_size
    return 2**63 - 1


def _task_base_config_index(rec: dict[str, Any], task: str) -> int:
    indices = rec.get(Keys.TASK_BASE_CONFIG_INDICES)
    if isinstance(indices, dict):
        index = cast(dict[str, object], indices).get(task)
        if isinstance(index, int):
            return index
    return 0


def _task_identity_from_batch(
    shared: dict[str, Any], rec: dict[str, Any], problem: Path
) -> str:
    identities = rec.get(Keys.TASK_IDENTITIES)
    if isinstance(identities, dict):
        identity = cast(dict[str, object], identities).get(problem.name)
        if isinstance(identity, str):
            return identity
    return task_identity(shared, shared["paths"].domain_pddl, problem)


def _candidate_task_outcomes(
    shared: dict[str, Any], index: int | None = None
) -> dict[str, dict[str, str]]:
    selected_index = int(
        shared.get(Keys.SKETCH_INDEX, 0) if index is None else index
    )
    all_value = shared.setdefault("adversary_task_outcomes", {})
    assert isinstance(all_value, dict)
    all_outcomes = cast(dict[int, dict[str, dict[str, str]]], all_value)
    return all_outcomes.setdefault(selected_index, {})


def sync_probe_outcome_metrics(
    shared: dict[str, Any], index: int | None = None
) -> None:
    """Expose one candidate's latest canonical task classifications."""
    outcomes = _candidate_task_outcomes(shared, index)
    execute = {
        identity: outcome["execute"]
        for identity, outcome in outcomes.items()
        if outcome.get("execute") in {"pass", "counterexample", "resource"}
    }
    prove = {
        identity: outcome["prove"]
        for identity, outcome in outcomes.items()
        if outcome.get("prove") in {"pass", "counterexample", "resource"}
    }
    promoted_value = shared.setdefault("adversary_promoted_task_identities", set())
    assert isinstance(promoted_value, set)
    promoted = cast(set[str], promoted_value)
    passing = {
        identity
        for identity, outcome in outcomes.items()
        if (outcome.get("prove") or outcome.get("execute")) == "pass"
        and identity not in promoted
    }
    resources = {
        identity
        for identity, outcome in outcomes.items()
        if outcome.get("execute") == "resource"
        or outcome.get("prove") == "resource"
    }
    batches = sorted({
        outcome["batch"] for outcome in outcomes.values() if outcome.get("batch")
    })
    execute_conclusive = sum(value != "resource" for value in execute.values())
    prove_conclusive = sum(value != "resource" for value in prove.values())
    shared[Keys.N_EXECUTED_PROBES] = len(execute)
    shared[Keys.N_EXECUTION_COUNTEREXAMPLES] = sum(
        value == "counterexample" for value in execute.values()
    )
    shared[Keys.N_PROOF_COUNTEREXAMPLES] = sum(
        value == "counterexample" for value in prove.values()
    )
    shared[Keys.N_PASSING_UNPROMOTED_PROBES] = len(passing)
    shared[Keys.N_RESOURCE_LIMITED_PROBES] = len(resources)
    shared["executed_frontier"] = {
        "batches": batches,
        "denominator": execute_conclusive,
        "validated": sum(value == "pass" for value in execute.values()),
        "resource": sum(value == "resource" for value in execute.values()),
    }
    shared["proved_frontier"] = {
        "batches": batches,
        "denominator": prove_conclusive,
        "proved": sum(value == "pass" for value in prove.values()),
        "resource": sum(value == "resource" for value in prove.values()),
    }


def _record_probe_outcome(
    shared: dict[str, Any],
    rec: dict[str, Any],
    problem: Path,
    *,
    stage: str,
    classification: str,
) -> None:
    identity = _task_identity_from_batch(shared, rec, problem)
    outcome = _candidate_task_outcomes(shared).setdefault(identity, {})
    outcome["batch"] = str(rec.get(TyrKeys.NAME) or "batch")
    outcome["task"] = problem.name
    outcome[stage] = classification
    if stage == "execute":
        outcome.pop("prove", None)
    sync_probe_outcome_metrics(shared)


def _record_probe_skip(
    shared: dict[str, Any],
    rec: dict[str, Any],
    problem: Path,
    *,
    set_key: str,
    metric: Keys,
) -> None:
    identities_value = shared.setdefault(set_key, set())
    assert isinstance(identities_value, set)
    identities = cast(set[str], identities_value)
    identities.add(_task_identity_from_batch(shared, rec, problem))
    shared[metric] = len(identities)


def run_execute_stage(shared: dict[str, Any], *, side: str, phase_label: str) -> Verdict | None:
    """Run cheap execution on every committed task. Return ``None`` when proof should run next."""
    cfg, paths, rec, index = _setup(shared)
    sketch = shared.get("current_sketch_path")
    if not rec or not rec.get(Keys.SOLVABLE):
        append_event(
            shared, phase_label, "Complete",
            "Batch: none\nOutcome: No committed input tasks.\nNext: Validation complete.",
        )
        verdict = Verdict(True, False, "none", None, "", None, "no benchmark to test")
        shared["last_validation_verdict"] = verdict
        return verdict

    sketch_path = Path(sketch or shared.get("empty_sketch_path") or "")
    if not sketch_path.exists():
        append_event(
            shared, phase_label, "Tool Error",
            f"Batch: {rec.get(TyrKeys.NAME)}\nOutcome: No policy file is available.\nNext: Stop validation and report the integration error.",
        )
        verdict = Verdict(False, True, "execute", ToolCategory.TOOL_ERROR, "", None,
                          "no policy file available for execution")
        shared["last_validation_verdict"] = verdict
        return verdict

    domain = Path(rec.get(Keys.DOMAIN_PDDL, str(paths.domain_pddl)))
    problem_dir = solvable_problem_dir(rec)
    original_denominator = len(rec.get(Keys.SOLVABLE, []))
    execute_resource = 0
    seed_start = 0
    trial = start_trial(shared, side, index=index, rec=rec, program_path=sketch_path, stage="execute")
    dump_root = trial / "execute"

    shared["validation_context"] = ValidationContext(
        rec=rec,
        domain=str(domain),
        problem_dir=str(problem_dir),
        program_path=str(sketch_path),
        original_denominator=original_denominator,
        execute_resource=0,
        prove_resource=0,
        index=index,
        proof_tasks=[],
    )

    executed_count = 0
    execute_failures: list[ToolResult] = []
    execute_successes: list[ToolResult] = []
    execute_passed_tasks: list[str] = []
    execute_failed_tasks: list[str] = []
    execute_inconclusive_tasks: list[str] = []

    is_probe = side == "adversary"
    failure_cap = _counterexample_cap(cfg, side)
    failures_by_config: dict[int, int] = {}
    unverifiable_by_config: dict[int, int] = {}
    execute_problems = _problem_files(rec, problem_dir)
    for problem_index, problem in enumerate(execute_problems, start=1):
        config_index = _task_base_config_index(rec, problem.name)
        if is_probe and failures_by_config.get(config_index, 0) >= failure_cap:
            _record_probe_skip(
                shared,
                rec,
                problem,
                set_key="adversary_skipped_after_cap_identities",
                metric=Keys.N_SKIPPED_AFTER_CAP_PROBES,
            )
            continue
        if (
            is_probe
            and unverifiable_by_config.get(config_index, 0)
            >= cfg.adversary_max_unverifiable_tasks
        ):
            _record_probe_skip(
                shared,
                rec,
                problem,
                set_key="adversary_skipped_after_unverifiable_cap_identities",
                metric=Keys.N_SKIPPED_AFTER_UNVERIFIABLE_CAP_PROBES,
            )
            continue
        state_limit = cfg.validation_max_num_states
        output_dir = _task_output_dir(dump_root, problem)
        limits = (
            f"{state_limit:,} states; {cfg.execute_max_time_s:g} s search; "
            f"{cfg.execute_max_time_s:g} s wall; {cfg.validation_num_rollouts} rollouts; seed {seed_start}"
        )
        _log_task_event(
            shared, phase_label, "Started", batch=rec.get(TyrKeys.NAME), problem=problem,
            index=problem_index, total=len(execute_problems), limits=limits, outcome="Running.",
        )
        try:
            ex_raw, _feedback = run_find_solution(
                shared,
                domain_file=domain,
                problem_file=problem,
                sketch_file=sketch_path,
                classifier_file=cfg.unsolvability_classifier_file,
                output_dir=output_dir,
                universal=False,
                num_rollouts=cfg.validation_num_rollouts,
                random_seed_start=seed_start,
                max_num_states=state_limit,
                max_time_seconds=cfg.execute_max_time_s,
                hard_timeout_seconds=cfg.execute_max_time_s,
                include_witness=cfg.solution_witness,
                include_witness_trace=cfg.witness_trace,
                include_plan_trace=cfg.plan_trace,
                include_successors=cfg.successors,
            )
        except Exception as exc:
            detail = _artifact_detail(exc)
            if _is_timeout_exception(exc):
                execute_resource += 1
                execute_inconclusive_tasks.append(problem.name)
                _ctx(shared)["execute_resource"] = execute_resource
                if is_probe:
                    _record_probe_outcome(
                        shared,
                        rec,
                        problem,
                        stage="execute",
                        classification="resource",
                    )
                    unverifiable_by_config[config_index] = (
                        unverifiable_by_config.get(config_index, 0) + 1
                    )
                unverifiable_cap_reached = (
                    is_probe
                    and unverifiable_by_config.get(config_index, 0)
                    >= cfg.adversary_max_unverifiable_tasks
                )
                _log_task_event(
                    shared, phase_label, "Inconclusive", batch=rec.get(TyrKeys.NAME), problem=problem,
                    index=problem_index, total=len(execute_problems), limits=limits,
                    outcome=f"Retained after reaching the {cfg.execute_max_time_s:g} s wall limit.",
                    details=detail[-1200:] or None,
                    next_step=(
                        "Stop this configuration at the unverifiable-task cap."
                        if unverifiable_cap_reached
                        else "Continue with the remaining tasks."
                    ),
                )
                continue
            shared["execute_result"] = None
            _record_frontier_counts(shared, rec, prove_denominator=0, proved=0, prove_resource=0,
                                    execute_denominator=original_denominator - execute_resource,
                                    executed=executed_count, execute_resource=execute_resource)
            _log_task_event(
                shared, phase_label, "Tool Error", batch=rec.get(TyrKeys.NAME), problem=problem,
                index=problem_index, total=len(execute_problems), limits=limits,
                outcome="The execution tool failed before producing a verdict.",
                details=detail[-1200:] or "Execution failed.",
                next_step="Stop validation and report the integration error.",
            )
            _log_batch_summary(
                shared, phase_label, rec.get(TyrKeys.NAME), passed=execute_passed_tasks,
                counterexamples=execute_failed_tasks,
                retained_inconclusive=execute_inconclusive_tasks, tool_errors=1,
                next_step="Stop validation and report the integration error.",
            )
            verdict = Verdict(False, True, "execute", ToolCategory.TOOL_ERROR, detail, None,
                              "execution failed before completing validation")
            shared["last_validation_verdict"] = verdict
            _finish_trial(shared, verdict)
            return verdict

        ex = cast(ToolResult, ex_raw)
        ex_primary = _primary(ex)
        ex_status = ex_primary.get(RunirKeys.CATEGORY) or ex_primary.get(RunirKeys.STATUS)
        ex_task = problem.name
        normalized_ex = relativize_execute_result_paths(ex, output_dir, dump_root)
        if bool(ex_primary.get(RunirKeys.SUCCESSFUL)):
            executed_count += 1
            execute_successes.append(normalized_ex)
            execute_passed_tasks.append(problem.name)
            if is_probe:
                _record_probe_outcome(
                    shared,
                    rec,
                    problem,
                    stage="execute",
                    classification="pass",
                )
            _log_task_event(
                shared, phase_label, "Passed", batch=rec.get(TyrKeys.NAME), problem=problem,
                index=problem_index, total=len(execute_problems), limits=limits,
                outcome="Passed execution.", next_step="Continue with the remaining tasks.",
            )
            continue
        if not is_resource_status(ex_status):
            cast(dict[str, Any], ex_primary)[Keys.FAILING_TASK] = ex_task
            _attach_repeat_feedback(shared, normalized_ex)
            execute_failures.append(normalized_ex)
            execute_failed_tasks.append(str(ex_task))
            if is_probe:
                _record_probe_outcome(
                    shared,
                    rec,
                    problem,
                    stage="execute",
                    classification="counterexample",
                )
                failures_by_config[config_index] = (
                    failures_by_config.get(config_index, 0) + 1
                )
            _log_task_event(
                shared, phase_label, "Counterexample", batch=rec.get(TyrKeys.NAME), problem=problem,
                index=problem_index, total=len(execute_problems), limits=limits,
                outcome=f"Counterexample found ({ex_status or ToolCategory.EXEC_FAILED}).",
                next_step="Continue collecting outcomes for this batch.",
            )
            continue

        time_limited = is_time_limit(ex_status)
        why = "time limit" if time_limited else "state limit"
        execute_resource += 1
        execute_inconclusive_tasks.append(problem.name)
        _ctx(shared)["execute_resource"] = execute_resource
        if is_probe:
            _record_probe_outcome(
                shared,
                rec,
                problem,
                stage="execute",
                classification="resource",
            )
            unverifiable_by_config[config_index] = (
                unverifiable_by_config.get(config_index, 0) + 1
            )
        unverifiable_cap_reached = (
            is_probe
            and unverifiable_by_config.get(config_index, 0)
            >= cfg.adversary_max_unverifiable_tasks
        )
        _log_task_event(
            shared, phase_label, "Inconclusive", batch=rec.get(TyrKeys.NAME), problem=problem,
            index=problem_index, total=len(execute_problems), limits=limits,
            outcome=f"Retained after reaching the {why}.", details=f"Tool status: {ex_status}.",
            next_step=(
                "Stop this configuration at the unverifiable-task cap."
                if unverifiable_cap_reached
                else "Continue with the remaining tasks."
            ),
        )
        continue

    combined = _combine_execute_results(execute_failures, execute_successes)
    shared["execute_result"] = combined
    _ctx(shared)["proof_tasks"] = execute_passed_tasks
    if execute_failures:
        _log_batch_summary(
            shared, phase_label, rec.get(TyrKeys.NAME), passed=execute_passed_tasks,
            counterexamples=execute_failed_tasks,
            retained_inconclusive=execute_inconclusive_tasks, next_step="Route the counterexamples to the generator.",
        )
        _record_frontier_counts(shared, rec, prove_denominator=0, proved=0, prove_resource=0,
                                execute_denominator=original_denominator - execute_resource,
                                executed=executed_count, execute_resource=execute_resource)
        traces = format_prove_traces(
            combined,
            max_evidence_per_task=cfg.validation_num_rollouts,
            output_format=cfg.output_format,
            include_solution_witness=cfg.solution_witness,
            include_successors=cfg.successors,
            include_plan_trace=cfg.plan_trace,
            include_witness_trace=cfg.witness_trace,
        )
        failing_tasks = _primary(combined).get(Keys.FAILING_TASKS, [])
        shown = ", ".join(failing_tasks[:5])
        if len(failing_tasks) > 5:
            shown += f", ... (+{len(failing_tasks) - 5})"
        category = _primary(combined).get(RunirKeys.STATUS) or ToolCategory.EXEC_FAILED
        verdict = Verdict(False, True, "execute", category, traces, combined,
                          f"execution failed on {len(failing_tasks)} task(s): {shown}")
        shared["last_validation_verdict"] = verdict
        _finish_trial(shared, verdict)
        return verdict

    if execute_resource:
        _log_batch_summary(
            shared, phase_label, rec.get(TyrKeys.NAME), passed=execute_passed_tasks,
            counterexamples=[], retained_inconclusive=execute_inconclusive_tasks,
            next_step="Treat this probe as inconclusive and propose another benchmark.",
        )
        _record_frontier_counts(shared, rec, prove_denominator=0, proved=0, prove_resource=0,
                                execute_denominator=original_denominator - execute_resource,
                                executed=executed_count, execute_resource=execute_resource)
        detail = "execution was resource-limited; the staged probe is inconclusive"
        shared["benchmark_rejection"] = detail
        verdict = Verdict(True, False, "execute", None, "", combined, detail)
        shared["last_validation_verdict"] = verdict
        _finish_trial(shared, verdict)
        return verdict

    _log_batch_summary(
        shared, phase_label, rec.get(TyrKeys.NAME), passed=execute_passed_tasks,
        counterexamples=[], retained_inconclusive=[],
        next_step="Prove the execution-passing tasks.",
    )
    verdict = Verdict(True, False, "execute", None, "", combined,
                      "execution passed", extras={"continue": "prove"})
    _finish_trial(shared, verdict)
    return None

def run_prove_stage(shared: dict[str, Any], *, side: str, phase_label: str) -> Verdict:
    cfg, paths, rec, index = _setup(shared)
    context = _ctx(shared)
    rec = context.get("rec") or rec
    sketch = context.get("program_path") or shared.get("current_sketch_path")
    if not rec or not rec.get(Keys.SOLVABLE) or not sketch:
        append_event(
            shared, phase_label, "Complete",
            "Batch: none\nOutcome: No committed input tasks.\nNext: Validation complete.",
        )
        verdict = Verdict(True, False, "none", None, "", None, "no benchmark to test")
        shared["last_validation_verdict"] = verdict
        return verdict

    domain = Path(context.get("domain") or rec.get(Keys.DOMAIN_PDDL, str(paths.domain_pddl)))
    problem_dir = solvable_problem_dir(rec)
    sketch_path = Path(sketch)
    original_denominator = int(context.get("original_denominator", len(rec.get(Keys.SOLVABLE, []))))
    execute_resource = int(context.get("execute_resource", 0))
    prove_resource = int(context.get("prove_resource", 0))
    proof_task_names = set(
        context.get("proof_tasks", cast(list[str], rec.get(Keys.SOLVABLE, [])))
    )
    trial = start_trial(shared, side, index=int(context.get("index", index)), rec=rec,
                         program_path=sketch_path, stage="prove")
    ce_root = trial / "prove"
    proved_count = 0
    prove_failures: list[ToolResult] = []
    is_probe = side == "adversary"
    failure_cap = _counterexample_cap(cfg, side)
    failures_by_config: dict[int, int] = {}
    unverifiable_by_config: dict[int, int] = {}
    prove_passed_tasks: list[str] = []
    prove_failed_tasks: list[str] = []
    prove_inconclusive_tasks: list[str] = []

    prove_problems = [
        problem for problem in _problem_files(rec, problem_dir)
        if problem.name in proof_task_names
    ]
    for problem_index, problem in enumerate(prove_problems, start=1):
        config_index = _task_base_config_index(rec, problem.name)
        if is_probe and failures_by_config.get(config_index, 0) >= failure_cap:
            _record_probe_skip(
                shared,
                rec,
                problem,
                set_key="adversary_skipped_after_cap_identities",
                metric=Keys.N_SKIPPED_AFTER_CAP_PROBES,
            )
            continue
        if (
            is_probe
            and unverifiable_by_config.get(config_index, 0)
            >= cfg.adversary_max_unverifiable_tasks
        ):
            _record_probe_skip(
                shared,
                rec,
                problem,
                set_key="adversary_skipped_after_unverifiable_cap_identities",
                metric=Keys.N_SKIPPED_AFTER_UNVERIFIABLE_CAP_PROBES,
            )
            continue
        state_limit = cfg.validation_max_num_states
        output_dir = _task_output_dir(ce_root, problem)
        limits = f"{state_limit:,} states; {cfg.prove_max_time_s:g} s search; {cfg.prove_max_time_s:g} s wall"
        _log_task_event(
            shared, phase_label, "Started", batch=rec.get(TyrKeys.NAME), problem=problem,
            index=problem_index, total=len(prove_problems), limits=limits, outcome="Running.",
        )
        try:
            pr_raw, _feedback = run_find_solution(
                shared,
                domain_file=domain,
                problem_file=problem,
                sketch_file=sketch_path,
                classifier_file=cfg.unsolvability_classifier_file,
                output_dir=output_dir,
                universal=True,
                num_rollouts=cfg.validation_num_rollouts,
                random_seed_start=0,
                max_num_states=state_limit,
                max_time_seconds=cfg.prove_max_time_s,
                hard_timeout_seconds=cfg.prove_max_time_s,
                include_witness=cfg.solution_witness,
                include_witness_trace=cfg.witness_trace,
                include_plan_trace=cfg.plan_trace,
                include_successors=cfg.successors,
            )
        except Exception as exc:
            detail = _artifact_detail(exc)
            if _is_timeout_exception(exc):
                timeout_result: dict[str, Any] = {
                    RunirKeys.PRIMARY: {
                        RunirKeys.SUCCESSFUL: False,
                        RunirKeys.CATEGORY: ToolCategory.TIMEOUT,
                        Keys.FAILURE_CATEGORY: None,
                        Keys.TASK_STATUSES: [],
                    },
                    Keys.ITEMS: [],
                }
                pr_raw = cast(ToolResult, timeout_result)
            else:
                shared["prove_result"] = None
                _record_frontier_counts(shared, rec, prove_denominator=proved_count, proved=proved_count, prove_resource=prove_resource,
                                        execute_denominator=original_denominator - execute_resource,
                                        executed=original_denominator - execute_resource,
                                        execute_resource=execute_resource)
                _log_task_event(
                    shared, phase_label, "Tool Error", batch=rec.get(TyrKeys.NAME), problem=problem,
                    index=problem_index, total=len(prove_problems), limits=limits,
                    outcome="The proof tool failed before producing a verdict.",
                    details=detail[-1200:] or "Proof failed.",
                    next_step="Stop validation and report the integration error.",
                )
                _log_batch_summary(
                    shared, phase_label, rec.get(TyrKeys.NAME), passed=prove_passed_tasks,
                    counterexamples=prove_failed_tasks,
                    retained_inconclusive=prove_inconclusive_tasks, tool_errors=1,
                    next_step="Stop validation and report the integration error.",
                )
                verdict = Verdict(False, True, "prove", ToolCategory.TOOL_ERROR, detail, None,
                                  "proof failed before completing validation")
                shared["last_validation_verdict"] = verdict
                _finish_trial(shared, verdict)
                return verdict

        pr = cast(ToolResult, pr_raw)
        pr_primary = _primary(pr)
        cast(dict[str, Any], pr_primary)[Keys.FAILING_TASK] = problem.name
        for item in pr.get(Keys.ITEMS, []):
            item[TyrKeys.TASK] = problem.name
        shared["prove_result"] = pr
        pr_category = pr_primary.get(RunirKeys.CATEGORY)
        failure_category = pr_primary.get(Keys.FAILURE_CATEGORY)
        pr_status = pr_primary.get(RunirKeys.STATUS)
        resource_status = failure_category or pr_status or pr_category
        if pr_category == RunirRunStatus.SUCCESS:
            proved_count += 1
            prove_passed_tasks.append(problem.name)
            if is_probe:
                _record_probe_outcome(
                    shared,
                    rec,
                    problem,
                    stage="prove",
                    classification="pass",
                )
            _log_task_event(
                shared, phase_label, "Passed", batch=rec.get(TyrKeys.NAME), problem=problem,
                index=problem_index, total=len(prove_problems), limits=limits,
                outcome="Passed proof.", next_step="Continue with the remaining tasks.",
            )
            continue
        if pr_category == ToolCategory.TIMEOUT:
            prove_resource += 1
            prove_inconclusive_tasks.append(problem.name)
            if is_probe:
                _record_probe_outcome(
                    shared,
                    rec,
                    problem,
                    stage="prove",
                    classification="resource",
                )
                unverifiable_by_config[config_index] = (
                    unverifiable_by_config.get(config_index, 0) + 1
                )
            unverifiable_cap_reached = (
                is_probe
                and unverifiable_by_config.get(config_index, 0)
                >= cfg.adversary_max_unverifiable_tasks
            )
            _log_task_event(
                shared, phase_label, "Inconclusive", batch=rec.get(TyrKeys.NAME), problem=problem,
                index=problem_index, total=len(prove_problems), limits=limits,
                outcome=(
                    f"Inconclusive — could not disprove within the {cfg.prove_max_time_s:g} s wall limit; "
                    "task marked inconclusive for this iteration."
                ),
                next_step=(
                    "Stop this configuration at the unverifiable-task cap."
                    if unverifiable_cap_reached
                    else "Continue with the remaining tasks."
                ),
            )
            continue
        if not is_resource_status(resource_status):
            _attach_repeat_feedback(shared, pr)
            prove_failures.append(pr)
            prove_failed_tasks.append(problem.name)
            if is_probe:
                _record_probe_outcome(
                    shared,
                    rec,
                    problem,
                    stage="prove",
                    classification="counterexample",
                )
                failures_by_config[config_index] = (
                    failures_by_config.get(config_index, 0) + 1
                )
            _log_task_event(
                shared, phase_label, "Counterexample", batch=rec.get(TyrKeys.NAME), problem=problem,
                index=problem_index, total=len(prove_problems), limits=limits,
                outcome=f"Counterexample found ({failure_category or pr_category}).",
                details=f"{len(pr.get(Keys.ITEMS, []))} trace(s) written under {output_dir}.",
                next_step="Continue collecting outcomes for this batch.",
            )
            continue
        prove_resource += 1
        prove_inconclusive_tasks.append(problem.name)
        if is_probe:
            _record_probe_outcome(
                shared,
                rec,
                problem,
                stage="prove",
                classification="resource",
            )
            unverifiable_by_config[config_index] = (
                unverifiable_by_config.get(config_index, 0) + 1
            )
        unverifiable_cap_reached = (
            is_probe
            and unverifiable_by_config.get(config_index, 0)
            >= cfg.adversary_max_unverifiable_tasks
        )
        why = "time" if is_time_limit(resource_status) else "state"
        _log_task_event(
            shared, phase_label, "Inconclusive", batch=rec.get(TyrKeys.NAME), problem=problem,
            index=problem_index, total=len(prove_problems), limits=limits,
            outcome=f"Inconclusive — reached the {why} limit; task marked inconclusive for this iteration.",
            details=f"Tool status: {resource_status}.",
            next_step=(
                "Stop this configuration at the unverifiable-task cap."
                if unverifiable_cap_reached
                else "Continue with the remaining tasks."
            ),
        )
        continue

    if prove_failures:
        _log_batch_summary(
            shared, phase_label, rec.get(TyrKeys.NAME), passed=prove_passed_tasks,
            counterexamples=prove_failed_tasks,
            retained_inconclusive=prove_inconclusive_tasks,
            next_step="Route the counterexamples to the generator; retry inconclusive tasks later.",
        )
        combined = _combine_prove_failures(prove_failures)
        execute_result = shared.get("execute_result")
        if isinstance(execute_result, dict):
            cast(dict[str, Any], combined)[RunirKeys.SUCCESSES].extend(
                cast(dict[str, Any], execute_result).get(RunirKeys.SUCCESSES, [])
            )
        shared["prove_result"] = combined
        _record_frontier_counts(shared, rec, prove_denominator=len(prove_problems), proved=proved_count,
                                prove_resource=prove_resource,
                                execute_denominator=original_denominator - execute_resource,
                                executed=original_denominator - execute_resource,
                                execute_resource=execute_resource)
        failure_category = _primary(combined).get(Keys.FAILURE_CATEGORY)
        traces = format_prove_traces(
            combined,
            max_evidence_per_task=cfg.validation_num_rollouts,
            output_format=cfg.output_format,
            include_solution_witness=cfg.solution_witness,
            include_successors=cfg.successors,
            include_plan_trace=cfg.plan_trace,
            include_witness_trace=cfg.witness_trace,
        )
        failing_tasks = _primary(combined).get(Keys.FAILING_TASKS, [])
        shown = ", ".join(failing_tasks[:5])
        if len(failing_tasks) > 5:
            shown += f", ... (+{len(failing_tasks) - 5})"
        verdict = Verdict(False, True, "prove", failure_category, traces, combined,
                          f"proof counterexample on {len(failing_tasks)} task(s): {shown}")
        shared["last_validation_verdict"] = verdict
        _finish_trial(shared, verdict)
        return verdict

    zero_solvable_configs = int(rec.get(Keys.ZERO_SOLVABLE_CONFIGS, 0))
    if prove_resource or zero_solvable_configs:
        _log_batch_summary(
            shared, phase_label, rec.get(TyrKeys.NAME), passed=prove_passed_tasks,
            counterexamples=[], retained_inconclusive=prove_inconclusive_tasks,
            next_step="Treat this probe as inconclusive and propose another benchmark.",
        )
        _record_frontier_counts(shared, rec, prove_denominator=len(prove_problems), proved=proved_count, prove_resource=prove_resource,
                                execute_denominator=original_denominator - execute_resource,
                                executed=original_denominator - execute_resource,
                                execute_resource=execute_resource)
        detail = (
            "proof was resource-limited; the staged probe is inconclusive"
            if prove_resource
            else f"{zero_solvable_configs} configuration(s) yielded no solvable probe"
        )
        shared["benchmark_rejection"] = detail
        verdict = Verdict(True, False, "prove", None, "", shared.get("prove_result"), detail)
        shared["last_validation_verdict"] = verdict
        _finish_trial(shared, verdict)
        return verdict

    _log_batch_summary(
        shared, phase_label, rec.get(TyrKeys.NAME), passed=prove_passed_tasks,
        counterexamples=[], retained_inconclusive=[],
        next_step="Continue to the validation decision.",
    )
    _record_frontier_counts(shared, rec, prove_denominator=len(prove_problems),
                            proved=proved_count, prove_resource=prove_resource,
                            execute_denominator=original_denominator - execute_resource,
                            executed=original_denominator - execute_resource,
                            execute_resource=execute_resource)
    verdict = Verdict(True, False, "prove", None, "", shared.get("prove_result"),
                      "proved on the committed batch", verified=prove_resource == 0)
    shared["last_validation_verdict"] = verdict
    _finish_trial(shared, verdict)
    return verdict


def run_validation(shared: dict[str, Any], *, side: str, phase_label: str) -> Verdict:
    shared["current_trial_dir"] = None
    shared["validation_context"] = {}
    verdict = run_execute_stage(shared, side=side, phase_label=f"{side}:execute")
    if verdict is not None and not verdict.extras.get("continue"):
        return verdict
    return run_prove_stage(shared, side=side, phase_label=f"{side}:prove")



def failing_task_names(verdict: Verdict) -> list[str]:
    res = verdict.result
    if res is None:
        return []
    names: list[str] = []
    seen: set[str] = set()

    def add(value: object) -> None:
        if not isinstance(value, (str, Path)):
            return
        name = Path(value).name
        if not name or name in seen:
            return
        seen.add(name)
        names.append(name)

    primary = _primary(res)
    for task in primary.get(Keys.FAILING_TASKS, []) or []:
        add(task)
    add(primary.get(Keys.FAILING_TASK))
    if not names:
        for item in res.get(Keys.ITEMS, []):
            add(item.get(TyrKeys.TASK))
            add(item.get(Keys.PROBLEM))
            add(item.get(Keys.PROBLEM_FILE))
    return names


def _failing_task_files(verdict: Verdict, src_dir: Path | None) -> list[Path]:
    if src_dir is None:
        return []
    return [
        path
        for name in failing_task_names(verdict)
        if (path := src_dir / name).exists()
    ]


def accumulate_counterexamples(shared: dict[str, Any], verdict: Verdict) -> None:
    paths = shared["paths"]
    rec = shared.get("current_batch")
    src_dir = solvable_problem_dir(rec) if (rec and rec.get(Keys.SOLVABLE)) else None
    failing = _failing_task_files(verdict, src_dir)
    if not failing:
        return

    pool = paths.workspace_dir("generator") / "problems"
    pool.mkdir(parents=True, exist_ok=True)
    learning_value = shared.setdefault("adversary_learning_task_identities", set())
    assert isinstance(learning_value, set)
    learning_identities = cast(set[str], learning_value)
    for f in failing:
        assert rec is not None
        identity = _task_identity_from_batch(shared, rec, f)
        if identity in learning_identities:
            continue
        copy_problem_preserving_conflicts(f, pool)
        learning_identities.add(identity)
    names = sorted(p.name for p in pool.glob("*.pddl"))
    shared[Keys.N_UNIQUE_LEARNING_POOL_TASKS] = len(learning_identities)
    if not names:
        return
    pool_index = int(shared.get("counterexample_pool_index", 0)) + 1
    shared["counterexample_pool_index"] = pool_index
    name = f"ce_{pool_index:03d}"
    pool_rec = new_batch_rec(name, pool, [])
    pool_rec[Keys.SOLVABLE] = names
    pool_rec[Keys.UNSOLVABLE] = []
    pool_rec[Keys.STATUS] = BatchStatus.SOLVABLE
    pool_rec[Keys.DOMAIN_PDDL] = str(rec.get(Keys.DOMAIN_PDDL, str(paths.domain_pddl))) if rec is not None else str(paths.domain_pddl)
    shared["current_batch"] = pool_rec
    append_event(
        shared,
        "Generator Counterexample Pool",
        "Complete",
        (
            f"Batch: {name}\n"
            f"Outcome: {len(failing)} failing task(s) updated a cumulative pool of {len(names)} task(s).\n"
            "Next: Propose a policy against the cumulative pool."
        ),
    )
