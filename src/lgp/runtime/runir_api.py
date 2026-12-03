"""Typed runir-mcp validation adapter owned by the PPPC runtime.

This module is the only place in PPPC that should call pyrunir_mcp validation
functions directly. Flow nodes keep orchestration policy here instead of shelling
out to the removed stateless runir-mcp invoke interface.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import json
from pathlib import Path
from typing import Any, cast

from pyrunir_mcp import (
    Classifier,
    DomainContext,
    DumpFormat,
    FailureFingerprint,
    FindPolicySolutionResult,
    Policy,
    SearchBudget,
    TaskContext,
    ValidationHistory,
    ValidationObservation,
    ValidationStatus,
    create_classifier,
    create_domain_context,
    create_policy,
    create_task_context,
    dump_result,
    dump_validation_history,
    find_solution,
    write_empty_policy,
)
from pyrunir_mcp.enums import RunStatus as RunirRunStatus
from pyrunir_mcp.keys import Keys as RunirKeys
from pyrunir_mcp.planning import parse_task_file
from pypddl.formalism import ParserOptions
from pytyr_mcp.keys import Keys as TyrKeys

from lgp.keys import Keys
from .config import RunConfig
from .mcp import invoke_mcp
from .paths import repo_root


def _dict_items(value: object) -> list[dict[str, Any]]:
    if not isinstance(value, list):
        return []
    return [cast(dict[str, Any], item) for item in cast(list[object], value) if isinstance(item, dict)]


def _empty_domains() -> dict[Path, DomainContext]:
    return {}


def _empty_tasks() -> dict[tuple[Path, Path], TaskContext]:
    return {}


def _empty_policies() -> dict[tuple[Path, str | None], Policy]:
    return {}


def _empty_classifiers() -> dict[tuple[Path, str | None], Classifier | None]:
    return {}


@dataclass
class RepeatFailureFeedback:
    repeated: bool
    previous_occurrences: int
    fingerprint: FailureFingerprint | None

    def prompt_text(self) -> str:
        if not self.repeated or self.fingerprint is None:
            return ""
        lines = [
            "## Repeat Failure",
            "The current validation reached a failure fingerprint seen before.",
            f"- kind: {self.fingerprint.kind.value}",
            f"- status: {self.fingerprint.status.value}",
            f"- problem: {self.fingerprint.problem_file}",
            f"- category: {self.fingerprint.category}",
            f"- witness: {', '.join(self.fingerprint.witness) if self.fingerprint.witness else '(none)'}",
            f"- previous occurrences: {self.previous_occurrences}",
        ]
        lines.append(
            "Do not repeat the same repair path. Explain what structural change avoids this exact failure."
        )
        return "\n".join(lines)


@dataclass
class RunirValidationState:
    domains: dict[Path, DomainContext] = field(default_factory=_empty_domains)
    tasks: dict[tuple[Path, Path], TaskContext] = field(default_factory=_empty_tasks)
    policies: dict[tuple[Path, str | None], Policy] = field(default_factory=_empty_policies)
    classifiers: dict[tuple[Path, str | None], Classifier | None] = field(default_factory=_empty_classifiers)
    current_candidate: Policy | None = None
    committed_candidate: Policy | None = None
    history: ValidationHistory = field(default_factory=ValidationHistory)

    def domain(self, domain_file: str | Path) -> DomainContext:
        path = Path(domain_file).resolve()
        context = self.domains.get(path)
        if context is None:
            context = create_domain_context(path)
            self.domains[path] = context
        return context

    def task(self, domain_file: str | Path, problem_file: str | Path) -> TaskContext:
        domain_path = Path(domain_file).resolve()
        problem_path = Path(problem_file).resolve()
        key = (domain_path, problem_path)
        context = self.tasks.get(key)
        if context is None:
            context = create_task_context(self.domain(domain_path), problem_path)
            self.tasks[key] = context
        return context

    def policy(self, domain_file: str | Path, sketch_file: str | Path | None) -> Policy:
        domain_path = Path(domain_file).resolve()
        sketch_key = None if sketch_file is None else str(Path(sketch_file).resolve())
        key = (domain_path, sketch_key)
        policy = self.policies.get(key)
        if policy is None:
            policy = create_policy(self.domain(domain_path), None if sketch_file is None else sketch_key)
            self.policies[key] = policy
        return policy

    def classifier(
        self, domain_file: str | Path, classifier_file: str | Path | None
    ) -> Classifier | None:
        if classifier_file is None:
            return None
        domain_path = Path(domain_file).resolve()
        classifier_key = str(Path(classifier_file).resolve())
        key = (domain_path, classifier_key)
        classifier = self.classifiers.get(key)
        if classifier is None:
            classifier = create_classifier(self.domain(domain_path), classifier_key)
            self.classifiers[key] = classifier
        return classifier

    def fold(self, observation: ValidationObservation) -> RepeatFailureFeedback:
        feedback = self.history.fold(observation)
        return RepeatFailureFeedback(
            repeated=feedback.repeated,
            previous_occurrences=feedback.previous_occurrences,
            fingerprint=observation.fingerprint,
        )

    def dump_history(self, output_dir: str | Path) -> Path:
        dumped = dump_validation_history(self.history, output_dir, formats=(DumpFormat("json"),))
        return dumped.files[0]


def write_empty_policy_file(
    shared: dict[str, Any], domain_file: str | Path, policy_file: str | Path
) -> Path:
    target = Path(policy_file)
    state = validation_state(shared)
    state.current_candidate = write_empty_policy(state.domain(domain_file), target)
    return target


def validation_state(shared: dict[str, Any]) -> RunirValidationState:
    state = shared.get("runir_validation_state")
    if not isinstance(state, RunirValidationState):
        state = RunirValidationState()
        shared["runir_validation_state"] = state
    return state


def task_identity(
    shared: dict[str, Any], domain_file: str | Path, problem_file: str | Path
) -> str:
    """Return the parser-owned canonical identity for one planning task."""
    parser = validation_state(shared).domain(domain_file).parser
    planning_task = parse_task_file(
        parser, Path(problem_file).resolve(), ParserOptions()
    )
    return str(planning_task.get_task())


def feature_metrics(candidate: Policy) -> tuple[int, int, int]:
    policy = candidate.value
    complexities = [
        *(feature.syntactic_complexity() for feature in policy.get_boolean_features()),
        *(feature.syntactic_complexity() for feature in policy.get_numerical_features()),
    ]
    return len(complexities), max(complexities, default=0), sum(complexities)


def feature_category_counts(candidate: Policy) -> tuple[int, int]:
    policy = candidate.value
    return (
        len(policy.get_boolean_features()),
        len(policy.get_numerical_features()),
    )


def rule_count(candidate: Policy) -> int:
    return len(candidate.value.get_rules())


def winner_candidate(shared: dict[str, Any], *, committed: bool) -> Policy:
    state = validation_state(shared)
    candidate = state.committed_candidate if committed else state.current_candidate
    if candidate is None:
        raise RuntimeError("finalize requires the in-memory winning policy")
    return candidate


def _fingerprint_dict(fingerprint: FailureFingerprint | None) -> dict[str, Any] | None:
    if fingerprint is None:
        return None
    return {
        RunirKeys.KIND: fingerprint.kind.value,
        RunirKeys.STATUS: fingerprint.status.value,
        Keys.PROBLEM_FILE: fingerprint.problem_file,
        RunirKeys.CATEGORY: fingerprint.category,
        RunirKeys.WITNESS: list(fingerprint.witness),
    }


def _feedback_dict(feedback: RepeatFailureFeedback) -> dict[str, Any]:
    return {
        Keys.REPEATED: feedback.repeated,
        Keys.PREVIOUS_OCCURRENCES: feedback.previous_occurrences,
        Keys.PROMPT_TEXT: feedback.prompt_text(),
        Keys.FINGERPRINT: _fingerprint_dict(feedback.fingerprint),
    }




def _dump_formats(shared: dict[str, Any]) -> tuple[DumpFormat, ...]:
    configured = str(
        shared.get("output_format", getattr(shared.get("config"), "output_format", DumpFormat.PSV))
    ).lower()
    if configured == "md":
        return (DumpFormat("md"),)
    if configured == "json":
        return (DumpFormat("json"),)
    return (DumpFormat("psv"),)


def _read_json_object(path: Path) -> dict[str, Any] | None:
    if not path.is_file():
        return None
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError:
        return None
    return cast(dict[str, Any], data) if isinstance(data, dict) else None


def _manifest(output_dir: Path) -> dict[str, Any] | None:
    return _read_json_object(output_dir / "manifest.json")


def _manifest_items(output_dir: Path, key: str, problem_file: str) -> list[dict[str, Any]]:
    manifest = _manifest(output_dir)
    if manifest is None:
        return []
    return [
        item
        for item in _dict_items(manifest.get(key))
        if item.get(RunirKeys.TASK_FILE) == problem_file
    ]


def _manifest_success_items(output_dir: Path, problem_file: str) -> list[dict[str, Any]]:
    return _manifest_items(output_dir, RunirKeys.SUCCESSES, problem_file)


def _result_artifacts(output_dir: Path) -> dict[str, Any]:
    artifacts: dict[str, Any] = {
        RunirKeys.OUTPUT_DIR: output_dir.resolve().as_posix(),
        Keys.RESULT_JSON: (output_dir / "result.json").resolve().as_posix(),
        Keys.HISTORY_JSON: (output_dir / "history" / "history.json").resolve().as_posix(),
    }
    manifest_json = output_dir / "manifest.json"
    if manifest_json.is_file():
        artifacts[Keys.MANIFEST_JSON] = manifest_json.resolve().as_posix()
    return artifacts



def _native_status(result: FindPolicySolutionResult) -> str:
    for _seed, proof in result.results:
        if not proof.is_successful():
            return proof.status.name.lower()
    return RunirRunStatus.SUCCESS.value


def _category_from_result(
    result: FindPolicySolutionResult, failure_items: list[dict[str, Any]]
) -> str:
    native_status = _native_status(result)
    fingerprint = result.observation.fingerprint
    for item in failure_items:
        category = item.get(RunirKeys.CATEGORY)
        if isinstance(category, str):
            return category
    if fingerprint is not None:
        return fingerprint.category
    return native_status


def _result_item(
    *,
    result: FindPolicySolutionResult,
    output_dir: Path,
    problem_file: str,
    artifact_item: dict[str, Any] | None = None,
) -> dict[str, Any]:
    category = _category_from_result(result, [] if artifact_item is None else [artifact_item])
    item: dict[str, Any] = {
        RunirKeys.ID: f"{category}-001",
        RunirKeys.CATEGORY: category,
        RunirKeys.STATUS: _native_status(result),
        Keys.FAILURE_CATEGORY: category,
        TyrKeys.TASK: problem_file,
        Keys.PROBLEM_FILE: problem_file,
        Keys.PATH: (output_dir / "result.json").resolve().as_posix(),
        Keys.FINGERPRINT: _fingerprint_dict(result.observation.fingerprint),
    }
    if artifact_item is not None:
        path = artifact_item.get(RunirKeys.WITNESS_PATH) or artifact_item.get(Keys.PATH) or item[Keys.PATH]
        item.update(
            {
                RunirKeys.ID: artifact_item.get(RunirKeys.ID) or item[RunirKeys.ID],
                RunirKeys.CATEGORY: artifact_item.get(RunirKeys.CATEGORY) or item[RunirKeys.CATEGORY],
                RunirKeys.STATUS: artifact_item.get(RunirKeys.STATUS) or item[RunirKeys.STATUS],
                Keys.FAILURE_CATEGORY: artifact_item.get(RunirKeys.CATEGORY) or item[Keys.FAILURE_CATEGORY],
                Keys.PATH: path,
                RunirKeys.WITNESS_PATH: artifact_item.get(RunirKeys.WITNESS_PATH) or artifact_item.get(Keys.PATH),
                RunirKeys.WITNESS_TRACE_PATH: artifact_item.get(RunirKeys.WITNESS_TRACE_PATH),
                RunirKeys.SUCCESSORS_PATH: artifact_item.get(RunirKeys.SUCCESSORS_PATH),
                RunirKeys.PLAN_TRACE_PATH: artifact_item.get(RunirKeys.PLAN_TRACE_PATH),
                RunirKeys.SEED: artifact_item.get(RunirKeys.SEED),
                Keys.META_PATH: artifact_item.get(Keys.META_PATH),
            }
        )
    return item


def _solution_payload(
    result: FindPolicySolutionResult,
    output_dir: Path,
    feedback: RepeatFailureFeedback,
    *,
    include_evidence: bool,
) -> dict[str, Any]:
    problem_file = result.context.problem_file.name
    successful = result.status is ValidationStatus.SUCCESS
    native_status = _native_status(result)
    manifest_failures = _manifest_items(output_dir, RunirKeys.FAILURES, problem_file)
    category = (
        RunirRunStatus.SUCCESS
        if successful
        else _category_from_result(result, manifest_failures)
    )
    failure_items = (
        [
            _result_item(
                result=result,
                output_dir=output_dir,
                problem_file=problem_file,
                artifact_item=item,
            )
            for item in manifest_failures
        ]
        if include_evidence
        else ([] if successful else [{TyrKeys.TASK: problem_file}])
    )
    success_items = [
        {
            RunirKeys.KIND: RunirRunStatus.SUCCESS,
            RunirKeys.ID: item.get(RunirKeys.ID) or "success-001",
            RunirKeys.CATEGORY: RunirRunStatus.SUCCESS,
            RunirKeys.STATUS: item.get(RunirKeys.STATUS) or RunirRunStatus.SUCCESS,
            RunirKeys.SEED: item.get(RunirKeys.SEED),
            TyrKeys.TASK: problem_file,
            Keys.PROBLEM_FILE: problem_file,
            RunirKeys.WITNESS_TRACE_PATH: item.get(RunirKeys.WITNESS_TRACE_PATH),
            Keys.META_PATH: item.get(Keys.META_PATH),
        }
        for item in (
            _manifest_success_items(output_dir, problem_file) if include_evidence else []
        )
    ]
    payload: dict[str, Any] = {
        RunirKeys.PRIMARY: {
            RunirKeys.SUCCESSFUL: successful,
            RunirKeys.CATEGORY: category,
            RunirKeys.STATUS: native_status,
            Keys.FAILURE_CATEGORY: None if successful else category,
            Keys.FAILING_TASK: None if successful else problem_file,
            Keys.TASK_STATUSES: [
                {
                    TyrKeys.TASK: problem_file,
                    RunirKeys.STATUS: category,
                    Keys.FAILURE_CATEGORY: None if successful else category,
                }
            ],
        },
        Keys.ITEMS: failure_items,
        RunirKeys.SUCCESSES: success_items,
        RunirKeys.ARTIFACTS: _result_artifacts(output_dir),
        RunirKeys.OUTPUT_DIR: output_dir.resolve().as_posix(),
        RunirKeys.OBSERVATION: {
            RunirKeys.RESULT_ID: result.observation.result_id,
            Keys.FINGERPRINT: _fingerprint_dict(result.observation.fingerprint),
        },
        Keys.REPEAT_FAILURE: _feedback_dict(feedback),
    }
    return payload


def _run_bounded(
    shared: dict[str, Any], command: str, args: dict[str, Any], timeout: float | None
) -> tuple[dict[str, Any], RepeatFailureFeedback]:
    config = shared.get("config")
    if not isinstance(config, RunConfig):
        raise TypeError("bounded Runir calls require RunConfig in shared state")
    payload = invoke_mcp(
        repo_name=repo_root().name,
        module="lgp.runtime.runir_cli",
        tool=command,
        args={**args, "output_format": config.output_format},
        config=config,
        timeout=timeout,
    )
    return payload, RepeatFailureFeedback(False, 0, None)


def run_find_solution(
    shared: dict[str, Any],
    *,
    domain_file: str | Path,
    problem_file: str | Path,
    sketch_file: str | Path | None,
    classifier_file: str | Path | None,
    output_dir: str | Path,
    universal: bool,
    num_rollouts: int,
    random_seed_start: int,
    max_num_states: int | None,
    max_time_seconds: float | None,
    hard_timeout_seconds: float | None = None,
    include_witness: bool = True,
    include_witness_trace: bool = True,
    include_plan_trace: bool = True,
    include_successors: bool = True,
) -> tuple[dict[str, Any], RepeatFailureFeedback]:
    if hard_timeout_seconds is not None:
        return _run_bounded(
            shared,
            "find-solution",
            {
                Keys.DOMAIN_FILE: str(domain_file),
                Keys.PROBLEM_FILE: str(problem_file),
                Keys.SKETCH_FILE: None if sketch_file is None else str(sketch_file),
                Keys.CLASSIFIER_FILE: None if classifier_file is None else str(classifier_file),
                RunirKeys.OUTPUT_DIR: str(output_dir),
                RunirKeys.UNIVERSAL: universal,
                Keys.NUM_ROLLOUTS: num_rollouts,
                Keys.RANDOM_SEED_START: random_seed_start,
                Keys.MAX_NUM_STATES: max_num_states,
                RunirKeys.MAX_TIME_SECONDS: max_time_seconds,
                RunirKeys.SOLUTION_WITNESS: include_witness,
                RunirKeys.WITNESS_TRACE: include_witness_trace,
                RunirKeys.PLAN_TRACE: include_plan_trace,
                RunirKeys.SUCCESSORS: include_successors,
            },
            hard_timeout_seconds,
        )
    state = validation_state(shared)
    task = state.task(domain_file, problem_file)
    policy = state.policy(domain_file, sketch_file)
    classifier = state.classifier(domain_file, classifier_file)
    result = find_solution(
        task,
        policy,
        classifier=classifier,
        universal=universal,
        num_rollouts=num_rollouts,
        random_seed=random_seed_start,
        random_seed_start=random_seed_start,
        search_budget=SearchBudget(
            max_num_states=max_num_states,
            max_time_seconds=max_time_seconds,
        ),
    )
    output_path = Path(output_dir)
    output_path = dump_result(
        result,
        output_path,
        formats=_dump_formats(shared),
        include_witness=include_witness,
        include_witness_trace=include_witness_trace,
        include_plan_trace=include_plan_trace,
        include_successors=include_successors,
    ).output_dir
    feedback = state.fold(result.observation)
    state.dump_history(output_path / "history")
    return _solution_payload(
        result,
        output_path,
        feedback,
        include_evidence=any(
            (include_witness, include_witness_trace, include_plan_trace, include_successors)
        ),
    ), feedback
