from __future__ import annotations

import json
from pathlib import Path
import sys
from types import SimpleNamespace
from typing import Any, cast

import pytest

from pyrunir_mcp import (
    FailureFingerprint,
    FindPolicySolutionResult,
    FindSolutionObservationDetails,
    ValidationKind,
    ValidationObservation,
    ValidationStatus,
)
from lgp.runtime import runir_api, runir_cli
from lgp.runtime.config import RunConfig
from lgp.runtime.runir_api import (
    RunirValidationState,
    validation_state,
)


def _observation(candidate_id: str, fingerprint: FailureFingerprint | None) -> ValidationObservation:
    return ValidationObservation(
        result_id=f"result-{candidate_id}",
        kind=ValidationKind.BASE_FIND_SOLUTION,
        status=ValidationStatus.FAILURE,
        candidate_id=candidate_id,
        classifier_id=None,
        details=FindSolutionObservationDetails((), False, False, 1),
        fingerprint=fingerprint,
    )


def test_validation_state_repeats_by_fingerprint_across_candidates() -> None:
    state = RunirValidationState()
    fingerprint = FailureFingerprint(
        kind=ValidationKind.BASE_FIND_SOLUTION,
        status=ValidationStatus.FAILURE,
        problem_file="p01.pddl",
        category="open_state",
        witness=("s7",),
    )

    first = state.fold(_observation("policy_1", fingerprint))
    second = state.fold(_observation("policy_2", fingerprint))

    assert first.repeated is False
    assert second.repeated is True
    assert second.previous_occurrences == 1


def test_validation_state_is_stored_in_shared_dict() -> None:
    shared: dict[str, object] = {}

    first = validation_state(shared)
    second = validation_state(shared)

    assert first is second


def test_find_solution_cli_requires_boolean_universal(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    result_path = tmp_path / "result.json"
    monkeypatch.setattr(
        sys,
        "argv",
        ["runir-cli", "find-solution", "--args-json", "{}", "--result-json", str(result_path)],
    )
    with pytest.raises(KeyError, match="universal"):
        runir_cli.main()
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "runir-cli",
            "find-solution",
            "--args-json",
            '{"universal": "false"}',
            "--result-json",
            str(result_path),
        ],
    )
    with pytest.raises(ValueError, match="universal must be a boolean"):
        runir_cli.main()


def test_hard_timeouts_bound_whole_runir_call(monkeypatch: pytest.MonkeyPatch) -> None:
    calls: list[dict[str, Any]] = []

    def fake_invoke_mcp(**kwargs: Any) -> dict[str, Any]:
        calls.append(kwargs)
        return {"primary": {"successful": True}}

    monkeypatch.setattr(runir_api, "invoke_mcp", fake_invoke_mcp)
    shared: dict[str, Any] = {"config": RunConfig("gripper")}
    runir_api.run_find_solution(
        shared,
        domain_file="domain.pddl",
        problem_file="problem.pddl",
        sketch_file="policy.txt",
        classifier_file=None,
        output_dir="execute",
        universal=False,
        num_rollouts=5,
        random_seed_start=0,
        max_num_states=1_000_000,
        max_time_seconds=60.0,
        hard_timeout_seconds=60.0,
    )
    runir_api.run_find_solution(
        shared,
        domain_file="domain.pddl",
        problem_file="problem.pddl",
        sketch_file="policy.txt",
        classifier_file=None,
        output_dir="prove",
        universal=True,
        num_rollouts=5,
        random_seed_start=0,
        max_num_states=1_000_000,
        max_time_seconds=60.0,
        hard_timeout_seconds=60.0,
    )

    assert [call["tool"] for call in calls] == ["find-solution", "find-solution"]
    assert [call["args"]["universal"] for call in calls] == [False, True]
    assert [call["timeout"] for call in calls] == [60.0, 60.0]
    assert all(call["args"]["max_num_states"] == 1_000_000 for call in calls)
    assert all(call["args"]["max_time_seconds"] == 60.0 for call in calls)

    assert all(call["args"]["witness_trace"] is True for call in calls)
    assert all(call["args"]["plan_trace"] is True for call in calls)
    assert all(call["args"]["successors"] is True for call in calls)


def _run_fake_resource_solution(
    output_dir: Path,
    monkeypatch: pytest.MonkeyPatch,
    *,
    include_evidence: bool = True,
) -> dict[str, Any]:
    result = cast(
        FindPolicySolutionResult,
        SimpleNamespace(
            context=SimpleNamespace(problem_file=Path("p.pddl")),
            status=ValidationStatus.FAILURE,
            observation=SimpleNamespace(result_id="result-1", fingerprint=None),
            num_rollouts=3,
            results=(
                (
                    0,
                    SimpleNamespace(
                        status=SimpleNamespace(name="OUT_OF_STATES"),
                        is_successful=lambda: False,
                    ),
                ),
            ),
        ),
    )

    feedback = runir_api.RepeatFailureFeedback(False, 0, None)

    def fake_task(*_args: object) -> object:
        return object()

    def fake_policy(*_args: object) -> object:
        return object()

    def fake_classifier(*_args: object) -> None:
        return None

    def fake_fold(_observation: object) -> runir_api.RepeatFailureFeedback:
        return feedback

    def fake_dump_history(path: str | Path) -> Path:
        return Path(path)

    state = SimpleNamespace(
        task=fake_task,
        policy=fake_policy,
        classifier=fake_classifier,
        fold=fake_fold,
        dump_history=fake_dump_history,
    )

    def fake_validation_state(_shared: dict[str, Any]) -> SimpleNamespace:
        return state

    def fake_find_solution(*_args: object, **_kwargs: object) -> FindPolicySolutionResult:
        return result

    def fake_dump_result(*_args: object, **_kwargs: object) -> SimpleNamespace:
        return SimpleNamespace(output_dir=output_dir)

    monkeypatch.setattr(runir_api, "validation_state", fake_validation_state)
    monkeypatch.setattr(runir_api, "find_solution", fake_find_solution)
    monkeypatch.setattr(runir_api, "dump_result", fake_dump_result)

    payload, _ = runir_api.run_find_solution(
        {},
        domain_file="domain.pddl",
        problem_file="p.pddl",
        sketch_file="policy.txt",
        classifier_file=None,
        output_dir=output_dir,
        universal=True,
        num_rollouts=3,
        random_seed_start=0,
        max_num_states=10,
        max_time_seconds=1.0,
        include_witness=include_evidence,
        include_witness_trace=include_evidence,
        include_plan_trace=include_evidence,
        include_successors=include_evidence,
    )
    return payload


def test_solution_payload_preserves_mixed_manifest_evidence(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    output_dir = tmp_path / "execute"
    output_dir.mkdir()
    (output_dir / "manifest.json").write_text(
        """{
  "failures": [
    {"id": "cycle-001", "category": "cycle", "status": "out_of_states", "task_file": "p.pddl", "seed": null, "witness_path": "wc.psv"},
    {"id": "open_state-001", "category": "open_state", "status": "out_of_states", "task_file": "p.pddl", "seed": null, "witness_path": "w0.psv"}
  ],
  "successes": [
    {"id": "success-001", "category": "success", "status": "out_of_states", "task_file": "p.pddl", "seed": null, "witness_trace_path": "s1.psv"},
    {"id": "success-002", "category": "success", "status": "out_of_states", "task_file": "p.pddl", "seed": null, "witness_trace_path": "s2.psv"}
  ]
}
""",
        encoding="utf-8",
    )

    payload = _run_fake_resource_solution(output_dir, monkeypatch)

    assert [item["id"] for item in payload["items"]] == ["cycle-001", "open_state-001"]
    assert [item["seed"] for item in payload["items"]] == [None, None]
    assert [item["status"] for item in payload["items"]] == ["out_of_states", "out_of_states"]
    assert [item["id"] for item in payload["successes"]] == ["success-001", "success-002"]
    assert [item["status"] for item in payload["successes"]] == ["out_of_states", "out_of_states"]
    assert payload["primary"]["status"] == "out_of_states"
    assert payload["primary"]["category"] == "cycle"


def test_solution_payload_exposes_only_task_when_evidence_is_disabled(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    output_dir = tmp_path / "execute"
    output_dir.mkdir()
    (output_dir / "manifest.json").write_text(
        json.dumps({
            "failures": [{
                "id": "open_state-001",
                "category": "open_state",
                "status": "failure",
                "task_file": "p.pddl",
                "witness_path": "witness.psv",
            }],
            "successes": [{
                "id": "success-001",
                "category": "success",
                "task_file": "p.pddl",
                "witness_trace_path": "witness_trace.psv",
            }],
        }),
        encoding="utf-8",
    )

    payload = _run_fake_resource_solution(
        output_dir, monkeypatch, include_evidence=False
    )

    assert payload["items"] == [{"task": "p.pddl"}]
    assert payload["successes"] == []
    assert payload["primary"]["category"] == "open_state"
    assert payload["primary"]["status"] == "out_of_states"


@pytest.mark.parametrize(
    ("failure_category", "expected_category"),
    [
        (None, "out_of_states"),
        ("open_state", "open_state"),
        ("cycle", "cycle"),
        ("deadend", "deadend"),
    ],
)
def test_solution_payload_resource_precedence(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    failure_category: str | None,
    expected_category: str,
) -> None:
    output_dir = tmp_path / (failure_category or "resource")
    output_dir.mkdir()
    (output_dir / "manifest.json").write_text(
        json.dumps(
            {
                "failures": (
                    []
                    if failure_category is None
                    else [
                        {
                            "id": f"{failure_category}-001",
                            "category": failure_category,
                            "status": "out_of_states",
                            "task_file": "p.pddl",
                            "witness_path": "w.psv",
                        }
                    ]
                ),
                "successes": [],
            }
        ),
        encoding="utf-8",
    )

    payload = _run_fake_resource_solution(output_dir, monkeypatch)

    assert payload["primary"]["status"] == "out_of_states"
    assert payload["primary"]["category"] == expected_category
    if failure_category is None:
        assert payload["items"] == []
