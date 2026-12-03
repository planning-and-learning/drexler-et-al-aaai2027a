from __future__ import annotations

from pathlib import Path
from typing import Any, cast

import pytest
from pyrunir_mcp.enums import RunStatus as RunirRunStatus
from pyrunir_mcp.keys import Keys as RunirKeys
from pytyr_mcp.keys import Keys as TyrKeys

from lgp.flow.benchmark_refinement import runtime as benchmark
from lgp.flow.execute.runtime import route_adversary_terminal_verdict
from lgp.flow.validation import Verdict, run_validation, sync_probe_outcome_metrics
from lgp.keys import Keys
from lgp.runtime.runir_api import validation_state


def _make_problem(size: int) -> str:
    balls = " ".join(f"ball{index}" for index in range(1, size + 1))
    init = "\n".join(
        f"    (ball ball{index})\n    (at ball{index} rooma)"
        for index in range(1, size + 1)
    )
    goals = "\n".join(f"      (at ball{index} roomb)" for index in range(1, size + 1))
    return f"""(define (problem gripper-{size})
  (:domain gripper-strips)
  (:objects left right {balls})
  (:init
    (room rooma)
    (room roomb)
    (gripper left)
    (gripper right)
{init}
    (free left)
    (free right)
    (at-robby rooma)
  )
  (:goal
    (and
{goals}
    )
  )
)
"""


def _reordered_problem(size: int) -> str:
    return (
        _make_problem(size)
        .replace(
            "    (room rooma)\n    (room roomb)",
            "    (room roomb)\n    (room rooma)",
        )
        .replace(
            "    (free left)\n    (free right)",
            "    (free right)\n    (free left)",
        )
    )


def test_stage_deduplicates_canonical_task_before_solvability(
    shared: dict[str, Any], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    problems = tmp_path / "generated"
    problems.mkdir()
    (problems / "first.pddl").write_text(_make_problem(2), encoding="utf-8")
    (problems / "equivalent.pddl").write_text(_reordered_problem(2), encoding="utf-8")
    (problems / "changed.pddl").write_text(_make_problem(3), encoding="utf-8")
    calls: list[str] = []

    def generate(*_args: object, **_kwargs: object) -> dict[str, Any]:
        return {
            RunirKeys.PRIMARY: {
                RunirKeys.DOMAIN_PATH: str(shared["paths"].domain_pddl),
                Keys.PROBLEM_DIR: str(problems),
            },
            Keys.ITEMS: [
                {TyrKeys.NAME: "first.pddl", RunirKeys.INDEX: 1},
                {TyrKeys.NAME: "equivalent.pddl", RunirKeys.INDEX: 2},
                {TyrKeys.NAME: "changed.pddl", RunirKeys.INDEX: 3},
            ],
        }

    monkeypatch.setattr(
        benchmark,
        "generate_benchmark_tasks",
        generate,
    )

    def solvable(**kwargs: object) -> dict[str, bool]:
        calls.append(Path(str(kwargs["problem_file"])).name)
        return {TyrKeys.SOLVED: True}

    monkeypatch.setattr(benchmark, "find_satisficing_plan_result", solvable)
    rec = benchmark.stage_agentic_benchmark_batch(
        shared, [{"n": 1}, {"n": 2}, {"n": 3}]
    )

    assert calls == ["first.pddl", "changed.pddl"]
    assert len(rec[Keys.SOLVABLE]) == 2
    assert len(set(cast(dict[str, str], rec[Keys.TASK_IDENTITIES]).values())) == 2
    assert rec[Keys.ZERO_SOLVABLE_CONFIGS] == 0
    assert shared[Keys.N_SOLVABLE_PROBES] == 2
    assert len(validation_state(shared).domains) == 1


def test_replay_pool_offsets_configuration_groups(
    shared: dict[str, Any], tmp_path: Path
) -> None:
    domain = shared["paths"].domain_pddl

    def stage(
        name: str, task: str, base_configs: list[dict[str, int]], index: int
    ) -> dict[str, Any]:
        directory = tmp_path / name
        directory.mkdir()
        (directory / task).write_text(_make_problem(index + 1), encoding="utf-8")
        return {
            TyrKeys.NAME: name,
            Keys.DIR: str(directory),
            Keys.DOMAIN_PDDL: str(domain),
            Keys.CONFIGS: base_configs,
            Keys.BASE_CONFIGS: base_configs,
            Keys.SOLVABLE: [task],
            Keys.UNSOLVABLE: [],
            Keys.TASK_CONFIGS: {task: base_configs[index]},
            Keys.TASK_BASE_CONFIG_INDICES: {task: index},
            Keys.TASK_IDENTITIES: {task: f"identity-{name}"},
        }

    first = stage("first", "first.pddl", [{"n": 1}, {"n": 2}], 1)
    second = stage("second", "second.pddl", [{"n": 3}], 0)
    benchmark.archive_staged_probes(shared, first)
    pool = benchmark.archive_staged_probes(shared, second)

    assert pool is not None
    assert pool[Keys.SOLVABLE] == ["first.pddl", "second.pddl"]
    assert pool[Keys.TASK_BASE_CONFIG_INDICES] == {
        "first.pddl": 1,
        "second.pddl": 2,
    }


def test_replay_runs_once_per_candidate_and_does_not_advance_round(
    shared: dict[str, Any], tmp_path: Path
) -> None:
    task = tmp_path / "probe.pddl"
    task.write_text(_make_problem(1), encoding="utf-8")
    stage: dict[str, Any] = {
        TyrKeys.NAME: "probe",
        Keys.DIR: str(tmp_path),
        Keys.DOMAIN_PDDL: str(shared["paths"].domain_pddl),
        Keys.CONFIGS: [{"n": 1}],
        Keys.BASE_CONFIGS: [{"n": 1}],
        Keys.SOLVABLE: [task.name],
        Keys.UNSOLVABLE: [],
        Keys.TASK_CONFIGS: {task.name: {"n": 1}},
        Keys.TASK_BASE_CONFIG_INDICES: {task.name: 0},
        Keys.TASK_IDENTITIES: {task.name: "identity"},
    }
    benchmark.archive_staged_probes(shared, stage)
    shared["latest_adversary_probe_batch"] = stage
    shared["adversary"] = {"signal": "LIKELY"}
    shared[Keys.SKETCH_INDEX] = 1

    assert benchmark.prepare_adversary_replay(shared)
    assert (
        route_adversary_terminal_verdict(
            shared,
            Verdict(
                True,
                False,
                "prove",
                detail="replay passed",
                verified=True,
            ),
        )
        == "unlikely"
    )
    assert shared["adversary_round"] == 0
    assert shared["current_batch"] is stage
    assert not benchmark.prepare_adversary_replay(shared)
    shared[Keys.SKETCH_INDEX] = 2
    assert benchmark.prepare_adversary_replay(shared)


def test_replay_validates_all_historical_batches_once(
    shared: dict[str, Any], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    for index in (1, 2):
        directory = tmp_path / f"batch-{index}"
        directory.mkdir()
        name = f"probe-{index}.pddl"
        (directory / name).write_text(_make_problem(index), encoding="utf-8")
        stage: dict[str, Any] = {
            TyrKeys.NAME: f"batch-{index}",
            Keys.DIR: str(directory),
            Keys.DOMAIN_PDDL: str(shared["paths"].domain_pddl),
            Keys.CONFIGS: [{"n": index}],
            Keys.BASE_CONFIGS: [{"n": index}],
            Keys.SOLVABLE: [name],
            Keys.UNSOLVABLE: [],
            Keys.TASK_CONFIGS: {name: {"n": index}},
            Keys.TASK_BASE_CONFIG_INDICES: {name: 0},
            Keys.TASK_IDENTITIES: {name: f"identity-{index}"},
        }
        benchmark.archive_staged_probes(
            shared,
            stage,
        )
    sketch = tmp_path / "policy.txt"
    sketch.write_text("policy", encoding="utf-8")
    shared["current_sketch_path"] = sketch
    shared[Keys.SKETCH_INDEX] = 3
    shared["adversary"] = {"signal": "LIKELY"}
    calls: list[tuple[str, bool]] = []

    def passed(*_args: object, **kwargs: object) -> tuple[dict[str, Any], None]:
        calls.append(
            (Path(str(kwargs["problem_file"])).name, bool(kwargs["universal"]))
        )
        return (
            {
                RunirKeys.PRIMARY: {
                    RunirKeys.SUCCESSFUL: True,
                    RunirKeys.CATEGORY: RunirRunStatus.SUCCESS,
                    RunirKeys.STATUS: RunirRunStatus.SUCCESS,
                },
                Keys.ITEMS: [],
                RunirKeys.SUCCESSES: [],
            },
            None,
        )

    monkeypatch.setattr("lgp.flow.validation.run_find_solution", passed)
    assert benchmark.prepare_adversary_replay(shared)
    verdict = run_validation(
        shared, side="adversary", phase_label="adversary:validation"
    )

    assert calls == [
        ("probe-1.pddl", False),
        ("probe-2.pddl", False),
        ("probe-1.pddl", True),
        ("probe-2.pddl", True),
    ]
    assert route_adversary_terminal_verdict(shared, verdict) == "unlikely"
    assert not benchmark.prepare_adversary_replay(shared)


def test_resource_limited_replay_is_terminally_inconclusive(
    shared: dict[str, Any], tmp_path: Path
) -> None:
    task = tmp_path / "probe.pddl"
    task.write_text(_make_problem(1), encoding="utf-8")
    stage: dict[str, Any] = {
        TyrKeys.NAME: "probe",
        Keys.DIR: str(tmp_path),
        Keys.DOMAIN_PDDL: str(shared["paths"].domain_pddl),
        Keys.CONFIGS: [{"n": 1}],
        Keys.BASE_CONFIGS: [{"n": 1}],
        Keys.SOLVABLE: [task.name],
        Keys.UNSOLVABLE: [],
        Keys.TASK_CONFIGS: {task.name: {"n": 1}},
        Keys.TASK_BASE_CONFIG_INDICES: {task.name: 0},
        Keys.TASK_IDENTITIES: {task.name: "identity"},
    }
    benchmark.archive_staged_probes(shared, stage)
    shared[Keys.SKETCH_INDEX] = 1
    assert benchmark.prepare_adversary_replay(shared)

    route = route_adversary_terminal_verdict(
        shared,
        Verdict(True, False, "execute", detail="state limit", verified=False),
    )

    assert route == "inconclusive"
    assert shared["done_reason"] == "inconclusive"


def test_passing_probe_is_archived_then_promoted_when_replay_fails(
    shared: dict[str, Any], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    problem = tmp_path / "probe.pddl"
    problem.write_text(_make_problem(1), encoding="utf-8")
    sketch = tmp_path / "policy.txt"
    sketch.write_text("policy", encoding="utf-8")
    stage: dict[str, Any] = {
        TyrKeys.NAME: "probe",
        Keys.ROLE: "adversary_probe",
        Keys.DIR: str(tmp_path),
        Keys.DOMAIN_PDDL: str(shared["paths"].domain_pddl),
        Keys.CONFIGS: [{"n": 1}],
        Keys.BASE_CONFIGS: [{"n": 1}],
        Keys.SOLVABLE: [problem.name],
        Keys.UNSOLVABLE: [],
        Keys.TASK_CONFIGS: {problem.name: {"n": 1}},
        Keys.TASK_BASE_CONFIG_INDICES: {problem.name: 0},
        Keys.TASK_IDENTITIES: {problem.name: "canonical-task"},
    }
    benchmark.archive_staged_probes(shared, stage)
    shared["latest_adversary_probe_batch"] = stage
    shared["staged_benchmark_batch"] = stage
    shared["current_batch"] = stage
    shared["current_sketch_path"] = sketch
    shared[Keys.SKETCH_INDEX] = 1
    shared["adversary"] = {"signal": "PROBE"}
    failing = {"value": False}

    def result(*_args: object, **kwargs: object) -> tuple[dict[str, Any], None]:
        if not kwargs["universal"] and failing["value"]:
            return (
                {
                    RunirKeys.PRIMARY: {
                        RunirKeys.SUCCESSFUL: False,
                        RunirKeys.CATEGORY: "open_state",
                        RunirKeys.STATUS: "open_state",
                    },
                    Keys.ITEMS: [{TyrKeys.TASK: problem.name}],
                },
                None,
            )
        return (
            {
                RunirKeys.PRIMARY: {
                    RunirKeys.SUCCESSFUL: True,
                    RunirKeys.CATEGORY: RunirRunStatus.SUCCESS,
                    RunirKeys.STATUS: RunirRunStatus.SUCCESS,
                },
                Keys.ITEMS: [],
                RunirKeys.SUCCESSES: [],
            },
            None,
        )

    monkeypatch.setattr("lgp.flow.validation.run_find_solution", result)
    passed = run_validation(
        shared, side="adversary", phase_label="adversary:validation"
    )
    assert passed.verified
    assert route_adversary_terminal_verdict(shared, passed) == "unlikely"
    assert not list(
        shared["paths"].workspace_dir("generator").joinpath("problems").glob("*.pddl")
    )

    shared[Keys.SKETCH_INDEX] = 2
    shared["adversary_task_outcomes"][2] = {}
    assert benchmark.prepare_adversary_replay(shared)
    failing["value"] = True
    replay = run_validation(
        shared, side="adversary", phase_label="adversary:validation"
    )
    assert replay.counterexample
    assert route_adversary_terminal_verdict(shared, replay) == "unsolved"
    assert shared[Keys.N_PROMOTED_TASKS] == 1
    assert shared["train_batches"][0][Keys.SOLVABLE] == [problem.name]
    assert list(
        shared["paths"].workspace_dir("generator").joinpath("problems").glob("*.pddl")
    )


def test_latest_candidate_outcomes_replace_prior_stage_classifications(
    shared: dict[str, Any], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    problem = tmp_path / "probe.pddl"
    problem.write_text(_make_problem(1), encoding="utf-8")
    sketch = tmp_path / "policy.txt"
    sketch.write_text("policy", encoding="utf-8")
    shared["current_sketch_path"] = sketch
    shared[Keys.SKETCH_INDEX] = 4
    shared["current_batch"] = {
        TyrKeys.NAME: "probe",
        Keys.ROLE: "adversary_probe",
        Keys.DIR: str(tmp_path),
        Keys.DOMAIN_PDDL: str(shared["paths"].domain_pddl),
        Keys.SOLVABLE: [problem.name],
        Keys.UNSOLVABLE: [],
        Keys.TASK_IDENTITIES: {problem.name: "canonical-task"},
    }
    mode = {"execute": "resource", "prove": "pass"}

    def result(*_args: object, **kwargs: object) -> tuple[dict[str, Any], None]:
        stage = "prove" if kwargs["universal"] else "execute"
        classification = mode[stage]
        if classification == "pass":
            return (
                {
                    RunirKeys.PRIMARY: {
                        RunirKeys.SUCCESSFUL: True,
                        RunirKeys.CATEGORY: RunirRunStatus.SUCCESS,
                        RunirKeys.STATUS: RunirRunStatus.SUCCESS,
                    },
                    Keys.ITEMS: [],
                    RunirKeys.SUCCESSES: [],
                },
                None,
            )
        if classification == "resource":
            return (
                {
                    RunirKeys.PRIMARY: {
                        RunirKeys.SUCCESSFUL: False,
                        RunirKeys.CATEGORY: "resource_limit",
                        RunirKeys.STATUS: "resource_limit",
                    },
                    Keys.ITEMS: [],
                },
                None,
            )
        return (
            {
                RunirKeys.PRIMARY: {
                    RunirKeys.SUCCESSFUL: False,
                    RunirKeys.CATEGORY: "open_state",
                    Keys.FAILURE_CATEGORY: "open_state",
                },
                Keys.ITEMS: [{TyrKeys.TASK: problem.name}],
            },
            None,
        )

    monkeypatch.setattr("lgp.flow.validation.run_find_solution", result)
    run_validation(shared, side="adversary", phase_label="adversary:validation")
    assert shared[Keys.N_RESOURCE_LIMITED_PROBES] == 1

    mode.update(execute="pass", prove="pass")
    run_validation(shared, side="adversary", phase_label="adversary:validation")
    assert shared[Keys.N_RESOURCE_LIMITED_PROBES] == 0
    assert shared[Keys.N_PASSING_UNPROMOTED_PROBES] == 1

    mode["prove"] = "counterexample"
    run_validation(shared, side="adversary", phase_label="adversary:validation")
    assert shared[Keys.N_PROOF_COUNTEREXAMPLES] == 1
    assert shared[Keys.N_PASSING_UNPROMOTED_PROBES] == 0

    shared["adversary_task_outcomes"][5] = {
        "other": {"execute": "counterexample", "batch": "later", "task": "x"}
    }
    sync_probe_outcome_metrics(shared, 4)
    assert shared[Keys.N_PROOF_COUNTEREXAMPLES] == 1
    shared["adversary_promoted_task_identities"].add("promoted")
    shared["adversary_task_outcomes"][6] = {
        "promoted": {"execute": "pass", "prove": "pass", "batch": "old"}
    }
    sync_probe_outcome_metrics(shared, 6)
    assert shared[Keys.N_PASSING_UNPROMOTED_PROBES] == 0


def test_later_pass_cannot_hide_retained_resource_classification(
    shared: dict[str, Any],
) -> None:
    shared[Keys.N_RESOURCE_LIMITED_PROBES] = 1
    shared["adversary"] = {"signal": "LIKELY"}

    route = route_adversary_terminal_verdict(
        shared,
        Verdict(True, False, "prove", detail="new batch passed", verified=True),
    )

    assert route == "inconclusive"
    assert shared["done_reason"] == "inconclusive"
