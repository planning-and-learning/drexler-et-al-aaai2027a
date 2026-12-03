from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import pytest

from experiments import combine, common


def _write_run(
    archive: Path,
    domain: str,
    tasks: list[tuple[str, int]],
    *,
    run_id: str = "run-1",
    status: str = "complete",
) -> Path:
    test_data = archive / domain / run_id / "finalize" / "test_data"
    test_data.mkdir(parents=True)
    (test_data / "domain.pddl").write_text(f"(domain {domain})", encoding="utf-8")
    (test_data / "winner_policy.txt").write_text(f"policy {domain}", encoding="utf-8")
    for relative_path, _ in tasks:
        problem = test_data / relative_path
        problem.parent.mkdir(parents=True, exist_ok=True)
        problem.write_text(f"problem {domain}", encoding="utf-8")
    (test_data / "result.json").write_text(
        json.dumps(
            {
                "status": status,
                "tasks": [
                    {"path": relative_path, "difficulty_rank": rank}
                    for relative_path, rank in tasks
                ],
            }
        ),
        encoding="utf-8",
    )
    return test_data


def _get_tasks(
    archive: Path,
    *,
    local_smoke: bool,
) -> list[common.BenchmarkTask]:
    return common.get_benchmark_tasks(archive, local_smoke=local_smoke)


def test_discovers_ranked_tasks_and_local_smoke_suite(tmp_path: Path) -> None:
    alpha = _write_run(
        tmp_path,
        "alpha",
        [("problems/a-hard.pddl", 2), ("problems/z-small.pddl", 1)],
    )
    zeta = _write_run(
        tmp_path,
        "zeta",
        [("problems/b-hard.pddl", 2), ("problems/y-small.pddl", 1)],
    )

    tasks = _get_tasks(tmp_path, local_smoke=False)
    assert [(task.domain, task.problem_file.name) for task in tasks] == [
        ("alpha", "z-small.pddl"),
        ("alpha", "a-hard.pddl"),
        ("zeta", "y-small.pddl"),
        ("zeta", "b-hard.pddl"),
    ]
    assert tasks[0].domain_file == alpha / "domain.pddl"
    assert tasks[0].policy_file == alpha / "winner_policy.txt"
    assert tasks[2].domain_file == zeta / "domain.pddl"
    assert tasks[2].policy_file == zeta / "winner_policy.txt"

    smoke_tasks = _get_tasks(tmp_path, local_smoke=True)
    assert [(task.domain, task.problem_file.name) for task in smoke_tasks] == [
        ("alpha", "z-small.pddl"),
        ("zeta", "y-small.pddl"),
    ]


def test_reports_resource_limit_failures(tmp_path: Path) -> None:
    limited = tmp_path / "limited"
    limited.mkdir()
    (limited / "run.err").write_text("terminate called after std::bad_alloc")
    (limited / "run.log").write_text("status: OUT_OF_TIME")
    props: dict[str, object] = {}
    common.PlannerParser().parse(limited, props)
    assert props["out_of_memory"] == 1
    assert props["out_of_time"] == 1
    assert props["failure"] == 0

    driver_timeout = tmp_path / "driver-timeout"
    driver_timeout.mkdir()
    (driver_timeout / "driver.log").write_text(
        "planner exceeded wall-clock time limit: 1800s"
    )
    driver_props: dict[str, object] = {}
    common.PlannerParser().parse(driver_timeout, driver_props)
    assert driver_props["out_of_time"] == 1
    assert driver_props["failure"] == 0

    failed = tmp_path / "failed"
    failed.mkdir()
    (failed / "run.log").write_text("status: FAILURE")
    failure_props: dict[str, object] = {}
    common.PlannerParser().parse(failed, failure_props)
    assert failure_props["failure"] == 1
    assert failure_props["out_of_memory"] == 0
    assert failure_props["out_of_time"] == 0

    clean = tmp_path / "clean"
    clean.mkdir()
    clean_props: dict[str, object] = {}
    common.PlannerParser().parse(clean, clean_props)
    assert clean_props["out_of_memory"] == 0
    assert clean_props["out_of_time"] == 0
    assert clean_props["failure"] == 0
    assert "out_of_memory" in common.get_attributes()
    assert "out_of_time" in common.get_attributes()
    assert "failure" in common.get_attributes()


def test_reports_val_plan_length_limit_separately(tmp_path: Path) -> None:
    too_long = tmp_path / "too-long"
    too_long.mkdir()
    (too_long / "run.log").write_text("plan_length: 9000\n", encoding="utf-8")
    props: dict[str, object] = {}
    common.PlannerParser().parse(too_long, props)
    assert props["plan_too_long_for_val"] == 1
    assert props["invalid"] == 0
    assert props["coverage"] == 1

    malformed = tmp_path / "malformed"
    malformed.mkdir()
    (malformed / "run.log").write_text(
        "plan_length: 8999\nBad plan description!\n", encoding="utf-8"
    )
    malformed_props: dict[str, object] = {}
    common.PlannerParser().parse(malformed, malformed_props)
    assert malformed_props["plan_too_long_for_val"] == 0
    assert malformed_props["invalid"] == 1
    assert malformed_props["coverage"] == 0
    assert "plan_too_long_for_val" in common.get_attributes()


def test_total_time_includes_planner_preprocessing(tmp_path: Path) -> None:
    run_dir = tmp_path / "run"
    run_dir.mkdir()
    (run_dir / "run.log").write_text(
        "Total time: 1.25s\n"
        "planner_wall_time: 3.750000000\n"
        "Solution found.\n",
        encoding="utf-8",
    )
    props: dict[str, object] = {}

    common.PlannerParser().parse(run_dir, props)

    assert props["total_time"] == 3.75


def test_combine_heldout_dir_defaults_and_accepts_repo_relative_override(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(sys, "argv", ["combine.py"])
    assert combine.get_heldout_dir() == combine.DEFAULT_HELDOUT_DIR.resolve()

    monkeypatch.setattr(
        sys,
        "argv",
        ["combine.py", "--heldout-dir", "heldout-custom", "--all"],
    )
    assert combine.get_heldout_dir() == (combine.REPO / "heldout-custom").resolve()


def test_rejects_multiple_runs(tmp_path: Path) -> None:
    _write_run(tmp_path, "alpha", [("problems/task.pddl", 1)], run_id="run-1")
    _write_run(tmp_path, "alpha", [("problems/task.pddl", 1)], run_id="run-2")

    with pytest.raises(RuntimeError, match="one.*run|multiple.*run"):
        _get_tasks(tmp_path, local_smoke=False)


def test_rejects_incomplete_run(tmp_path: Path) -> None:
    _write_run(
        tmp_path,
        "alpha",
        [("problems/task.pddl", 1)],
        status="incomplete",
    )

    with pytest.raises(ValueError, match="complete"):
        _get_tasks(tmp_path, local_smoke=False)


def test_rejects_missing_artifact(tmp_path: Path) -> None:
    test_data = _write_run(tmp_path, "alpha", [("problems/task.pddl", 1)])
    (test_data / "winner_policy.txt").unlink()

    with pytest.raises(FileNotFoundError, match="winner_policy"):
        _get_tasks(tmp_path, local_smoke=False)


def test_rejects_duplicate_smallest_rank(tmp_path: Path) -> None:
    _write_run(
        tmp_path,
        "alpha",
        [("problems/task-a.pddl", 1), ("problems/task-b.pddl", 1)],
    )

    with pytest.raises(ValueError, match="rank|difficulty_rank"):
        _get_tasks(tmp_path, local_smoke=True)


def test_runs_dir_defaults_and_accepts_repo_relative_override(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv(common.RUNS_DIR_ENV_VAR, raising=False)
    monkeypatch.setattr(sys, "argv", ["siwr_ground.py"])
    assert common.get_runs_dir() == common.DEFAULT_RUNS_DIR.resolve()

    monkeypatch.setattr(
        sys,
        "argv",
        ["siwr_ground.py", "--runs-dir", "runs-aaai2027submission-obfuscated"],
    )
    selected = (common.REPO / "runs-aaai2027submission-obfuscated").resolve()
    assert common.get_runs_dir() == selected
    assert os.environ[common.RUNS_DIR_ENV_VAR] == str(selected)

    monkeypatch.setattr(sys, "argv", ["siwr_ground.py"])
    assert common.get_runs_dir() == selected


def test_tetralith_exports_runs_dir(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(common.platform, "node", lambda: "tetralith1.nsc.liu.se")
    config = common.get_environment_config(50)

    assert isinstance(config.environment, common.TetralithEnvironment)
    assert config.environment.export == ["PATH", common.RUNS_DIR_ENV_VAR]


def test_planner_max_tasks() -> None:
    assert {key: planner["max_tasks"] for key, planner in common.PLANNERS.items()} == {
        "bfws": 100,
        "lama": 100,
        "siwr-ground": 50,
        "siwr-lifted": 50,
    }
