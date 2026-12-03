from __future__ import annotations

from typing import Any, cast
import pytest

from pathlib import Path
from types import SimpleNamespace

from lgp.flow import validation


class FakePaths:
    def __init__(self, root: Path):
        self.root = root
        self.domain_pddl = root / "domain.pddl"
        self.domain_pddl.write_text("(define (domain d))", encoding="utf-8")


def test_prove_counterexample_retains_timeout_tasks(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    problem_dir = tmp_path / "batch"
    problem_dir.mkdir()
    for name in ("fail.pddl", "slow.pddl"):
        (problem_dir / name).write_text(f"(define (problem {name[:-5]}))", encoding="utf-8")
    sketch = tmp_path / "policy.txt"
    sketch.write_text("(:policy)", encoding="utf-8")
    shared: dict[str, Any] = {
        "config": SimpleNamespace(
            prove_max_time_s=5.0,
            validation_max_num_states=10,
            validation_num_rollouts=1,
            unsolvability_classifier_file=None,
            output_format="markdown",
            solution_witness=False,
            plan_trace=True,
            witness_trace=True,
            successors=True,
        ),
        "paths": FakePaths(tmp_path),
        "current_batch": {
            "name": "batch_001",
            "dir": str(problem_dir),
            "solvable": ["fail.pddl", "slow.pddl"],
            "domain_pddl": str(tmp_path / "domain.pddl"),
        },
        "current_sketch_path": str(sketch),
        "sketch_index": 1,
        "current_node_output_dir": str(tmp_path / "prove"),
        "deadline": None,
        "proved_frontier": {},
        "executed_frontier": {},
        "validation_context": {},
    }

    def fake_run_find_solution(_shared: Any, **kwargs: Any) -> tuple[dict[str, Any], None]:
        assert kwargs["include_witness"] is False
        assert kwargs["universal"] is True
        assert kwargs["max_time_seconds"] == 5.0
        problem = Path(kwargs["problem_file"]).name
        if problem == "fail.pddl":
            return {
                "primary": {"successful": False, "category": "open_state", "failure_category": "open_state"},
                "items": [{"task": problem}],
            }, None
        return {"primary": {"successful": False, "category": "timeout"}, "items": list[dict[str, Any]]()}, None

    monkeypatch.setattr(validation, "run_find_solution", fake_run_find_solution)

    verdict = validation.run_prove_stage(shared, side="generator", phase_label="generator:prove")

    assert verdict.counterexample is True
    current_batch = cast(dict[str, Any], shared["current_batch"])
    assert "slow.pddl" in cast(list[str], current_batch["solvable"])
    assert (problem_dir / "slow.pddl").exists()
