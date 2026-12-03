"""Tests for the shared-store guards (watchdog, no-progress, timeouts)."""

from __future__ import annotations

import time
from dataclasses import fields
from pathlib import Path
from typing import Any

import pytest

from lgp.flow.validation import start_trial, write_json_once
from lgp.runtime.config import RunConfig
from lgp.runtime.phase_agent import workspace_timeout
from lgp.runtime.shared import (
    WatchdogStop,
    agent_timeout,
    collect_metrics,
    enter_phase,
    fresh_batch_name,
    note_failure_signature,
    write_final_sketch,
    write_sketch,
    write_transcript,
)


def test_init_shared_logs_full_run_config(shared: dict[str, Any]) -> None:
    log = shared["paths"].run_log.read_text(encoding="utf-8")

    assert log.index("run start:") < log.index("RunConfig") < log.index("ablation:")
    positions = [log.index(f"\"{field.name}\":") for field in fields(RunConfig)]
    assert positions == sorted(positions)


class TestNoteFailureSignature:
    def test_increment_on_repeat_then_trips_at_cap(self, shared: dict[str, Any]) -> None:
        shared["config"].generator_max_repeat_failures = 3
        assert note_failure_signature(shared, "sig-a") is False  # 1
        assert note_failure_signature(shared, "sig-a") is False  # 2
        assert note_failure_signature(shared, "sig-a") is True   # 3 == cap
        assert shared["repeat_failures"] == 3

    def test_reset_on_changed_signature(self, shared: dict[str, Any]) -> None:
        note_failure_signature(shared, "sig-a")
        note_failure_signature(shared, "sig-a")
        assert note_failure_signature(shared, "sig-b") is False
        assert shared["repeat_failures"] == 1
        assert shared["last_failure_sig"] == "sig-b"


class TestEnterPhase:
    def test_records_phase_and_increments_steps(self, shared: dict[str, Any]) -> None:
        enter_phase(shared, "grow")
        assert shared["current_phase"] == "grow"
        assert shared["node_steps"] == 1

    def test_raises_on_node_step_cap(self, shared: dict[str, Any]) -> None:
        shared["config"].run_max_node_steps = 2
        enter_phase(shared, "a")
        enter_phase(shared, "b")
        with pytest.raises(WatchdogStop):
            enter_phase(shared, "c")

    def test_raises_on_deadline(self, shared: dict[str, Any]) -> None:
        shared["deadline"] = time.monotonic() - 1.0
        with pytest.raises(WatchdogStop):
            enter_phase(shared, "late")

    def test_generator_propose_allocates_fresh_refinement_each_time(self, shared: dict[str, Any]) -> None:
        enter_phase(shared, "generator:enter")
        enter_phase(shared, "generator:propose")
        first_propose = shared["current_node_output_dir"]
        enter_phase(shared, "generator:reformat")
        enter_phase(shared, "generator:propose")
        second_propose = shared["current_node_output_dir"]

        assert first_propose.endswith("generator/cycle_001/refinement_001/propose")
        assert second_propose.endswith("generator/cycle_001/refinement_002/propose")
        assert shared["generator_refinement"] == 2

    def test_adversary_first_attempt_stays_in_one_refinement_then_retries_advance(self, shared: dict[str, Any]) -> None:
        enter_phase(shared, "adversary:enter")
        enter_phase(shared, "adversary:reformat")
        first_reformat = shared["current_node_output_dir"]
        enter_phase(shared, "adversary:benchmark_propose")
        first_propose = shared["current_node_output_dir"]
        enter_phase(shared, "adversary:benchmark_create")
        first_create = shared["current_node_output_dir"]
        enter_phase(shared, "adversary:execute")
        first_execute = shared["current_node_output_dir"]
        enter_phase(shared, "adversary:prove")
        first_prove = shared["current_node_output_dir"]
        enter_phase(shared, "adversary:benchmark_propose")
        second_propose = shared["current_node_output_dir"]

        assert first_reformat.endswith("adversary/cycle_001/refinement_001/reformat")
        assert first_propose.endswith("adversary/cycle_001/refinement_001/benchmark_propose")
        assert first_create.endswith("adversary/cycle_001/refinement_001/benchmark_create")
        assert first_execute.endswith("adversary/cycle_001/refinement_001/execute")
        assert first_prove.endswith("adversary/cycle_001/refinement_001/prove")
        assert second_propose.endswith("adversary/cycle_001/refinement_002/benchmark_propose")
        assert shared["adversary_refinement"] == 2



class TestWorkspaceTimeout:
    def test_expired_deadline_stops_before_workspace_agent_call(self, shared: dict[str, Any]) -> None:
        shared["config"].run_watchdog_s = 1.0
        with pytest.raises(WatchdogStop):
            workspace_timeout(shared["config"], time.monotonic() - 1.0)


class TestAgentTimeout:
    def test_unlimited_returns_configured(self, shared: dict[str, Any]) -> None:
        shared["deadline"] = None
        assert agent_timeout(shared) == shared["config"].agent_timeout_s

    def test_clamped_to_remaining_budget(self, shared: dict[str, Any]) -> None:
        shared["config"].agent_timeout_s = 1000.0
        shared["deadline"] = time.monotonic() + 10.0
        assert 0.0 < agent_timeout(shared) <= 10.0

    def test_expired_deadline_stops_before_agent_call(self, shared: dict[str, Any]) -> None:
        shared["deadline"] = time.monotonic() - 100.0
        with pytest.raises(WatchdogStop):
            agent_timeout(shared)


def test_collect_metrics_shape(shared: dict[str, Any]) -> None:
    shared["done_reason"] = "success"
    shared["sketch_index"] = 4
    m = collect_metrics(shared)
    for key in ("done_reason", "sketch_index", "gan_round", "patched",
                "node_steps", "proved_frontier", "executed_frontier",
                "n_train_batches", "n_agent_calls", "ablation"):
        assert key in m
    assert m["done_reason"] == "success"
    assert m["n_train_batches"] == 0
    assert m["ablation"] == {
        "solution_witness": False,
        "witness_trace": False,
        "plan_trace": False,
        "successors": False,
    }


def test_write_sketch_is_idempotent_for_same_content(shared: dict[str, Any]) -> None:
    path = write_sketch(shared, 1, "(:sketch)\n")

    assert write_sketch(shared, 1, "(:sketch)") == path
    assert path.read_text(encoding="utf-8") == "(:sketch)\n"


def test_write_sketch_rejects_reused_index_with_different_content(shared: dict[str, Any]) -> None:
    path = write_sketch(shared, 1, "first")

    with pytest.raises(FileExistsError):
        write_sketch(shared, 1, "second")
    assert path.read_text(encoding="utf-8") == "first\n"


def test_write_final_sketch_rejects_conflicting_promotion(shared: dict[str, Any]) -> None:
    path = write_final_sketch(shared, "winner")

    assert write_final_sketch(shared, "winner\n") == path
    with pytest.raises(FileExistsError):
        write_final_sketch(shared, "other")
    assert path.read_text(encoding="utf-8") == "winner\n"


def teststart_trial_uses_first_free_sparse_trial_id(shared: dict[str, Any]) -> None:
    enter_phase(shared, "adversary:enter")
    enter_phase(shared, "adversary:benchmark_propose")
    enter_phase(shared, "adversary:validation")
    trials = shared["paths"].refinement_dir("adversary", 1, 1) / "validation" / "trials"
    (trials / "trial_001").mkdir(parents=True)
    (trials / "trial_003").mkdir(parents=True)
    sketch = shared["paths"].output_dir / "candidate.txt"
    sketch.write_text("(:sketch)\n", encoding="utf-8")

    trial = start_trial(shared, "adversary", index=7, rec={"name": "batch"}, program_path=sketch)

    assert trial == trials / "trial_002"
    assert (trial / "execute").is_dir()
    assert (trial / "prove").is_dir()
    assert not (trial / "policy.txt").exists()
    assert (trials / "trial_003").is_dir()
    assert '"trial": 2' in (trial / "meta.json").read_text(encoding="utf-8")


def test_trial_json_writer_rejects_existing_file(tmp_path: Path) -> None:
    path = tmp_path / "meta.json"

    write_json_once(path, {"trial": 1})

    with pytest.raises(FileExistsError):
        write_json_once(path, {"trial": 2})
    assert path.read_text(encoding="utf-8") == '{\n  "trial": 1\n}\n'


def test_fresh_batch_name_uses_first_free_sparse_id() -> None:
    batches = [{"name": "ce_001"}, {"name": "ce_003"}]

    assert fresh_batch_name(batches, "ce") == "ce_002"


def test_write_transcript_sanitizes_phase_filename_and_appends_side_logs(shared: dict[str, Any]) -> None:
    write_transcript(shared, {
        "phase": "generator:../bad/name",
        "backend": "dryrun",
        "model": "none",
        "returncode": 0,
        "duration_s": 0.1,
        "workspace": "workspace",
        "prompt": "prompt",
        "answer": "answer",
        "raw": "raw-output",
        "stderr": "stderr-output",
    })
    write_transcript(shared, {
        "phase": "adversary:benchmark_propose",
        "backend": "dryrun",
        "model": "none",
        "returncode": 0,
        "duration_s": 0.2,
        "workspace": "adversary-workspace",
        "prompt": "adversary prompt",
        "answer": "adversary answer",
        "raw": "adversary raw",
        "stderr": "adversary stderr",
    })

    files = sorted(shared["paths"].output_dir.rglob("*.prompt.md"))

    assert len(files) == 2
    assert files[0].name == "bad_name.prompt.md"
    assert "benchmark_propose.prompt.md" in {path.name for path in files}
    assert "# generator:../bad/name prompt" in files[0].read_text(encoding="utf-8")
    assert not list(shared["paths"].output_dir.rglob("agent_calls"))

    generator_log = shared["paths"].agent_side_log("generator").read_text(encoding="utf-8")
    adversary_log = shared["paths"].agent_side_log("adversary").read_text(encoding="utf-8")
    assert "=" * 88 in generator_log
    assert "# generator:../bad/name" in generator_log
    assert "location: ../bad/name" in generator_log
    assert "prompt" in generator_log
    assert "answer" in generator_log
    assert "raw-output" in generator_log
    assert "stderr-output" in generator_log
    assert "# adversary:benchmark_propose" not in generator_log
    assert "# adversary:benchmark_propose" in adversary_log
    assert "location: benchmark_propose" in adversary_log
    assert "adversary prompt" in adversary_log
    assert not (shared["paths"].output_dir / "agent.log").exists()

def test_write_result_rejects_existing_result_json(shared: dict[str, Any]) -> None:
    from lgp.runtime.shared import write_result

    shared["done_reason"] = "success"
    shared["paths"].finalize_dir.mkdir(parents=True, exist_ok=True)
    shared["paths"].result_json.write_text("stale\n", encoding="utf-8")

    with pytest.raises(FileExistsError):
        write_result(shared, None)

    assert shared["paths"].result_json.read_text(encoding="utf-8") == "stale\n"


@pytest.mark.parametrize("done_reason", ["generator_cap", "no_progress"])
def test_write_result_routes_generator_stuck_reasons_to_failure(shared: dict[str, Any], done_reason: Any) -> None:
    from lgp.runtime.shared import write_result

    shared["done_reason"] = done_reason
    shared["current_phase"] = "generator:propose"

    write_result(shared, None)

    assert shared["paths"].failure_result_json.is_file()
    assert not shared["paths"].result_json.exists()
    error_text = (shared["paths"].failure_dir / "error.md").read_text(encoding="utf-8")
    assert f"reason: `{done_reason}`" in error_text


def test_write_result_routes_unknown_done_reason_to_failure(shared: dict[str, Any]) -> None:
    from lgp.runtime.shared import write_result

    shared["done_reason"] = "unexpected_terminal_reason"
    shared["current_phase"] = "finalize"

    result = write_result(shared, None)

    assert result["metrics"]["timings"]
    assert shared["paths"].failure_result_json.is_file()
    assert not shared["paths"].result_json.exists()
    assert not (shared["paths"].finalize_dir / "summary.md").exists()


def test_init_shared_rejects_existing_nonempty_run_log(monkeypatch: pytest.MonkeyPatch, shared: dict[str, Any], tmp_path: Path) -> None:
    from lgp.runtime import shared as shared_mod

    class FakePaths:
        def __init__(self):
            self.run_id = "manual"
            self.output_dir = tmp_path / "run"
            self.run_log = self.output_dir / "run.log"
            self.initialize_dir = self.output_dir / "initialize"

        def reserve_output_dir(self):
            self.output_dir.mkdir(parents=True, exist_ok=True)
            self.run_log.write_text("stale\n", encoding="utf-8")
            return self

        def ensure_dirs(self):
            self.output_dir.mkdir(parents=True, exist_ok=True)
            self.initialize_dir.mkdir(parents=True, exist_ok=True)

        def workspace_dir(self, side: Any):
            return self.output_dir / str(side) / "workspace"

    def fake_make_paths(*_args: Any, **_kwargs: Any) -> FakePaths:
        return FakePaths()

    monkeypatch.setattr(shared_mod, "make_paths", fake_make_paths)

    with pytest.raises(FileExistsError):
        shared_mod.init_shared(shared["config"])


def test_console_logfile_initialization_does_not_truncate(tmp_path: Path) -> None:
    from lgp.runtime.console import console, set_console_logfile

    log = tmp_path / "run.log"
    log.write_text("existing\n", encoding="utf-8")

    set_console_logfile(log)
    console("next")

    text = log.read_text(encoding="utf-8")
    assert text.startswith("existing\n")
    assert "next" in text
