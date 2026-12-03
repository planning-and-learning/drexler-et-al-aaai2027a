from __future__ import annotations

from collections.abc import Mapping, Sequence
import json
from pathlib import Path
from typing import Any

import pytest
from pyrunir_mcp.keys import Keys as RunirKeys

from lgp.keys import Keys
from lgp.runtime.config import RunConfig
from lgp.runtime.harness.agent import AgentResult
from lgp.runtime import test_data


def _problem(name: str, fact: str) -> str:
    return f"(define (problem {name}) (:domain d) (:init ({fact})))\n"


def test_pddl_fingerprint_ignores_comments_formatting_and_problem_name() -> None:
    left = "; note\n( define ( problem train ) ( :domain d ) ( :init ( p ) ) )"
    right = "(define(problem held-out)(:domain d)(:init(p)))"

    assert test_data.pddl_fingerprint(left) == test_data.pddl_fingerprint(right)


def test_seedless_config_preserves_scale_but_removes_sampling_seed() -> None:
    assert test_data.seedless_config({"size": 4, "seed": 1}) == {"size": 4}
    assert test_data.seedless_config({"size": 4, "seed": 99}) == {"size": 4}


def test_generate_test_data_is_deduplicated_and_separate(
    shared: dict[str, Any],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    paths = shared["paths"]
    paths.finalize_dir.mkdir(parents=True, exist_ok=True)
    paths.result_json.write_text("sealed-result\n", encoding="utf-8")
    (paths.finalize_dir / "summary.md").write_text("sealed-summary\n", encoding="utf-8")
    paths.final_sketch.write_text("(:sketch)\n", encoding="utf-8")
    training_problem = paths.initialize_dir / "training.pddl"
    training_problem.write_text(_problem("train", "p"), encoding="utf-8")
    copied_training_problem = paths.output_dir / "adversary" / "copied-training.pddl"
    copied_training_problem.parent.mkdir(parents=True, exist_ok=True)
    copied_training_problem.write_text(_problem("copied", "p"), encoding="utf-8")
    shared["train_batches"] = [{Keys.CONFIGS: [{"size": 1, "seed": 1}]}]
    shared["benchmark_proposal_history"] = [
        {
            Keys.CONFIGS: [{"size": 1, "seed": seed} for seed in range(1000)],
            Keys.TASK_CONFIGS: {
                f"task_{seed}": {"size": 1, "seed": seed}
                for seed in range(1000)
            },
            Keys.INTENT: "training",
        }
    ]
    shared["adversary"] = {"session_id": "A1"}
    shared["generator_signature"] = "make_problem(seed: int)"
    shared["generator_source"] = "def make_problem(seed: int): ..."
    shared["config"].test_data_target_tasks = 4
    shared["config"].test_data_batch_size = 2
    shared["config"].test_data_max_iters = 5

    responses = iter([
        [{"size": 1, "seed": 2}, {"size": 2, "seed": 2}],
        [{"size": 2, "seed": 3}, {"size": 2, "seed": 4}],
        [{"size": 3, "seed": 5}, {"size": 3, "seed": 6}],
    ])
    agent_calls: list[tuple[str | None, str]] = []

    def fake_run_agent(
        phase: str,
        context: dict[str, Any],
        output_contract: str,
        config: RunConfig,
        timeout: float | None = None,
        session_id: str | None = None,
        resume_message: str | None = None,
    ) -> AgentResult:
        del phase, output_contract, timeout
        assert session_id is None
        assert resume_message is None
        prompt = str(context["held_out_test_data"])
        agent_calls.append((session_id, prompt))
        text = "```json\n" + json.dumps({
            "verdict": "PROBE",
            "intent": "moderate scale",
            "configs": next(responses),
        }) + "\n```"
        return AgentResult(
            text, "raw", prompt, config.backend, config.model, 0, 0.1,
            session_id=f"A{len(agent_calls) + 1}",
        )

    generated_calls: list[list[dict[str, object]]] = []

    def fake_generate(
        config: RunConfig,
        *,
        output_dir: Path,
        batch_name: str,
        configs: Sequence[Mapping[str, object]],
    ) -> dict[str, Any]:
        del config, batch_name
        clean = [dict(item) for item in configs]
        generated_calls.append(clean)
        output_dir.mkdir(parents=True)
        items: list[dict[str, Any]] = []
        for index, candidate in enumerate(clean, start=1):
            seed_value = candidate["seed"]
            assert isinstance(seed_value, int)
            seed = seed_value
            task = output_dir / f"generated_{seed}.pddl"
            task.write_text(
                _problem("renamed-duplicate", "p") if seed == 2
                else _problem(f"held-{seed}", f"p{seed}"),
                encoding="utf-8",
            )
            items.append({
                RunirKeys.INDEX: index,
                RunirKeys.CONFIG: candidate,
                Keys.PATH: task.as_posix(),
            })
        return {Keys.STATUS: "success", Keys.ITEMS: items}

    monkeypatch.setattr(test_data, "run_agent", fake_run_agent)
    monkeypatch.setattr(test_data, "generate_benchmark_tasks", fake_generate)

    result_before = paths.result_json.read_bytes()
    summary_before = (paths.finalize_dir / "summary.md").read_bytes()
    result = test_data.generate_test_data(shared)

    assert result[Keys.STATUS] == "complete"
    assert result[Keys.ACCEPTED_COUNT] == 4
    assert result[Keys.TIMINGS][Keys.N_AGENT_CALLS] == 3
    assert "- Agent calls: 3" in (paths.test_data_dir / "summary.md").read_text(encoding="utf-8")
    assert generated_calls == [
        [{"size": 2, "seed": 2}],
        [{"size": 2, "seed": 3}, {"size": 2, "seed": 4}],
        [{"size": 3, "seed": 5}, {"size": 3, "seed": 6}],
    ]
    assert [call[0] for call in agent_calls] == [None, None, None]
    assert "moderately beyond training" in agent_calls[0][1]
    assert "Propose exactly 2 task configuration(s)" in agent_calls[0][1]
    assert "Propose exactly 2 task configuration(s)" in agent_calls[2][1]
    assert "Immediately previous proposed task outcome" in agent_calls[1][1]
    assert "duplicate training or held-out PDDL" in agent_calls[1][1]
    assert '"seed": 1' not in agent_calls[0][1]
    assert '"seed": 999' not in agent_calls[0][1]
    assert '"size": 1' in agent_calls[0][1]
    assert len(agent_calls[0][1]) < 100_000
    assert '"seed": 3' in agent_calls[2][1]
    assert "```pddl\n(define (domain gripper-strips)" in agent_calls[0][1]
    assert sorted(path.name for path in paths.test_data_dir.joinpath("problems").glob("*.pddl")) == [
        "task_001.pddl", "task_002.pddl", "task_003.pddl", "task_004.pddl"
    ]
    training_index = json.loads(
        (paths.test_data_dir / "training_index.json").read_text(encoding="utf-8")
    )
    assert len(training_index["tasks"]) == 1
    assert training_index["configs"][0]["config"] == {"size": 1}
    assert paths.result_json.read_bytes() == result_before
    assert (paths.finalize_dir / "summary.md").read_bytes() == summary_before
    assert (paths.test_data_dir / "domain.pddl").is_file()
    assert (paths.test_data_dir / "winner_policy.txt").is_file()



def test_generate_test_data_cap_is_incomplete_and_separate(
    shared: dict[str, Any],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    paths = shared["paths"]
    paths.finalize_dir.mkdir(parents=True, exist_ok=True)
    paths.final_sketch.write_text("(:sketch)\n", encoding="utf-8")
    shared["config"].test_data_target_tasks = 2
    shared["config"].test_data_batch_size = 1
    shared["config"].test_data_max_iters = 2
    calls = 0

    def malformed_agent(
        phase: str,
        context: dict[str, Any],
        output_contract: str,
        config: RunConfig,
        timeout: float | None = None,
        session_id: str | None = None,
        resume_message: str | None = None,
    ) -> AgentResult:
        nonlocal calls
        del phase, output_contract, config, timeout
        assert session_id is None
        assert resume_message is None
        prompt = str(context["held_out_test_data"])
        calls += 1
        return AgentResult("not json", "raw", prompt, "test", None, 0, 0.0)

    monkeypatch.setattr(test_data, "run_agent", malformed_agent)

    result = test_data.generate_test_data(shared)

    assert result[Keys.STATUS] == "incomplete"
    assert result[Keys.ACCEPTED_COUNT] == 0
    assert result[Keys.PROPOSAL_ROUND] == 2
    assert result[Keys.TEST_DATA_BATCH_SIZE] == 1
    assert result[Keys.MAX_TEST_DATA_ITERS] == 2
    assert "test_data_max_iters=2" in result[Keys.REASON]
    assert "test_data_max_iters=2" in (
        paths.test_data_dir / "summary.md"
    ).read_text(encoding="utf-8")
    assert calls == 2


def test_nonzero_agent_exit_stops_without_retrying(
    shared: dict[str, Any],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    paths = shared["paths"]
    paths.finalize_dir.mkdir(parents=True, exist_ok=True)
    paths.final_sketch.write_text("(:sketch)\n", encoding="utf-8")
    shared["config"].test_data_max_iters = 5
    calls = 0

    def failed_agent(
        phase: str,
        context: dict[str, Any],
        output_contract: str,
        config: RunConfig,
        timeout: float | None = None,
        session_id: str | None = None,
        resume_message: str | None = None,
    ) -> AgentResult:
        nonlocal calls
        del phase, output_contract, config, timeout, session_id, resume_message
        calls += 1
        prompt = str(context["held_out_test_data"])
        return AgentResult("backend error", "raw", prompt, "codex", None, 1, 0.0)

    monkeypatch.setattr(test_data, "run_agent", failed_agent)

    result = test_data.generate_test_data(shared)

    assert calls == 1
    assert result[Keys.STATUS] == "error"
    assert "exited 1" in result[RunirKeys.ERROR]


def test_failed_agent_call_counts_wall_time_as_agentic(
    shared: dict[str, Any],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    paths = shared["paths"]
    paths.finalize_dir.mkdir(parents=True, exist_ok=True)
    paths.final_sketch.write_text("(:sketch)\n", encoding="utf-8")
    shared["config"].test_data_max_iters = 1
    timestamps = iter((10.0, 11.0, 14.0, 15.0))

    def fail_run_agent(*_args: object, **_kwargs: object) -> AgentResult:
        raise TimeoutError("agent timed out")

    monkeypatch.setattr(test_data.time, "monotonic", lambda: next(timestamps))
    monkeypatch.setattr(test_data, "run_agent", fail_run_agent)

    result = test_data.generate_test_data(shared)

    assert result[Keys.STATUS] == "error"
    assert result[Keys.TIMINGS] == {
        Keys.AGENTIC_S: 3.0,
        Keys.NON_AGENTIC_S: 2.0,
        Keys.TOTAL_S: 5.0,
        Keys.N_AGENT_CALLS: 1,
    }


def test_generate_test_data_setup_error_is_isolated(shared: dict[str, Any]) -> None:
    result = test_data.generate_test_data(shared)

    assert result[Keys.STATUS] == "error"
    assert result[Keys.ACCEPTED_COUNT] == 0
    assert (shared["paths"].test_data_dir / "result.json").is_file()


def _write_completed_run(run_dir: Path, test_data_status: str) -> None:
    initialize = run_dir / "initialize"
    finalize = run_dir / "finalize"
    initialize.mkdir(parents=True)
    finalize.mkdir()
    (finalize / "result.json").write_text(json.dumps({
        Keys.DOMAIN: "gripper",
        Keys.FAILURE: None,
        Keys.METRICS: {Keys.DONE_REASON: "success"},
    }), encoding="utf-8")
    (finalize / "winner_policy.txt").write_text("(:sketch)\n", encoding="utf-8")
    (initialize / "generator.py").write_text("def make_problem(size: int): ...\n", encoding="utf-8")
    (initialize / "generator_description.json").write_text(json.dumps({
        RunirKeys.PRIMARY: {RunirKeys.SIGNATURE: "(size: int)"},
    }), encoding="utf-8")
    current = finalize / "test_data"
    current.mkdir()
    (current / "result.json").write_text(json.dumps({
        Keys.STATUS: test_data_status,
        Keys.TARGET_COUNT: 7,
        Keys.TEST_DATA_BATCH_SIZE: 3,
        Keys.MAX_TEST_DATA_ITERS: 4,
    }), encoding="utf-8")


def _write_generator_cap_run(
    run_dir: Path,
    *,
    preserve_winner: bool,
    done_reason: str = "generator_cap",
) -> tuple[Path, Path]:
    initialize = run_dir / "initialize"
    finalize = run_dir / "finalize"
    failure = run_dir / "failure"
    initialize.mkdir(parents=True)
    finalize.mkdir()
    failure.mkdir()
    (failure / "result.json").write_text(
        json.dumps(
            {
                Keys.DOMAIN: "gripper",
                Keys.FAILURE: None,
                Keys.PHASE_AT_END: "finalize",
                Keys.METRICS: {Keys.DONE_REASON: done_reason},
            }
        ),
        encoding="utf-8",
    )
    (initialize / "generator.py").write_text(
        "def make_problem(size: int): ...\n", encoding="utf-8"
    )
    (initialize / "generator_description.json").write_text(
        json.dumps(
            {
                RunirKeys.PRIMARY: {RunirKeys.SIGNATURE: "(size: int)"},
            }
        ),
        encoding="utf-8",
    )

    committed = run_dir / "generator" / "cycle_001" / "exit" / "committed_policy.txt"
    committed.parent.mkdir(parents=True)
    committed.write_text("(:sketch (:features) (:rules))\n", encoding="utf-8")
    reformat = run_dir / "generator" / "cycle_002" / "refinement_001" / "reformat"
    marker = reformat / "checks" / "check_001" / "result.json"
    marker.parent.mkdir(parents=True)
    marker.write_text(
        json.dumps(
            {
                RunirKeys.PRIMARY: {RunirKeys.SUCCESSFUL: True},
            }
        ),
        encoding="utf-8",
    )
    latest = reformat / "policy.end.txt"
    latest.write_text("(:sketch (:features) (:rules ; latest\n))\n", encoding="utf-8")

    winner = finalize / "winner_policy.txt"
    if preserve_winner:
        winner.write_text(
            "(:sketch (:features) (:rules ; winner\n))\n", encoding="utf-8"
        )
    return winner, latest


def _skip_validate(_config: RunConfig) -> None:
    pass


def test_standalone_rerun_archives_incomplete_output(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    run_dir = tmp_path / "runs" / "gripper" / "run"
    _write_completed_run(run_dir, "incomplete")
    monkeypatch.setattr(RunConfig, "validate", _skip_validate)

    def fake_generate(shared: dict[str, Any]) -> dict[str, Any]:
        config = shared["config"]
        assert config.test_data_target_tasks == 7
        assert config.test_data_batch_size == 3
        assert config.test_data_max_iters == 4
        shared["paths"].test_data_dir.mkdir()
        return {Keys.STATUS: "complete"}

    monkeypatch.setattr(test_data, "generate_test_data", fake_generate)

    assert test_data.main(["--run-dir", str(run_dir)]) == 0
    assert (run_dir / "finalize" / "test_data.previous_001" / "result.json").is_file()
    assert (run_dir / "finalize" / "test_data").is_dir()


def test_standalone_rerun_refuses_complete_output(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    run_dir = tmp_path / "runs" / "gripper" / "run"
    _write_completed_run(run_dir, "complete")
    monkeypatch.setattr(RunConfig, "validate", _skip_validate)

    assert test_data.main(["--run-dir", str(run_dir)]) == 2
    assert (run_dir / "finalize" / "test_data").is_dir()
    assert not (run_dir / "finalize" / "test_data.previous_001").exists()


@pytest.mark.parametrize("preserve_winner", [True, False])
def test_standalone_accepts_generator_cap_and_selects_policy(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    preserve_winner: bool,
) -> None:
    run_dir = tmp_path / "runs" / "gripper" / "run"
    winner, latest = _write_generator_cap_run(
        run_dir,
        preserve_winner=preserve_winner,
    )
    monkeypatch.setattr(RunConfig, "validate", _skip_validate)
    selected: list[Path] = []

    def fake_generate(shared: dict[str, Any]) -> dict[str, Any]:
        selected.append(Path(shared[Keys.WINNER_SKETCH]))
        return {Keys.STATUS: "complete"}

    monkeypatch.setattr(test_data, "generate_test_data", fake_generate)

    assert test_data.main(["--run-dir", str(run_dir)]) == 0
    assert selected == [winner if preserve_winner else latest]


def test_standalone_refuses_non_generator_cap_failure(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    run_dir = tmp_path / "runs" / "gripper" / "run"
    _write_generator_cap_run(
        run_dir,
        preserve_winner=True,
        done_reason="no_progress",
    )
    monkeypatch.setattr(RunConfig, "validate", _skip_validate)

    assert test_data.main(["--run-dir", str(run_dir)]) == 2
