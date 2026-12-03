from __future__ import annotations

from itertools import product
from pathlib import Path
from typing import Any, cast

import importlib

import pytest

from lgp.runtime.config import CODEX_REASONING_EFFORTS, RunConfig
from lgp.runtime.stability import StabilityArgs


def test_parse_args_defaults_to_unique_runs_directory(monkeypatch: pytest.MonkeyPatch) -> None:
    main = importlib.import_module("lgp.runtime.main")
    def fake_strftime(_fmt: str) -> str:
        return "20300102-030405"

    monkeypatch.setattr(main.time, "strftime", fake_strftime)
    monkeypatch.setattr(main.os, "getpid", lambda: 12345)

    config = main.parse_args(["--domain_name", "gripper"])

    assert config.run_root == "runs"
    assert config.backend == "codex"
    assert config.run_id == "20300102-030405-12345"
    assert config.validation_max_num_states == 1_000_000
    assert config.execute_max_time_s == 60.0
    assert config.prove_max_time_s == 60.0
    assert config.adversary_batch_size == 1
    assert config.adversary_num_configs == 3
    assert config.adversary_task_seed_start == 0
    assert config.adversary_max_seed_attempts == 30
    assert (
        config.adversary_max_unverifiable_tasks
        == config.adversary_max_seed_attempts
    )
    assert config.adversary_max_unverifiable_rounds == 2
    assert config.validation_num_rollouts == 1
    assert config.generator_max_iters == 10
    assert config.adversary_max_iters == 50
    assert config.adversary_max_rounds == 3
    assert config.solution_witness is False
    assert config.witness_trace is False
    assert config.plan_trace is False
    assert config.successors is False
    assert config.generator_max_repeat_failures == 3
    assert config.test_data_target_tasks == 100
    assert config.test_data_batch_size == 10
    assert config.test_data_max_iters == 30
    assert config.agent_workspace_timeout_s == 1800.0
    assert config.agent_timeout_s == 1800.0


@pytest.mark.parametrize(
    ("witness_trace", "plan_trace", "successors"),
    tuple(product((False, True), repeat=3)),
)
def test_parse_args_supports_all_ablation_combinations(
    witness_trace: bool,
    plan_trace: bool,
    successors: bool,
) -> None:
    main = importlib.import_module("lgp.runtime.main")
    flags = (
        ("witness-trace", witness_trace),
        ("plan-trace", plan_trace),
        ("successors", successors),
    )

    config = main.parse_args(
        ["--domain_name", "gripper"]
        + [f"--{'' if enabled else 'no-'}{name}" for name, enabled in flags]
    )

    assert config.witness_trace is witness_trace
    assert config.plan_trace is plan_trace
    assert config.successors is successors


def test_parse_args_supports_solution_witness() -> None:
    main = importlib.import_module("lgp.runtime.main")

    assert main.parse_args(
        ["--domain_name", "gripper", "--solution-witness"]
    ).solution_witness is True
    assert main.parse_args(
        ["--domain_name", "gripper", "--no-solution-witness"]
    ).solution_witness is False


@pytest.mark.parametrize("prefix", ("", "no-"))
def test_parse_args_supports_ablation_snake_case_aliases(prefix: str) -> None:
    main = importlib.import_module("lgp.runtime.main")

    config = main.parse_args(
        [
            "--domain_name",
            "gripper",
            f"--{prefix}solution_witness",
            f"--{prefix}witness_trace",
            f"--{prefix}plan_trace",
        ]
    )

    expected = not prefix
    assert config.solution_witness is expected
    assert config.witness_trace is expected
    assert config.plan_trace is expected


def test_parse_args_preserves_explicit_run_root_and_run_id(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    main = importlib.import_module("lgp.runtime.main")
    def fake_strftime(_fmt: str) -> str:
        return "unused"

    monkeypatch.setattr(main.time, "strftime", fake_strftime)
    monkeypatch.setattr(main.os, "getpid", lambda: 999)

    config = main.parse_args([
        "--domain_name", "gripper",
        "--run_root", str(tmp_path / "runs"),
        "--run_id", "manual",
        "--generator_max_iters", "7",
        "--adversary_max_iters", "8",
        "--no-agent-session",
    ])

    assert config.run_root == str(tmp_path / "runs")
    assert config.run_id == "manual"
    assert config.generator_max_iters == 7
    assert config.adversary_max_iters == 8
    assert config.agent_session is False


def test_iteration_limits_accept_kebab_case() -> None:
    main = importlib.import_module("lgp.runtime.main")

    config = main.parse_args([
        "--domain_name", "gripper",
        "--generator-max-iters", "7",
        "--adversary-max-iters", "8",
        "--adversary-num-configs", "2",
        "--adversary-task-seed-start", "10",
        "--adversary-max-seed-attempts", "7",
        "--adversary-max-unverifiable-tasks", "4",
        "--adversary-max-rounds", "6",
        "--adversary-max-unverifiable-rounds", "3",
    ])

    assert config.generator_max_iters == 7
    assert config.adversary_max_iters == 8
    assert config.adversary_num_configs == 2
    assert config.adversary_task_seed_start == 10
    assert config.adversary_max_seed_attempts == 7
    assert config.adversary_max_unverifiable_tasks == 4
    assert config.adversary_max_rounds == 6
    assert config.adversary_max_unverifiable_rounds == 3


def test_stability_harness_launches_runtime_main(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    from types import SimpleNamespace

    stability = importlib.import_module("lgp.runtime.stability")
    calls: list[list[str]] = []

    def fake_run(cmd: Any, **kwargs: Any):
        calls.append(cmd)
        return SimpleNamespace(returncode=1, stderr="no result")

    monkeypatch.setattr(stability.subprocess, "run", fake_run)
    args = cast(StabilityArgs, SimpleNamespace(
        domain_name="gripper",
        backend="claude",
        run_root=str(tmp_path / "runs"),
        run_watchdog_s=1.0,
        run_max_node_steps=2,
        generator_max_iters=3,
        adversary_max_iters=4,
        adversary_max_rounds=None,
        adversary_num_configs=2,
        adversary_task_seed_start=11,
        adversary_max_seed_attempts=7,
        adversary_max_unverifiable_tasks=5,
        adversary_max_unverifiable_rounds=None,
        gan_max_rounds=None,
        generator_max_repeat_failures=None,
        generator_max_redesign_escalations=None,
        syntax_repair_max_attempts=None,
        agent_max_retries=None,
        model=None,
        reasoning_effort=None,
        agent_dry_run_dir=None,
        harness_timeout_s=5.0,
    ))

    rec = stability._run_once(args, "rid")

    assert str(calls[0][0]).endswith("prompt-prove-patch")
    assert "-m" not in calls[0]
    assert calls[0][calls[0].index("--generator_max_iters") + 1] == "3"
    assert calls[0][calls[0].index("--adversary_max_iters") + 1] == "4"
    assert calls[0][calls[0].index("--adversary_num_configs") + 1] == "2"
    assert calls[0][calls[0].index("--adversary_task_seed_start") + 1] == "11"
    assert calls[0][calls[0].index("--adversary_max_seed_attempts") + 1] == "7"
    assert calls[0][calls[0].index("--adversary_max_unverifiable_tasks") + 1] == "5"
    assert rec["result"]["failure"]["type"] == "NoResultJson"


def test_stability_report_json_is_newline_terminated(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    from types import SimpleNamespace

    stability = importlib.import_module("lgp.runtime.stability")

    calls: list[list[str]] = []

    def fake_run(cmd: Any, **kwargs: Any):
        calls.append(cmd)
        return SimpleNamespace(returncode=1, stderr="no result")

    monkeypatch.setattr(stability.subprocess, "run", fake_run)
    report = tmp_path / "report.json"

    rc = stability.main([
        "--domain_name", "gripper",
        "--runs", "1",
        "--run_root", str(tmp_path / "runs"),
        "--generator-max-iters", "7",
        "--adversary-max-iters", "8",
        "--report", str(report),
    ])

    assert rc == 1
    assert calls[0][calls[0].index("--backend") + 1] == "codex"
    assert calls[0][calls[0].index("--run_max_node_steps") + 1] == "5000"
    assert calls[0][calls[0].index("--generator_max_iters") + 1] == "7"
    assert calls[0][calls[0].index("--adversary_max_iters") + 1] == "8"
    text = report.read_text(encoding="utf-8")
    assert text.endswith("\n")
    assert '"report_path"' in text


def test_init_shared_allocates_fresh_directory_for_reused_run_id(tmp_path: Path) -> None:
    shared_mod = importlib.import_module("lgp.runtime.shared")
    main = importlib.import_module("lgp.runtime.main")

    cfg1 = main.parse_args([
        "--domain_name", "gripper",
        "--run_root", str(tmp_path / "runs"),
        "--run_id", "manual",
    ])
    cfg2 = main.parse_args([
        "--domain_name", "gripper",
        "--run_root", str(tmp_path / "runs"),
        "--run_id", "manual",
    ])

    shared1 = shared_mod.init_shared(cfg1)
    shared2 = shared_mod.init_shared(cfg2)

    assert shared1["paths"].output_dir == tmp_path / "runs" / "gripper" / "manual"
    assert shared2["paths"].output_dir == tmp_path / "runs" / "gripper" / "manual-002"
    assert cfg1.run_id == "manual"
    assert cfg2.run_id == "manual-002"
    assert shared1["paths"].result_json != shared2["paths"].result_json
    assert shared1["paths"].test_data_dir == shared1["paths"].finalize_dir / "test_data"
    assert shared1["paths"].agent_side_log("generator").exists()
    assert shared1["paths"].agent_side_log("adversary").exists()
    assert shared2["paths"].agent_side_log("generator").exists()
    assert shared2["paths"].agent_side_log("adversary").exists()
    assert not (shared1["paths"].output_dir / "agent.log").exists()
    assert not (shared2["paths"].output_dir / "agent.log").exists()


def test_stability_result_path_resolves_allocated_suffix(tmp_path: Path) -> None:
    from types import SimpleNamespace

    stability = importlib.import_module("lgp.runtime.stability")
    args = SimpleNamespace(domain_name="gripper", run_root=str(tmp_path / "runs"))

    requested = tmp_path / "runs" / "gripper" / "manual"
    allocated = tmp_path / "runs" / "gripper" / "manual-002"
    requested.mkdir(parents=True)
    allocated.mkdir(parents=True)
    (allocated / "finalize").mkdir()
    (allocated / "finalize" / "result.json").write_text("{}")

    assert stability._result_path(args, "manual") == allocated / "finalize" / "result.json"




def test_stability_result_path_finds_failure_result(tmp_path: Path) -> None:
    from types import SimpleNamespace

    stability = importlib.import_module("lgp.runtime.stability")
    args = SimpleNamespace(domain_name="gripper", run_root=str(tmp_path / "runs"))

    run = tmp_path / "runs" / "gripper" / "manual"
    (run / "failure").mkdir(parents=True)
    (run / "failure" / "result.json").write_text("{}")

    assert stability._result_path(args, "manual") == run / "failure" / "result.json"

def test_stability_default_report_path_uses_reserved_directory(tmp_path: Path) -> None:
    from types import SimpleNamespace

    stability = importlib.import_module("lgp.runtime.stability")
    args = SimpleNamespace(domain_name="gripper", run_root=str(tmp_path / "runs"))

    first = stability._default_report_path(args, "batch")
    second = stability._default_report_path(args, "batch")

    assert first == tmp_path / "runs" / "gripper" / "stability_batch" / "report.json"
    assert second == tmp_path / "runs" / "gripper" / "stability_batch-002" / "report.json"
    assert first.parent.is_dir()
    assert second.parent.is_dir()


def test_write_result_reports_effective_run_directory(tmp_path: Path) -> None:
    shared_mod = importlib.import_module("lgp.runtime.shared")
    main = importlib.import_module("lgp.runtime.main")

    cfg = main.parse_args([
        "--domain_name", "gripper",
        "--run_root", str(tmp_path / "runs"),
        "--run_id", "manual",
    ])
    shared = shared_mod.init_shared(cfg)
    shared["done_reason"] = "success"

    result = shared_mod.write_result(shared, None)

    assert result["run_id"] == "manual"
    assert result["output_dir"] == str(tmp_path / "runs" / "gripper" / "manual")
    result_text = shared["paths"].result_json.read_text(encoding="utf-8")
    assert result["output_dir"] in result_text
    assert result_text.endswith("\n")


def test_run_flow_records_tool_error_artifact_dir(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    main = importlib.import_module("lgp.runtime.main")
    mcp = importlib.import_module("lgp.runtime.mcp")

    artifact_dir = tmp_path / "runs" / "gripper" / "manual" / "initialize" / "reformat" / "_mcp_invocations" / "failed"

    class FailingFlow:
        def run(self, shared: dict[str, Any]) -> None:
            shared["current_phase"] = "unit:tool"
            raise mcp.ToolError(["tyr.unit.fail"], 7, "bad stderr", artifact_dir)

    def fake_build_flow(_config: RunConfig) -> FailingFlow:
        return FailingFlow()

    monkeypatch.setattr(main, "build_flow", fake_build_flow)
    cfg = main.parse_args([
        "--domain_name", "gripper",
        "--run_root", str(tmp_path / "runs"),
        "--run_id", "manual",
    ])

    result = main.run_flow(cfg)

    assert result["failure"]["type"] == "ToolError"
    assert result["failure"]["phase"] == "unit:tool"
    assert result["failure"]["artifact_dir"] == str(artifact_dir)
    assert result["failure"]["artifact_dir"] in result["failure"]["message"]

def test_run_identifiers_reject_path_segments(tmp_path: Path) -> None:
    paths_mod = importlib.import_module("lgp.runtime.paths")
    main = importlib.import_module("lgp.runtime.main")

    with pytest.raises(ValueError, match="domain_name"):
        paths_mod.make_paths("../gripper", run_root=tmp_path / "runs", run_id="manual")

    cfg = main.parse_args([
        "--domain_name", "gripper",
        "--run_root", str(tmp_path / "runs"),
        "--run_id", "../escape",
        "--agent-dry-run-dir", str(tmp_path),
    ])
    with pytest.raises(ValueError, match="run_id"):
        cfg.validate()

    assert not (tmp_path / "escape").exists()


def test_parse_args_accepts_all_sol_reasoning_efforts() -> None:
    main = importlib.import_module("lgp.runtime.main")
    for effort in CODEX_REASONING_EFFORTS:
        config = main.parse_args([
            "--domain_name", "gripper",
            "--backend", "codex",
            "--reasoning_effort", effort,
        ])
        assert config.reasoning_effort == effort
