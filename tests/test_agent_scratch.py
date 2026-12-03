from __future__ import annotations

from typing import Any, cast
from lgp.runtime.config import RunConfig

import os

import pytest
from pathlib import Path
from types import SimpleNamespace

from lgp.flow.initialize.node import InitializeNode
from lgp.runtime.harness import agent as agent_mod
from lgp.runtime import phase_agent as phase_agent_mod
from lgp.runtime.shared import enter_phase


def test_codex_text_agent_uses_external_scratch(monkeypatch: pytest.MonkeyPatch, run_config: RunConfig) -> None:
    run_config.backend = "codex"
    seen: list[Path] = []
    seen_cwd: list[Path] = []

    def fake_assemble_prompt(*_args: Any, **_kwargs: Any) -> str:
        return "prompt"

    monkeypatch.setattr(agent_mod, "assemble_prompt", fake_assemble_prompt)

    def fake_run(cmd: Any, **kwargs: Any):
        out = Path(cmd[cmd.index("-o") + 1])
        seen.append(out)
        seen_cwd.append(Path(kwargs["cwd"]))
        out.write_text("answer", encoding="utf-8")
        return SimpleNamespace(returncode=0, stdout='{"thread_id":"s"}\n', stderr="")

    monkeypatch.setattr(agent_mod.subprocess, "run", fake_run)

    result = agent_mod.run_agent("probe", {}, "contract", run_config)

    assert run_config.run_root is not None
    run_output = Path(run_config.run_root) / "gripper" / "t"
    assert result.text == "answer"
    assert seen_cwd and run_output not in seen_cwd[0].parents
    assert seen and run_output not in seen[0].parents
    assert seen[0].parent == seen_cwd[0]
    assert not seen[0].exists()


def test_codex_workspace_agent_uses_external_scratch(monkeypatch: pytest.MonkeyPatch, run_config: RunConfig, tmp_path: Path) -> None:
    run_config.backend = "codex"
    monkeypatch.setenv("PYTYR_MCP_ROLE", "all")
    workspace = tmp_path / "run" / "generator"
    workspace.mkdir(parents=True)
    seen: list[Path] = []
    envs: list[dict[str, str]] = []

    def fake_run(cmd: Any, **kwargs: Any):
        out = Path(cmd[cmd.index("-o") + 1])
        seen.append(out)
        envs.append(kwargs["env"])
        out.write_text("workspace answer", encoding="utf-8")
        return SimpleNamespace(returncode=0, stdout='{"thread_id":"s"}\n', stderr="")

    monkeypatch.setattr(agent_mod.subprocess, "run", fake_run)

    result = agent_mod.run_workspace_agent(workspace, "prompt", run_config, timeout=1.0)

    assert result.text == "workspace answer"
    assert seen and workspace not in seen[0].parents
    assert "agent_scratch" in seen[0].parts
    assert not (workspace / "agent_tmp").exists()
    assert not seen[0].exists()
    path_prefix = envs[0]["PATH"].split(os.pathsep)[:1]
    assert path_prefix[0].endswith(".venv/bin")
    assert envs[0]["PYTYR_MCP_ROLE"] == "planning"
    assert "PYTYR_MCP_BENCHMARK_ROOT" not in envs[0]


def test_codex_workspace_agent_passes_absolute_workspace_to_codex(monkeypatch: pytest.MonkeyPatch, run_config: RunConfig, tmp_path: Path) -> None:
    run_config.backend = "codex"
    run_config.reasoning_effort = "low"
    monkeypatch.chdir(tmp_path)
    workspace = Path("run") / "generator"
    workspace.mkdir(parents=True)
    seen_cmd: list[list[str]] = []
    seen_cwd: list[Path] = []

    def fake_run(cmd: Any, **kwargs: Any):
        seen_cmd.append(cmd)
        seen_cwd.append(Path(kwargs["cwd"]))
        Path(cmd[cmd.index("-o") + 1]).write_text("workspace answer", encoding="utf-8")
        return SimpleNamespace(returncode=0, stdout='{"thread_id":"s"}\n', stderr="")

    monkeypatch.setattr(agent_mod.subprocess, "run", fake_run)

    result = agent_mod.run_workspace_agent(workspace, "prompt", run_config, timeout=1.0)

    assert result.text == "workspace answer"
    cd_arg = Path(seen_cmd[0][seen_cmd[0].index("-C") + 1])
    assert cd_arg.is_absolute()
    assert cd_arg == tmp_path / "run" / "generator"
    assert seen_cmd[0][-2:] == ["-c", 'model_reasoning_effort="low"']
    assert seen_cwd == [cd_arg]


def test_codex_workspace_agent_failure_raises_and_records_stderr(monkeypatch: pytest.MonkeyPatch, run_config: RunConfig, tmp_path: Path) -> None:
    run_config.backend = "codex"
    workspace = tmp_path / "run" / "generator"
    workspace.mkdir(parents=True)

    def fake_run(cmd: Any, **kwargs: Any):
        return SimpleNamespace(returncode=1, stdout="", stderr="startup failed")

    monkeypatch.setattr(agent_mod.subprocess, "run", fake_run)

    with pytest.raises(agent_mod.AgentError, match="workspace session exited 1"):
        agent_mod.run_workspace_agent(workspace, "prompt", run_config, timeout=1.0)

    session = workspace / "session.jsonl"
    assert session.exists()
    assert "process.stderr" in session.read_text(encoding="utf-8")
    assert "startup failed" in session.read_text(encoding="utf-8")


def test_phase_agent_uses_workspace_current_markers(monkeypatch: pytest.MonkeyPatch, shared: dict[str, Any], tmp_path: Path) -> None:
    ws = tmp_path / "generator" / "workspace"
    ws.mkdir(parents=True)
    shared["generator"] = {"ws": ws, "preamble": "seed"}
    enter_phase(shared, "generator:propose")

    def fake_agent(*_args: Any, **_kwargs: Any):
        assert (ws / ".current_cycle").read_text(encoding="utf-8") == "cycle_001\n"
        assert (ws / ".current_refinement").read_text(encoding="utf-8") == "refinement_001\n"
        assert (ws / ".current_node").read_text(encoding="utf-8") == "propose\n"
        raise agent_mod.AgentError("agent failed")

    monkeypatch.setattr(phase_agent_mod, "run_workspace_agent", fake_agent)

    with pytest.raises(agent_mod.AgentError, match="agent failed"):
        phase_agent_mod.run_phase_agent(shared, "generator", "propose", "body")


def test_initialize_scratch_stays_under_output_dir(monkeypatch: pytest.MonkeyPatch, shared: dict[str, Any]) -> None:
    def fake_describe_problem_generator(_domain_name: str) -> dict[str, object]:
        return {"primary": {"signature": "(num_couples: int, num_cars: int, num_places: int) -> str"}, "items": []}

    monkeypatch.setattr("lgp.flow.initialize.node.describe_problem_generator", fake_describe_problem_generator)

    empty_path, text = InitializeNode().exec(shared)

    assert empty_path == shared["paths"].initialize_dir / "empty_policy.formatted.txt"
    assert text.startswith("(:sketch")
    assert "(:features" in text and "(:rules" in text
    assert empty_path.read_text(encoding="utf-8") == text + "\n"
    assert not (shared["paths"].output_dir / "initialize_tmp").exists()
    assert shared["generator_signature"].startswith("make_problem(num_couples")


def test_phase_agent_transient_call_does_not_overwrite_persistent_session(monkeypatch: pytest.MonkeyPatch, shared: dict[str, Any], tmp_path: Path) -> None:
    from lgp.runtime.harness.agent import AgentResult

    ws = tmp_path / "workspace"
    ws.mkdir()
    (ws / "domain.pddl").write_text("(define (domain d))", encoding="utf-8")
    shared["generator"].update({
        "ws": ws,
        "preamble": "PREAMBLE",
        "seeded": True,
        "session_id": "persistent-session",
    })
    seen_sessions: list[str | None] = []
    seen_messages: list[str] = []

    def fake_agent(_ws: Any, _message: str, _cfg: Any, timeout: float | None = None, session_id: str | None = None) -> AgentResult:
        seen_sessions.append(session_id)
        seen_messages.append(_message)
        return AgentResult(
            text="syntax repair report",
            raw="raw",
            prompt=_message,
            backend="test",
            model=None,
            returncode=0,
            duration_s=0.0,
            session_id="transient-session",
        )

    monkeypatch.setattr(phase_agent_mod, "run_workspace_agent", fake_agent)

    result = phase_agent_mod.run_phase_agent(
        shared, "generator", "syntax_repair", "body", persist_session=False
    )

    assert result is shared["generator"]["last_result"]
    assert seen_sessions == [None]
    assert "PREAMBLE" not in seen_messages[0]
    assert "body" in seen_messages[0]
    assert shared["generator"]["session_id"] == "persistent-session"



def test_phase_agent_no_session_never_resumes_or_persists(
    monkeypatch: pytest.MonkeyPatch,
    shared: dict[str, Any],
    tmp_path: Path,
) -> None:
    from lgp.runtime.harness.agent import AgentResult

    ws = tmp_path / "workspace"
    ws.mkdir()
    (ws / "domain.pddl").write_text("(define (domain d))", encoding="utf-8")
    shared["config"].agent_session = False
    shared["generator"].update({
        "ws": ws,
        "preamble": "PREAMBLE",
        "seeded": True,
        "session_id": "old-session",
    })
    seen_sessions: list[str | None] = []
    seen_messages: list[str] = []

    def fake_agent(
        _workspace: Path,
        message: str,
        _config: Any,
        timeout: float | None = None,
        session_id: str | None = None,
    ) -> AgentResult:
        del timeout
        seen_sessions.append(session_id)
        seen_messages.append(message)
        return AgentResult(
            "answer", "raw", message, "test", None, 0, 0.0,
            session_id="new-session",
        )

    monkeypatch.setattr(phase_agent_mod, "run_workspace_agent", fake_agent)

    phase_agent_mod.run_phase_agent(shared, "generator", "propose", "first")
    phase_agent_mod.run_phase_agent(shared, "generator", "propose", "second")

    assert seen_sessions == [None, None]
    assert all("PREAMBLE" in message for message in seen_messages)
    assert "session_id" not in shared["generator"]
    assert "seeded" not in shared["generator"]

def test_initial_generator_proposal_uses_absolute_populated_workspace(
    monkeypatch: pytest.MonkeyPatch,
    shared: dict[str, Any],
    tmp_path: Path,
) -> None:
    from lgp.flow.propose.prompts import build_proposal_prompt
    from lgp.runtime.harness.agent import AgentResult
    from lgp.runtime.workspace import build_workspace

    monkeypatch.chdir(tmp_path)
    source_domain = Path("inputs/domain.pddl")
    source_problem = Path("inputs/problems/p01.pddl")
    source_problem.parent.mkdir(parents=True)
    source_domain.write_text("(define (domain d))", encoding="utf-8")
    source_problem.write_text("(define (problem p01))", encoding="utf-8")
    ws = build_workspace(
        side="generator",
        output_dir=Path("relative-output"),
        python="python",
        domain_pddl=source_domain,
        problem_dir=source_problem.parent,
        problem_names=[source_problem.name],
        current_sketch="(:sketch (:features) (:rules))",
        domain_name="d",
        trial_state_budget=100,
    )
    domain = ws / "domain.pddl"
    policy = ws / "policy.txt"
    problem = ws / "problems" / source_problem.name
    shared["generator"].update({
        "ws": ws,
        "preamble": "PREAMBLE",
        "seeded": True,
        "session_id": "old-session",
    })
    seen_sessions: list[str | None] = []
    seen_workspaces: list[Path] = []
    seen_messages: list[str] = []

    def fake_agent(
        workspace: Path,
        message: str,
        _cfg: Any,
        timeout: float | None = None,
        session_id: str | None = None,
    ) -> AgentResult:
        seen_workspaces.append(workspace)
        seen_messages.append(message)
        seen_sessions.append(session_id)
        return AgentResult(
            text="```sketch\n(:sketch (:features) (:rules))\n```",
            raw="raw",
            prompt=message,
            backend="test",
            model=None,
            returncode=0,
            duration_s=0.0,
            session_id="new-session",
        )

    monkeypatch.setattr(phase_agent_mod, "run_workspace_agent", fake_agent)

    result = phase_agent_mod.run_phase_agent(
        shared,
        "generator",
        "propose",
        build_proposal_prompt(cast(Any, shared)),
        persist_session=True,
    )

    assert result is shared["generator"]["last_result"]
    assert ws.is_absolute()
    assert all(path.is_file() for path in (domain, policy, problem))
    assert seen_workspaces == [ws]
    assert seen_sessions == ["old-session"]
    assert len(seen_messages) == 1
    assert domain.as_posix() in seen_messages[0]
    assert policy.as_posix() in seen_messages[0]
    assert problem.as_posix() in seen_messages[0]
    assert "first non-empty policy" in seen_messages[0]
    assert shared["generator"]["session_id"] == "new-session"
