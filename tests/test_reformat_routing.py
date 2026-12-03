from __future__ import annotations

from typing import Any, cast
import pytest

from pathlib import Path



def _seed_candidate(shared: dict[str, Any], key: str) -> Path:
    path = shared["paths"].output_dir / "candidate.txt"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("broken", encoding="utf-8")
    shared[key] = str(path)
    shared["generator"].setdefault("ws", shared["paths"].workspace_dir("generator"))
    shared["adversary"].setdefault("ws", shared["paths"].workspace_dir("adversary"))
    shared["generator"]["ws"].mkdir(parents=True, exist_ok=True)
    shared["adversary"]["ws"].mkdir(parents=True, exist_ok=True)
    return path


def test_syntax_repair_prompt_includes_parenthesis_diagnostics(shared: dict[str, Any]) -> None:
    from lgp.flow.reformat.repair import build_syntax_repair_prompt

    candidate = _seed_candidate(shared, "current_sketch_path")
    candidate.write_text(
        "(:sketch\n"
        "  (:features\n"
        "    (:numerical\n"
        "      (:symbol n)\n"
        "      (:expression (n_count c_top)))\n"
        "  (:rules))\n",
        encoding="utf-8",
    )

    prompt = build_syntax_repair_prompt(shared, "candidate.txt:7:11 parse failed")

    assert "## Parenthesis Diagnostics" in prompt
    assert "open_parens_minus_close_parens: 1" in prompt
    assert "unmatched_open_parens: 1" in prompt
    assert "last_unmatched_open_parens:" in prompt
    assert "line 1, column 1: (:sketch" in prompt
    assert "Check parenthesis balance explicitly" in prompt
    assert "Return the complete repaired policy as one fenced ```policy block" in prompt
    assert "Do not edit" in prompt
    assert "## Policy Syntax And Semantics" in prompt
    assert "## Feature Syntax And Semantics" in prompt
    assert "\\title{Runir's General Policies Syntax and Semantics}" in prompt
    assert "\\title{Runir's Description Logic Feature Syntax and Semantics}" in prompt


def test_syntax_repair_writes_returned_policy_block_not_agent_file_edit(shared: dict[str, Any], monkeypatch: pytest.MonkeyPatch) -> None:
    import lgp.flow.reformat.repair as repair_mod
    from lgp.runtime.harness.agent import AgentResult

    candidate = _seed_candidate(shared, "current_sketch_path")
    candidate.write_text("(:sketch broken)\n", encoding="utf-8")
    returned = "(:sketch (:features) (:rules))"
    shared["config"].agent_session = False
    shared["generator"]["session_id"] = "old-session"
    seen_sessions: list[str | None] = []

    def fake_agent(workspace: Any, _prompt: Any, _config: Any, timeout: Any = None, session_id: Any = None):
        seen_sessions.append(session_id)
        scratch = Path(workspace) / "policy.scratch.txt"
        scratch.write_text("agent-side edit that should be ignored\n", encoding="utf-8")
        return AgentResult(
            text=f"```policy\n{returned}\n```",
            raw="raw",
            prompt="prompt",
            backend="codex",
            model=None,
            returncode=0,
            duration_s=0.0,
            session_id=session_id or "sid",
        )

    monkeypatch.setattr(repair_mod, "run_workspace_agent", fake_agent)

    result = repair_mod.run_syntax_repair(shared, "candidate.txt:1:9 parse failed", 1)

    assert result["ok"] is True
    assert "scratch_path" in result
    scratch = Path(str(result["scratch_path"]))
    assert scratch.read_text(encoding="utf-8") == returned + "\n"
    assert "attempt_dir" in result
    assert Path(str(result["attempt_dir"])).joinpath("policy.diff").is_file()
    assert seen_sessions == [None]
    assert "session_id" not in shared["generator"]


def test_generator_reformat_parse_error_routes_to_repair(shared: dict[str, Any], monkeypatch: pytest.MonkeyPatch) -> None:
    import lgp.flow.reformat.runtime as reformat_runtime
    from lgp.flow.reformat.node import GeneratorReformatNode

    _seed_candidate(shared, "current_sketch_path")
    shared["config"].syntax_repair_max_attempts = 0

    def fail(*_args: Any, **_kwargs: Any):
        return {"ok": False, "error": "parse failed near token"}

    monkeypatch.setattr(reformat_runtime, "_run_reformat_tool", fail)
    node = GeneratorReformatNode()
    prep = node.prep(shared)
    result = node.exec(prep)

    assert node.post(shared, prep, result) == "parse_error"
    assert shared["syntax_error"] == "parse failed near token"
    assert "parse failed" in shared["generator"]["last_ce_traces"]
    assert "active_reformat_sketch_path" not in shared


def test_generator_reformat_parse_error_replaces_previous_evidence(shared: dict[str, Any], monkeypatch: pytest.MonkeyPatch) -> None:
    import lgp.flow.reformat.runtime as reformat_runtime
    from lgp.flow.reformat.node import GeneratorReformatNode

    _seed_candidate(shared, "current_sketch_path")
    shared["config"].syntax_repair_max_attempts = 0
    shared["generator"]["last_ce_traces"] = "old parse error"

    def fail(*_args: Any, **_kwargs: Any):
        return {"ok": False, "error": "new parse error"}

    monkeypatch.setattr(reformat_runtime, "_run_reformat_tool", fail)
    node = GeneratorReformatNode()
    prep = node.prep(shared)
    result = node.exec(prep)

    assert node.post(shared, prep, result) == "parse_error"
    assert shared["generator"]["last_ce_traces"] == "new parse error"


def test_adversary_reformat_parse_error_sets_syntax_error(shared: dict[str, Any], monkeypatch: pytest.MonkeyPatch) -> None:
    import lgp.flow.reformat.runtime as reformat_runtime
    from lgp.flow.reformat.node import AdversaryReformatNode

    _seed_candidate(shared, "current_sketch_path")
    shared["config"].syntax_repair_max_attempts = 0

    def fail(*_args: Any, **_kwargs: Any):
        return {"ok": False, "error": "parse failed near token"}

    monkeypatch.setattr(reformat_runtime, "_run_reformat_tool", fail)
    node = AdversaryReformatNode()
    prep = node.prep(shared)
    result = node.exec(prep)

    assert node.post(shared, prep, result) == "parse_error"
    assert shared["syntax_error"] == "parse failed near token"
    assert shared.get("last_counterexample") is None
    assert "active_reformat_sketch_path" not in shared


def test_generator_reformat_tool_error_routes_failed(shared: dict[str, Any], monkeypatch: pytest.MonkeyPatch) -> None:
    import lgp.flow.reformat.runtime as reformat_runtime
    from lgp.flow.reformat.node import GeneratorReformatNode

    _seed_candidate(shared, "current_sketch_path")
    shared["config"].syntax_repair_max_attempts = 2

    def fail(*_args: Any, **_kwargs: Any):
        return {"ok": False, "error": "timed out", "tool_error": True}

    monkeypatch.setattr(reformat_runtime, "_run_reformat_tool", fail)
    node = GeneratorReformatNode()
    prep = node.prep(shared)
    result = node.exec(prep)

    assert "tool_error" in result
    assert "tool_error" in result
    assert result["tool_error"] is True
    assert node.post(shared, prep, result) == "failed"
    assert shared["boundary_reason"].startswith("timed out")
    assert shared.get("syntax_error") is None


def test_adversary_reformat_tool_error_routes_failed(shared: dict[str, Any], monkeypatch: pytest.MonkeyPatch) -> None:
    import lgp.flow.reformat.runtime as reformat_runtime
    from lgp.flow.reformat.node import AdversaryReformatNode

    _seed_candidate(shared, "current_sketch_path")
    shared["config"].syntax_repair_max_attempts = 2

    def fail(*_args: Any, **_kwargs: Any):
        return {"ok": False, "error": "invalid JSON result", "tool_error": True}

    monkeypatch.setattr(reformat_runtime, "_run_reformat_tool", fail)
    node = AdversaryReformatNode()
    prep = node.prep(shared)
    result = node.exec(prep)

    assert "tool_error" in result
    assert result["tool_error"] is True
    assert node.post(shared, prep, result) == "failed"
    assert shared["boundary_reason"].startswith("invalid JSON result")
    assert shared.get("last_counterexample") is None


def test_reformat_success_uses_node_local_output(shared: dict[str, Any], monkeypatch: pytest.MonkeyPatch) -> None:
    import lgp.flow.reformat.runtime as reformat_runtime
    from lgp.flow.reformat.node import GeneratorReformatNode

    _seed_candidate(shared, "current_sketch_path")
    calls: list[dict[str, Path | None]] = []

    def ok(_shared: dict[str, Any], check_dir: Path | None = None, *, sketch_path: Path | None = None):
        assert check_dir is not None
        sketch = sketch_path or reformat_runtime.ensure_reformat_sketch(_shared, check_dir)
        calls.append({"check_dir": check_dir, "sketch_path": sketch})
        return {"ok": True, "error": "", "formatted_path": sketch}

    monkeypatch.setattr(reformat_runtime, "_run_reformat_tool", ok)
    node = GeneratorReformatNode()
    prep = node.prep(shared)
    result = node.exec(prep)

    assert node.post(shared, prep, result) == "ok"
    assert calls
    assert str(calls[0]["check_dir"]).endswith("generator/cycle_001/refinement_001/reformat/checks/check_001")
    check_dir = calls[0]["check_dir"]
    assert check_dir is not None
    assert check_dir.is_relative_to(shared["paths"].output_dir)
    assert str(calls[0]["sketch_path"]).endswith("generator/cycle_001/refinement_001/reformat/policy.end.txt")
    assert Path(str(shared["current_sketch_path"])).as_posix().endswith("generator/cycle_001/refinement_001/reformat/policy.end.txt")


def test_adversary_reformat_uses_empty_policy_fallback(shared: dict[str, Any], monkeypatch: pytest.MonkeyPatch) -> None:
    import lgp.flow.reformat.runtime as reformat_runtime
    from lgp.flow.reformat.node import AdversaryReformatNode

    empty = _seed_candidate(shared, "empty_sketch_path")
    shared["current_sketch_path"] = None
    calls: list[dict[str, Path | None]] = []

    def ok(_shared: dict[str, Any], check_dir: Path | None = None, *, sketch_path: Path | None = None):
        assert check_dir is not None
        sketch = sketch_path or reformat_runtime.ensure_reformat_sketch(_shared, check_dir)
        calls.append({"check_dir": check_dir, "sketch_path": sketch})
        return {"ok": True, "error": "", "formatted_path": sketch}

    monkeypatch.setattr(reformat_runtime, "_run_reformat_tool", ok)
    node = AdversaryReformatNode()
    prep = node.prep(shared)
    result = node.exec(prep)

    assert node.post(shared, prep, result) == "ok"
    assert calls
    assert str(calls[0]["sketch_path"]) != str(empty)
    assert str(calls[0]["sketch_path"]).endswith("adversary/cycle_001/refinement_001/reformat/policy.end.txt")
    first_sketch_path = calls[0]["sketch_path"]
    assert first_sketch_path is not None
    assert first_sketch_path.read_text(encoding="utf-8").strip() == empty.read_text(encoding="utf-8").strip()
    assert str(calls[0]["check_dir"]).endswith("adversary/cycle_001/refinement_001/reformat/checks/check_001")
    check_dir = calls[0]["check_dir"]
    assert check_dir is not None
    assert check_dir.is_relative_to(shared["paths"].output_dir)
    assert Path(str(shared["current_sketch_path"])).as_posix().endswith("adversary/cycle_001/refinement_001/reformat/policy.end.txt")




def test_generator_reformat_rejects_invalid_syntax_repair_scratch(shared: dict[str, Any], monkeypatch: pytest.MonkeyPatch) -> None:
    import lgp.flow.reformat.runtime as reformat_runtime
    from lgp.flow.reformat.node import GeneratorReformatNode

    _seed_candidate(shared, "current_sketch_path")
    shared["config"].syntax_repair_max_attempts = 1

    def repair(_shared: dict[str, Any], _error: object, attempt: int, **_kwargs: object) -> dict[str, object]:
        scratch_path = Path(str(shared["active_reformat_sketch_path"])).with_name("policy.scratch.txt")
        scratch_path.write_text("(:sketch (:features (:numerical)) (:rules))\n", encoding="utf-8")
        return {"ok": True, "text": scratch_path.read_text(encoding="utf-8"), "error": "", "attempt": attempt, "scratch_path": scratch_path}

    monkeypatch.setattr(reformat_runtime, "run_syntax_repair", repair)

    node = GeneratorReformatNode()
    prep = node.prep(shared)
    result = node.exec(prep)

    assert result["ok"] is False
    assert result.get("repaired") is False
    assert node.post(shared, prep, result) == "parse_error"
    assert Path(str(shared["current_sketch_path"])).name == "candidate.txt"

def test_generator_reformat_repairs_syntax_before_routing(shared: dict[str, Any], monkeypatch: pytest.MonkeyPatch) -> None:
    import lgp.flow.reformat.runtime as reformat_runtime
    from lgp.flow.reformat.node import GeneratorReformatNode

    _seed_candidate(shared, "current_sketch_path")
    shared["config"].syntax_repair_max_attempts = 2
    valid = "(:sketch)\n"
    calls: list[str] = []

    def reformat(_shared: dict[str, Any], check_dir: Path | None = None, *, sketch_path: Path | None = None):
        assert check_dir is not None
        sketch = sketch_path or reformat_runtime.ensure_reformat_sketch(_shared, check_dir)
        calls.append("reformat")
        if len(calls) == 1:
            return {"ok": False, "error": "candidate.txt:1:3 parse failed"}
        return {"ok": True, "error": "", "formatted_path": sketch}

    def repair(_shared: Any, error: Any, attempt: Any, **_kwargs: Any):
        assert "parse failed" in error
        assert attempt == 1
        scratch_path = Path(str(shared["active_reformat_sketch_path"]))
        scratch_path.write_text(valid, encoding="utf-8")
        return {"ok": True, "text": valid, "error": "", "attempt": attempt, "scratch_path": scratch_path.as_posix()}

    monkeypatch.setattr(reformat_runtime, "_run_reformat_tool", reformat)
    monkeypatch.setattr(reformat_runtime, "run_syntax_repair", repair)

    node = GeneratorReformatNode()
    prep = node.prep(shared)
    result = node.exec(prep)

    assert result["ok"] is True
    assert "repaired" in result
    assert result["repaired"] is True
    assert "repair_attempts" in result
    assert result["repair_attempts"] == 1
    assert node.post(shared, prep, result) == "ok"
    assert shared["syntax_error"] is None
    assert Path(str(shared["current_sketch_path"])).name == "policy.repaired.txt"
    assert "repaired_path" in result
    assert Path(str(result["repaired_path"])).name == "policy.repaired.txt"
    assert shared["current_sketch_text"] == valid
    generator_ws = cast(Path, shared["generator"]["ws"])
    assert (generator_ws / "policy.txt").read_text(encoding="utf-8") == valid
    assert len(calls) == 2


def test_generator_reformat_exhausts_syntax_repair_cap(shared: dict[str, Any], monkeypatch: pytest.MonkeyPatch) -> None:
    import lgp.flow.reformat.runtime as reformat_runtime
    from lgp.flow.reformat.node import GeneratorReformatNode

    _seed_candidate(shared, "current_sketch_path")
    shared["config"].syntax_repair_max_attempts = 2
    errors = iter([
        "candidate.txt:1:3 original parse failed",
        "policy.repaired.txt:1:4 still broken",
        "policy.repaired.txt:1:5 still broken again",
    ])
    repairs: list[int] = []

    def reformat(_shared: dict[str, Any], check_dir: Path | None = None, *, sketch_path: Path | None = None):
        assert check_dir is not None
        reformat_runtime.ensure_reformat_sketch(_shared, check_dir)
        return {"ok": False, "error": next(errors)}

    def repair(_shared: Any, _error: Any, attempt: Any, **_kwargs: Any):
        repairs.append(attempt)
        text = f"(:sketch ; repaired {attempt})\n"
        scratch_path = Path(str(shared["active_reformat_sketch_path"]))
        scratch_path.write_text(text, encoding="utf-8")
        return {"ok": True, "text": text, "error": "", "attempt": attempt, "scratch_path": scratch_path.as_posix()}

    monkeypatch.setattr(reformat_runtime, "_run_reformat_tool", reformat)
    monkeypatch.setattr(reformat_runtime, "run_syntax_repair", repair)

    node = GeneratorReformatNode()
    prep = node.prep(shared)
    result = node.exec(prep)

    assert result == {
        "ok": False,
        "error": "policy.repaired.txt:1:5 still broken again",
        "repaired": False,
        "repair_attempts": 2,
    }
    assert repairs == [1, 2]
    assert node.post(shared, prep, result) == "parse_error"
    assert shared["syntax_error"] == "policy.repaired.txt:1:5 still broken again"
    assert shared["generator"]["last_ce_traces"] == "policy.repaired.txt:1:5 still broken again"
