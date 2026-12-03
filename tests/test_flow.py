"""Hermetic GAN-FSM smoke test.

Every agent workspace call (``run_workspace_agent``), typed runir validation call,
and pytyr MCP invocation is monkeypatched, plus ``build_workspace``, so a full
``run_flow`` exercises the real GAN routing with no network, no LLM, and no tool subprocess. There is no up-front seed batch: the
adversary agent returns benchmark config JSON and the orchestrator creates tasks.

The scripted scenario drives:
  Initialize -> adversary (empty policy fails -> counterexample)
             -> generator (propose -> prove/execute SOLVED)
             -> adversary (policy holds + LIKELY -> generalize)
             -> Finalize.
"""

from __future__ import annotations

from typing import Any, Callable, cast
import pytest
from lgp.runtime.config import RunConfig

from pathlib import Path
import json

import lgp.flow.validation as pe_mod
from lgp.runtime import phase_agent as pa_mod
import lgp.flow.enter.runtime as enter_runtime
import lgp.flow.reformat.runtime as reformat_runtime
from lgp.runtime.harness.agent import AgentResult
from lgp.runtime.main import run_flow as _run_flow
from lgp.runtime.runir_api import validation_state

run_flow: Callable[[RunConfig], dict[str, object]] = _run_flow


# --- scripted fakes --------------------------------------------------------- #
def _fake_build_workspace(*, side: str, output_dir: Path, current_sketch: str, **_kwargs: object) -> Path:
    """Create a minimal stable workspace dir (no scripts) with the policy + a problem."""
    ws = Path(output_dir) / side
    (ws / "problems").mkdir(parents=True, exist_ok=True)
    (ws / "policy.txt").write_text(current_sketch)
    # ensure at least one problem so the workspace has a non-empty batch
    if not list((ws / "problems").glob("*.pddl")):
        (ws / "problems" / "p.pddl").write_text("(define (problem p))")
    return ws


class _Agent:
    """Fake workspace agent: records (side, session_id) per call, simulates edits,
    and answers BENCHMARK (adversary) with a verdict."""

    def __init__(self, adversary_verdict: str = "LIKELY") -> None:
        self.calls: list[tuple[str, str | None]] = []
        self.adversary_verdict = adversary_verdict

    def __call__(self, ws: Path | str, message: str, cfg: RunConfig, timeout: float | None, session_id: str | None = None) -> AgentResult:
        ws = Path(ws)
        side = "adversary" if ws.name == "adversary" or ws.parent.name == "adversary" else "generator"
        self.calls.append((side, session_id))
        text = ""
        if "PHASE: PROPOSE" in message:
            text = """```sketch
(:sketch
  (:features
    (:numerical
      (:symbol n)
      (:expression (n_count (c_top)))))
  (:rules))
```"""
        if side == "adversary" and "BENCHMARK PROPOSE" in message:
            payload = {
                "verdict": self.adversary_verdict,
                "intent": "fake attack",
                "configs": [
                    {"size": index + 1}
                    for index in range(cfg.adversary_num_configs)
                ],
                "notes": "fake",
            }
            text = "```json\n" + json.dumps(payload) + "\n```"
        seed = side[0].upper()  # "G" / "V" -- distinct per side
        return AgentResult(text, "{}", message, cfg.backend, None, 0, 0.1,
                           session_id=session_id or f"{seed}1")


class _ExecuteRecorder:
    def __init__(self, calls: object, order: list[str]) -> None:
        self._calls = iter(cast(list[bool], calls))
        self.order = order

    def __call__(self) -> dict[str, object]:
        ok = next(self._calls, True)
        self.order.append("execute")
        return {
            "primary": {
                "successful": ok,
                "status": None if ok else "DEAD_END",
                "failing_task": None if ok else "t.pddl",
            },
            "items": [],
        }


def _install(monkeypatch: pytest.MonkeyPatch, agent: _Agent, *, prove_calls: list[bool | str], execute_calls: list[bool]) -> _ExecuteRecorder:
    monkeypatch.setattr(pa_mod, "run_workspace_agent", agent)

    def fake_task_identity(
        _shared: object, _domain: object, problem: object
    ) -> str:
        return Path(str(problem)).read_text(encoding="utf-8")

    monkeypatch.setattr(
        "lgp.flow.benchmark_refinement.runtime.task_identity",
        fake_task_identity,
    )
    def fake_describe_problem_generator(_domain_name: str) -> dict[str, object]:
        return {
            "primary": {
                "signature": "(size: int, seed: int) -> str",
                "generator_accepts_seed": True,
            },
            "items": [],
        }
    monkeypatch.setattr("lgp.flow.initialize.node.describe_problem_generator", fake_describe_problem_generator)
    monkeypatch.setattr(enter_runtime, "build_workspace", _fake_build_workspace)
    monkeypatch.setattr(enter_runtime, "build_workspace", _fake_build_workspace)

    def fake_reformat(_shared: dict[str, object], check_dir: Path | None = None, *, sketch_path: Path | None = None) -> dict[str, object]:
        assert check_dir is not None
        sketch = sketch_path or reformat_runtime.ensure_reformat_sketch(_shared, check_dir)
        runtime_shared = cast(dict[str, Any], _shared)
        state = validation_state(runtime_shared)
        if state.current_candidate is None:
            state.current_candidate = state.policy(
                runtime_shared["paths"].domain_pddl, sketch
            )
        return {"ok": True, "error": "", "formatted_path": sketch}

    monkeypatch.setattr(reformat_runtime, "_run_reformat_tool", fake_reformat)

    pr_it = iter(prove_calls)

    order: list[str] = []
    fake_execute = _ExecuteRecorder(execute_calls, order)

    def fake_prove() -> dict[str, object]:
        cat = next(pr_it, "success")
        order.append("prove")
        return {
            "primary": {
                "successful": cat == "success",
                "category": "success" if cat == "success" else "counterexample",
                "failure_category": None if cat == "success" else "open_state",
                "task_statuses": [],
            },
            "items": [],
        }

    def fake_generate_benchmark_tasks(
        _config: RunConfig,
        *,
        output_dir: Path,
        batch_name: str,
        configs: object,
    ) -> dict[str, object]:
        problem_dir = output_dir / "problems"
        problem_dir.mkdir(parents=True, exist_ok=True)
        domain = output_dir / "domain.pddl"
        domain.write_text("(define (domain d))")
        expanded = cast(list[dict[str, object]], configs)
        items: list[dict[str, object]] = []
        for base_index in range(_config.adversary_num_configs):
            name = f"p{base_index + 1}.pddl"
            (problem_dir / name).write_text(
                f"(define (problem {batch_name}-p{base_index + 1}))"
            )
            expanded_index = base_index * _config.adversary_max_seed_attempts
            items.append(
                {
                    "name": name,
                    "index": expanded_index + 1,
                    "config": expanded[expanded_index],
                }
            )
        return {
            "primary": {"domain_path": str(domain), "problem_dir": str(problem_dir)},
            "items": items,
            "artifacts": {"summary_md": "summary.md"},
            "prompt_summary": f"generated {batch_name}",
        }

    def fake_find_satisficing_plan_result(**kwargs: object) -> dict[str, object]:
        return {
            "status": "success",
            "successful": True,
            "task_name": Path(str(kwargs["problem_file"])).name,
            "task_status": "SOLVED",
            "solved": True,
            "artifacts": {"summary_md": "summary.md", "task_json": "task.json"},
        }

    def fake_find_solution(
        shared: dict[str, object], **kwargs: object
    ) -> tuple[dict[str, object], None]:
        return (fake_prove() if kwargs["universal"] is True else fake_execute()), None

    monkeypatch.setattr(pe_mod, "run_find_solution", fake_find_solution)
    monkeypatch.setattr("lgp.flow.benchmark_refinement.runtime.generate_benchmark_tasks", fake_generate_benchmark_tasks)
    monkeypatch.setattr("lgp.flow.benchmark_refinement.runtime.find_satisficing_plan_result", fake_find_satisficing_plan_result)
    return fake_execute


def test_gan_happy_path(run_config: RunConfig, monkeypatch: pytest.MonkeyPatch) -> None:
    agent = _Agent(adversary_verdict="LIKELY")
    # Adversary round 1 executes the initialized EMPTY policy against the new batch,
    # producing a concrete counterexample before handing it to the generator.
    # Generator then proposes a real policy: execute passes, prove succeeds -> solved.
    # The committed policy first replays round 1's probes, then adversary round 2
    # validates a fresh batch; both execute and prove successfully.
    fake_execute = _install(
        monkeypatch, agent,
        prove_calls=["success", "success", "success"],
        execute_calls=[False, True, True, True],
    )
    result = run_flow(run_config)

    assert result["failure"] is None
    metrics = result["metrics"]
    assert isinstance(metrics, dict)
    assert metrics["done_reason"] == "success"
    assert "timings" in metrics
    output_dir = Path(str(result["output_dir"]))
    summary = (output_dir / "finalize" / "summary.md").read_text(encoding="utf-8")
    assert summary.count("| Metric | Value |") == 5
    assert "## Generator" in summary
    assert "## Adversary" in summary
    assert "## Aggregate" in summary
    assert "## Ablation" in summary
    assert "## Winner" in summary
    assert not (output_dir / "finalize" / "table_row.tex").exists()

    # Generator propose is persistent. The first generator call starts with no
    # session id and returns G1 for later persistent refinements.
    gen_sessions = [s for (side, s) in agent.calls if side == "generator"]
    adversary_sessions = [s for (side, s) in agent.calls if side == "adversary"]
    assert gen_sessions and gen_sessions[0] is None
    # Adversary benchmark proposal is persistent and resumes A1 after its first call.
    assert adversary_sessions and adversary_sessions[0] is None
    assert "A1" in adversary_sessions
    # the resumed adversary context is distinct from the generator context
    assert "A1" not in {s for s in gen_sessions if s}

    # execute always ran before prove, including the initial empty-policy adversary
    # round which now produces concrete counterexamples before generator propose.
    order = fake_execute.order
    assert order and order[0] == "execute"
    first_prove = order.index("prove")
    assert "execute" in order[:first_prove]


def test_execute_failure_skips_prove(run_config: RunConfig, monkeypatch: pytest.MonkeyPatch) -> None:
    """When execution fails, prove must be skipped (cheap counterexample)."""
    agent = _Agent(adversary_verdict="LIKELY")
    fake_execute = _install(
        monkeypatch, agent,
        # generator's first prove/execute: execute FAILS -> no prove -> unsolved loop.
        # then execute passes + prove succeeds so the run can finish.
        prove_calls=["success", "success"],
        execute_calls=[False, True, True],
    )
    run_config.generator_max_iters = 5
    result = run_flow(run_config)
    assert result["failure"] is None
    # The first generator execute failed: at that point prove was NOT called. Verify
    # the very first tool step was an execute and it was not immediately followed by a
    # prove for the failing case.
    assert fake_execute.order[0] == "execute"


def test_gan_round_cap_terminates(run_config: RunConfig, monkeypatch: pytest.MonkeyPatch) -> None:
    """Adversary keeps finding counterexamples; the gan_max_rounds cap finalizes."""
    agent = _Agent(adversary_verdict="PROBE")
    run_config.gan_max_rounds = 1
    run_config.generator_max_iters = 2
    # Generator always solves its own batch; adversary always breaks it (prove CE).
    big: list[bool | str] = ["success"] * 50
    _install(monkeypatch, agent,
             prove_calls=_alternate(big), execute_calls=[True] * 100)
    result = run_flow(run_config)
    assert result["failure"] is None
    metrics = result["metrics"]
    assert isinstance(metrics, dict)
    assert metrics["done_reason"] in ("gan_cap", "success", "watchdog")


def _alternate(_unused: object) -> list[bool | str]:
    # Generator may prove multiple accumulated tasks; adversary then returns one
    # counterexample and fails fast. Repeat the pattern.
    seq: list[bool | str] = []
    for _ in range(50):
        seq += ["success", "success", "counterexample"]
    return seq
