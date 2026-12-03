"""Tests for the GAN node post()/routing decisions, driven by a hand-built shared
store + a stubbed validation verdict. These pin the deterministic routing of the
generator and adversary execute/prove gates and the sub-flow exits.
"""

from __future__ import annotations

from itertools import product
from typing import Any, Callable, cast
import pytest

import os
import subprocess
from pathlib import Path
from pyrunir_mcp.keys import Keys as RunirKeys
from pyrunir_mcp import Policy
from pytyr_mcp.keys import Keys as TyrKeys


from lgp.flow import prompts as flow_prompts
from lgp.flow.execute.runtime import (
    post_adversary_execute,
    route_adversary_terminal_verdict,
    route_generator_terminal_verdict,
)
from lgp.flow.propose.runtime import PROPOSE_PHASE, PROPOSE_PHASE_LABEL
from lgp.flow.propose.prompts import build_proposal_prompt
from lgp.flow.propose.runtime import exec_propose, prepare_propose
import lgp.flow.validation as pe
from lgp.flow.validation import ToolResult, Verdict, run_validation
from lgp.runtime.mcp import ToolError
import lgp.flow.benchmark_refinement.runtime as bench_node
from lgp.flow.benchmark_refinement.node import AdversaryBenchmarkCreateNode, AdversaryBenchmarkProposeNode
from lgp.runtime.harness.agent import AgentResult
from lgp.flow.exit.node import AdversaryExitNode
from lgp.flow.prove.node import AdversaryProveNode
from lgp.flow.exit.node import GeneratorExitNode
from lgp.flow.prove.node import GeneratorProveNode
from lgp.flow.enter.runtime import post_generator_enter
from lgp.keys import Keys
from lgp.runtime.config import RunConfig
from lgp.runtime.shared import enter_phase
from lgp.runtime.runir_api import validation_state


@pytest.fixture(autouse=True)
def _stub_task_identity(  # pyright: ignore[reportUnusedFunction]
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def identity(_shared: object, _domain: object, problem: object) -> str:
        return Path(str(problem)).read_text(encoding="utf-8")

    monkeypatch.setattr(pe, "task_identity", identity)
    monkeypatch.setattr(bench_node, "task_identity", identity)


def _solved():
    """Policy holds but the proof was INCONCLUSIVE (soft accept) -- verified=False."""
    return Verdict(True, False, "prove", None, "", None, "execution passed; proof inconclusive")


def _solved_verified():
    """Policy holds AND the proof genuinely succeeded."""
    return Verdict(True, False, "prove", None, "", None, "proved", verified=True)


def _ce(cat: Any = "open_state"):
    return Verdict(False, True, "prove", cat, "traces...", None, f"proof counterexample ({cat})")


class TestGeneratorProve:
    def test_no_task_verdict_uses_validation_label(self, shared: dict[str, Any]) -> None:
        shared["generator"] = {}
        verdict = Verdict(
            True, False, "none", None, "", None, "no benchmark to test"
        )

        assert route_generator_terminal_verdict(shared, verdict) == "solved"

        log = shared["paths"].run_log.read_text(encoding="utf-8")
        assert "Generator Validation: Routing" in log
        assert "Generator None" not in log

    def test_solved_routes_solved(self, shared: dict[str, Any], monkeypatch: pytest.MonkeyPatch) -> None:
        shared["generator"] = {}
        n = GeneratorProveNode()
        assert n.post(shared, shared, _solved()) == "solved"

    def test_counterexample_loops_to_strategy(self, shared: dict[str, Any]) -> None:
        shared["generator"] = {}
        n = GeneratorProveNode()
        assert n.post(shared, shared, _ce()) == "unsolved"
        assert shared["generator_iters"] == 0
        assert shared["generator"]["last_ce_traces"] == "traces..."

    def test_execute_iter_cap_routes_failed(self, shared: dict[str, Any]) -> None:
        shared["generator"] = {}
        shared["config"].generator_max_iters = 1
        shared["generator_iters"] = 1
        assert route_generator_terminal_verdict(shared, _ce()) == "failed"
        assert shared["done_reason"] == "generator_cap"

    def test_iter_cap_routes_failed(self, shared: dict[str, Any]) -> None:
        shared["generator"] = {}
        shared["config"].generator_max_iters = 1
        shared["generator_iters"] = 1  # becomes 2 (> 1) after increment
        n = GeneratorProveNode()
        assert n.post(shared, shared, _ce()) == "failed"
        assert shared["done_reason"] == "generator_cap"

    def test_no_progress_escalates_then_fails(self, shared: dict[str, Any]) -> None:
        shared["generator"] = {}
        shared["config"].generator_max_repeat_failures = 1
        shared["config"].generator_max_redesign_escalations = 1
        n = GeneratorProveNode()
        # first trip: escalate (redesign), keep looping
        assert n.post(shared, shared, _ce("open_state")) == "unsolved"
        assert shared["redesign_escalations"] == 1
        # second trip same class: escalation budget spent -> fail at generator boundary
        assert n.post(shared, shared, _ce("open_state")) == "failed"
        assert shared["done_reason"] == "no_progress"


def test_generator_enter_snapshots_inputs_only(shared: dict[str, Any], tmp_path: Path) -> None:
    pool = tmp_path / "pool"
    pool.mkdir()
    (pool / "p.pddl").write_text("(define (problem p))", encoding="utf-8")
    shared["empty_sketch_text"] = "(:sketch (:features) (:rules))"
    shared["current_batch"] = {
        "name": "ce_001",
        "dir": str(pool),
        "solvable": ["p.pddl"],
        "unsolvable": [],
        "status": "solvable",
        "domain_pddl": str(tmp_path / "domain.pddl"),
    }
    Path(str(cast(dict[str, Any], shared["current_batch"])["domain_pddl"])).write_text("(define (domain d))", encoding="utf-8")
    shared["generator"] = {"last_ce_traces": "stale", "counterexample_note": "stale"}
    shared["last_counterexample"] = {
        "traces": "artifact_root=old-root",
        "detail": "empty policy failed",
        "category": "open_state",
    }
    ws = tmp_path / "generator_ws"
    ws.mkdir()

    enter_phase(shared, "generator:enter")
    assert post_generator_enter(shared, ws) == "default"

    enter = shared["paths"].cycle_dir("generator", 1) / "enter"
    assert enter.joinpath("policy.txt").read_text(encoding="utf-8") == "(:sketch (:features) (:rules))\n"
    assert enter.joinpath("problem_pool/problems/p.pddl").is_file()
    assert not shared["paths"].refinement_dir("generator", 1, 0).exists()
    assert shared["generator"]["last_ce_traces"] == "artifact_root=old-root"
    assert "repeat_failure_feedback" not in shared["generator"]
    assert "counterexample_note" not in shared["generator"]
    assert shared["last_counterexample"] is None


class TestGeneratorExit:
    def test_commits_policy_and_advances_round(self, shared: dict[str, Any]) -> None:
        shared["current_sketch_path"] = shared["paths"].sketch_path(1)
        shared["current_sketch_text"] = "(:sketch () ())"
        candidate = cast(Policy, object())
        validation_state(shared).current_candidate = candidate
        shared["gan_round"] = 0
        out = GeneratorExitNode().post(shared, shared, None)
        assert out == "policy"
        assert shared["committed_policy_path"].endswith("policy.end.txt")
        assert validation_state(shared).committed_candidate is candidate
        assert shared["gan_round"] == 1
        assert shared["adversary_round"] == 0




class TestAdversaryBenchmarkPropose:
    def test_requires_exact_configured_batch_size(self) -> None:
        with pytest.raises(ValueError, match=r"exactly 1 config\(s\)"):
            bench_node.validate_benchmark_proposal({
                "configs": [{"n": 1}, {"n": 2}],
            }, batch_size=1)

        proposal = bench_node.validate_benchmark_proposal(
            {"configs": [{"n": 1}, {"n": 2}]}, batch_size=2
        )
        assert proposal["configs"] == [{"n": 1}, {"n": 2}]
    def test_learning_proposal_requires_exact_seedless_configs(self) -> None:
        for num_configs, configs in (
            (1, [{"n": 1}]),
            (2, [{"n": 1}, {"n": 2}]),
        ):
            proposal = bench_node.validate_learning_benchmark_proposal(
                {"configs": configs},
                num_configs=num_configs,
            )
            assert proposal[Keys.CONFIGS] == configs

        with pytest.raises(ValueError, match=r"exactly 1 config\(s\)"):
            bench_node.validate_learning_benchmark_proposal(
                {"configs": [{"n": 1}, {"n": 2}]},
                num_configs=1,
            )
        for seed_key in ("seed", " seed "):
            with pytest.raises(ValueError, match="orchestrator-owned seed"):
                bench_node.validate_learning_benchmark_proposal(
                    {"configs": [{"n": 1, seed_key: 7}]},
                    num_configs=1,
                )

    def test_seed_windows_are_disjoint_across_proposals(
        self,
        shared: dict[str, Any],
    ) -> None:
        shared[Keys.GENERATOR_ACCEPTS_SEED] = True
        shared["config"].adversary_max_seed_attempts = 3

        configs, base_indices, windows = bench_node.expand_probe_configs(
            shared,
            [{"n": 1}, {"n": 2}],
        )

        assert configs == [
            {"n": 1, "seed": 0},
            {"n": 1, "seed": 1},
            {"n": 1, "seed": 2},
            {"n": 2, "seed": 3},
            {"n": 2, "seed": 4},
            {"n": 2, "seed": 5},
        ]
        assert base_indices == [0, 0, 0, 1, 1, 1]
        assert [
            (window[Keys.SEED_START], window[Keys.SEED_STOP])
            for window in windows
        ] == [(0, 3), (3, 6)]

        next_configs, next_indices, next_windows = bench_node.expand_probe_configs(
            shared,
            [{"n": 3}],
        )

        assert next_configs == [
            {"n": 3, "seed": 6},
            {"n": 3, "seed": 7},
            {"n": 3, "seed": 8},
        ]
        assert next_indices == [0, 0, 0]
        assert next_windows[0][Keys.SEED_START] == 6
        assert next_windows[0][Keys.SEED_STOP] == 9
        assert shared["adversary_task_seed_cursor"] == 9
        assert shared[Keys.N_SEEDS_ATTEMPTED] == 9

    def test_seedless_generator_produces_one_task_per_config(
        self,
        shared: dict[str, Any],
    ) -> None:
        shared[Keys.GENERATOR_ACCEPTS_SEED] = False
        shared["adversary_task_seed_cursor"] = 17

        configs, base_indices, windows = bench_node.expand_probe_configs(
            shared,
            [{"n": 1}, {"n": 2}],
        )

        assert configs == [{"n": 1}, {"n": 2}]
        assert base_indices == [0, 1]
        assert all(window[Keys.SEED_START] is None for window in windows)
        assert all(window[Keys.SEED_STOP] is None for window in windows)
        assert shared["adversary_task_seed_cursor"] == 17
        assert shared[Keys.N_SEEDS_ATTEMPTED] == 0


    def test_cap_blocks_adversary_proposal_n_plus_one(
        self,
        shared: dict[str, Any],
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        shared["config"].adversary_max_iters = 1
        node = AdversaryBenchmarkProposeNode()
        first = node.prep(shared)
        assert first[1] is True
        assert shared["adversary_iters"] == 1

        second = node.prep(shared)
        assert second[1] is False
        assert shared["adversary_iters"] == 1

        def unexpected_call(_shared: dict[str, object]) -> None:
            raise AssertionError("proposal N+1 was launched")

        monkeypatch.setattr(
            "lgp.flow.benchmark_refinement.node.exec_benchmark_propose",
            unexpected_call,
        )
        node.exec(second)
        assert node.post(shared, second, None) == "failed"
        assert shared["done_reason"] == "benchmark_cap"

    def test_rejected_benchmark_at_iter_cap_fails_stuck(self, shared: dict[str, Any], tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        shared["config"].adversary_max_iters = 1
        shared["adversary_iters"] = 0
        shared["adversary"] = {
            "last_result": AgentResult(
                text='```json\n{"configs":[]}\n```',
                raw="raw",
                prompt="prompt",
                backend="test",
                model=None,
                returncode=0,
                duration_s=0.0,
            )
        }
        out = tmp_path / "benchmark_refinement"
        out.mkdir()
        def fake_node_output_dir(_shared: dict[str, Any]) -> Path:
            return out

        monkeypatch.setattr(bench_node, "node_output_dir", fake_node_output_dir)

        node = AdversaryBenchmarkProposeNode()
        prep = node.prep(shared)
        action = node.post(shared, prep, None)

        assert action == "failed"
        assert shared["done_reason"] == "benchmark_cap"
        assert "must contain exactly 3 config(s)" in shared["benchmark_rejection"]
        assert shared["adversary_round"] == 0


class TestAdversaryBenchmarkCreate:
    def test_tool_error_routes_failed(self, shared: dict[str, Any], monkeypatch: pytest.MonkeyPatch) -> None:
        shared["pending_benchmark_proposal"] = {
            "verdict": "PROBE",
            "intent": "probe",
            "configs": [{"n": 1}],
            "notes": "",
        }
        shared["pending_benchmark_proposal_file"] = "proposal.json"
        shared["adversary"]["signal"] = "PROBE"

        def fail_sample(*_args: object, **_kwargs: object) -> dict[str, object]:
            raise RuntimeError("sample crashed")

        monkeypatch.setattr(bench_node, "generate_benchmark_tasks", fail_sample)

        node = AdversaryBenchmarkCreateNode()
        prep = node.prep(shared)
        assert node.post(shared, prep, None) == "failed"
        assert shared["current_batch"]["reason"] == "sample_generator tool failure"
        assert "sample crashed" in shared["boundary_reason"]
        assert shared["benchmark_proposal_history"][-1]["status"] == "discarded"

    def test_unsolved_single_proposal_retries_with_outcome(
        self,
        shared: dict[str, Any],
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        shared["config"].adversary_num_configs = 1
        domain = tmp_path / "domain.pddl"
        domain.write_text("(define (domain d))", encoding="utf-8")
        problems = tmp_path / "problems"
        problems.mkdir()
        (problems / "probe.pddl").write_text("(define (problem probe))", encoding="utf-8")

        def fake_generate(*_args: object, **_kwargs: object) -> dict[str, Any]:
            return {
                Keys.STATUS: "success",
                RunirKeys.PRIMARY: {
                    RunirKeys.DOMAIN_PATH: str(domain),
                    Keys.PROBLEM_DIR: str(problems),
                },
                Keys.ITEMS: [
                    {
                        TyrKeys.NAME: "probe.pddl",
                        RunirKeys.INDEX: 1,
                        RunirKeys.CONFIG: {"n": 1},
                    }
                ],
            }

        def fake_solvability(*_args: object, **_kwargs: object) -> dict[str, Any]:
            return {TyrKeys.SOLVED: False}

        monkeypatch.setattr(bench_node, "generate_benchmark_tasks", fake_generate)
        monkeypatch.setattr(bench_node, "find_satisficing_plan_result", fake_solvability)
        shared["adversary"]["last_result"] = AgentResult(
            text='```json\n{"verdict":"PROBE","intent":"grow","configs":[{"n":1}]}\n```',
            raw="raw",
            prompt="prompt",
            backend="test",
            model=None,
            returncode=0,
            duration_s=0.0,
        )

        propose = AdversaryBenchmarkProposeNode()
        assert propose.post(shared, propose.prep(shared), None) == "ok"
        assert shared["pending_benchmark_proposal"][Keys.CONFIGS] == [{"n": 1}]

        create = AdversaryBenchmarkCreateNode()
        assert create.post(shared, create.prep(shared), None) == "ok"

        batch = shared["current_batch"]
        assert batch[Keys.STATUS] == "discarded"
        assert batch[Keys.SOLVABLE] == []
        assert batch[Keys.REASON] == "not solved"
        assert batch[Keys.REJECTED_TASKS][0][Keys.REASON] == "not solved"
        assert shared["adversary_round"] == 0
        assert batch[Keys.ZERO_SOLVABLE_CONFIGS] == 1
        assert shared[Keys.LAST_TASK_OUTCOME][Keys.CONFIGS] == [{"n": 1}]
        assert "not solved" not in flow_prompts.build_benchmark(shared)

    def test_partial_solvable_configured_batch_is_committed(
        self,
        shared: dict[str, Any],
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        shared["config"].adversary_num_configs = 2
        domain = tmp_path / "domain.pddl"
        domain.write_text("(define (domain d))", encoding="utf-8")
        problems = tmp_path / "problems"
        problems.mkdir()
        for name in ("p1.pddl", "p2.pddl"):
            (problems / name).write_text(f"(define (problem {name[:-5]}))", encoding="utf-8")
        generated_configs: list[dict[str, Any]] = []

        def fake_generate(*_args: object, **kwargs: object) -> dict[str, Any]:
            generated_configs.extend(cast(list[dict[str, Any]], kwargs["configs"]))
            return {
                RunirKeys.PRIMARY: {
                    RunirKeys.DOMAIN_PATH: str(domain),
                    Keys.PROBLEM_DIR: str(problems),
                },
                Keys.ITEMS: [
                    {TyrKeys.NAME: "p1.pddl", RunirKeys.INDEX: 1},
                    {TyrKeys.NAME: "p2.pddl", RunirKeys.INDEX: 2},
                ],
            }

        def fake_solvability(*_args: object, **kwargs: object) -> dict[str, Any]:
            return {TyrKeys.SOLVED: Path(str(kwargs["problem_file"])).name == "p1.pddl"}

        monkeypatch.setattr(bench_node, "generate_benchmark_tasks", fake_generate)
        monkeypatch.setattr(bench_node, "find_satisficing_plan_result", fake_solvability)

        rec = bench_node.stage_agentic_benchmark_batch(
            shared, [{"n": 1}, {"n": 2}], intent="partial"
        )

        assert generated_configs == [{"n": 1}, {"n": 2}]
        assert rec[Keys.STATUS] == "staged"
        assert len(rec[Keys.SOLVABLE]) == 1
        assert rec[Keys.ZERO_SOLVABLE_CONFIGS] == 1
        assert shared["train_batches"] == []
        assert rec[Keys.REJECTED_TASKS][0][Keys.REASON] == "not solved"


    def test_stage_deduplicates_content_and_promotes_only_explicit_failure(
        self,
        shared: dict[str, Any],
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        domain = tmp_path / "domain.pddl"
        domain.write_text("(define (domain d))", encoding="utf-8")
        problems = tmp_path / "dedup_problems"
        problems.mkdir()
        contents = {
            "first.pddl": "(define (problem duplicate))",
            "duplicate.pddl": "(define (problem duplicate))",
            "unique.pddl": "(define (problem unique))",
        }
        for name, content in contents.items():
            (problems / name).write_text(content, encoding="utf-8")
        generated_configs: list[dict[str, Any]] = []

        def fake_generate(*_args: object, **kwargs: object) -> dict[str, Any]:
            generated_configs.extend(
                cast(list[dict[str, Any]], kwargs["configs"])
            )
            return {
                RunirKeys.PRIMARY: {
                    RunirKeys.DOMAIN_PATH: str(domain),
                    Keys.PROBLEM_DIR: str(problems),
                },
                Keys.ITEMS: [
                    {TyrKeys.NAME: "first.pddl", RunirKeys.INDEX: 1},
                    {TyrKeys.NAME: "duplicate.pddl", RunirKeys.INDEX: 2},
                    {TyrKeys.NAME: "unique.pddl", RunirKeys.INDEX: 3},
                ],
            }

        monkeypatch.setattr(bench_node, "generate_benchmark_tasks", fake_generate)
        def fake_solvability(**_kwargs: Any) -> dict[str, bool]:
            return {TyrKeys.SOLVED: True}

        monkeypatch.setattr(
            bench_node,
            "find_satisficing_plan_result",
            fake_solvability,
        )

        record = bench_node.stage_agentic_benchmark_batch(
            shared,
            [{"n": 1}, {"n": 2}, {"n": 3}],
            intent="deduplicate",
        )

        assert generated_configs == [{"n": 1}, {"n": 2}, {"n": 3}]
        assert record[Keys.STATUS] == "staged"
        assert record[Keys.ZERO_SOLVABLE_CONFIGS] == 0
        assert record[Keys.SOLVABLE] == [
            "agent_probe_000-001.pddl",
            "agent_probe_000-002.pddl",
        ]
        assert record[Keys.TASK_BASE_CONFIG_INDICES] == {
            "agent_probe_000-001.pddl": 0,
            "agent_probe_000-002.pddl": 2,
        }
        assert (
            record[Keys.REJECTED_TASKS][-1][Keys.REASON]
            == "duplicate solvable probe"
        )
        assert shared[Keys.N_SOLVABLE_PROBES] == 2
        assert shared["train_batches"] == []

        promoted = bench_node.promote_staged_failures(
            shared,
            ["agent_probe_000-002.pddl"],
        )

        assert promoted is not None
        assert promoted[Keys.SOLVABLE] == ["agent_probe_000-002.pddl"]
        assert promoted[Keys.CONFIGS] == [{"n": 3}]
        assert len(shared["train_batches"]) == 1
        assert shared[Keys.N_PROMOTED_TASKS] == 1
        promoted_dir = Path(promoted[Keys.DIR])
        assert (promoted_dir / "agent_probe_000-002.pddl").read_text(
            encoding="utf-8"
        ) == contents["unique.pddl"]

class TestAdversaryProve:
    def test_tool_error_routes_failed_not_counterexample(self, shared: dict[str, Any]) -> None:
        shared["adversary"] = {}
        verdict = Verdict(False, True, "execute", "tool_error", "trace", None, "execute tool failed")
        assert route_adversary_terminal_verdict(shared, verdict) == "failed"
        assert shared["last_counterexample"] is None
        assert shared["boundary_reason"] == "execute tool failed"

    def test_counterexample_hands_back_to_generator(self, shared: dict[str, Any], tmp_path: Path) -> None:
        shared["adversary"] = {}
        shared[Keys.LAST_TASK_OUTCOME] = {Keys.CONFIGS: [{"n": 2}]}
        shared["last_repeat_failure_feedback"] = "## Repeat Failure\nDo not repeat the prior local patch."
        staged = tmp_path / "staged"
        staged.mkdir()
        (staged / "probe.pddl").write_text("(define (problem probe))", encoding="utf-8")
        batch = {
            TyrKeys.NAME: "probe",
            Keys.DIR: str(staged),
            Keys.SOLVABLE: ["probe.pddl"],
            Keys.UNSOLVABLE: [],
            Keys.TASK_CONFIGS: {"probe.pddl": {"n": 2}},
        }
        shared["current_batch"] = batch
        shared["staged_benchmark_batch"] = batch
        verdict = Verdict(False, True, "prove", "open_state", "traces...", cast(ToolResult, _ex(False, "FAILURE", "probe.pddl")), "proof counterexample")
        n = AdversaryProveNode()
        assert n.post(shared, shared, verdict) == "unsolved"
        assert shared["last_counterexample"]["traces"] == "traces..."
        assert "repeat_failure_feedback" not in shared["last_counterexample"]
        assert shared[Keys.LAST_TASK_OUTCOME][Keys.STAGE] == "prove"
        assert shared[Keys.LAST_TASK_OUTCOME][RunirKeys.CATEGORY] == "open_state"

    def test_all_resource_execute_outcome_routes_without_empty_proof(
        self, shared: dict[str, Any]
    ) -> None:
        shared["adversary"] = {}
        shared[Keys.LAST_TASK_OUTCOME] = {Keys.CONFIGS: [{"n": 3}]}
        verdict = Verdict(
            True,
            False,
            "execute",
            None,
            "",
            None,
            "all tasks too large for execute",
        )

        assert post_adversary_execute(shared, verdict) == "unlikely"
        assert shared[Keys.LAST_TASK_OUTCOME][Keys.STAGE] == "execute"
        assert shared[Keys.LAST_TASK_OUTCOME][Keys.DETAIL] == "all tasks too large for execute"

    def test_holds_and_likely_finalizes(self, shared: dict[str, Any]) -> None:
        shared["adversary"] = {"signal": "LIKELY"}
        n = AdversaryProveNode()
        assert n.post(shared, shared, _solved_verified()) == "likely"

    def test_holds_and_probe_keeps_attacking(self, shared: dict[str, Any]) -> None:
        shared["adversary"] = {"signal": "PROBE"}
        shared["config"].adversary_max_rounds = 5
        n = AdversaryProveNode()
        assert n.post(shared, shared, _solved()) == "unlikely"

    def test_round_cap_forces_likely(self, shared: dict[str, Any]) -> None:
        shared["adversary"] = {"signal": "PROBE"}
        shared["config"].adversary_max_rounds = 1
        shared["adversary_round"] = 0  # becomes 1 (>= cap) after increment
        n = AdversaryProveNode()
        assert n.post(shared, shared, _solved_verified()) == "likely"

    def test_inconclusive_streak_finalizes_without_generalization(self, shared: dict[str, Any]) -> None:
        # Execution passes but prove can't verify N rounds in a row -> finalize (can't disprove).
        shared["adversary"] = {"signal": "PROBE"}
        shared["config"].adversary_max_rounds = 99
        shared["config"].adversary_max_unverifiable_rounds = 2
        n = AdversaryProveNode()
        assert n.post(shared, shared, _solved()) == "unlikely"   # streak 1
        assert n.post(shared, shared, _solved()) == "inconclusive"
        assert shared["done_reason"] == "inconclusive"

    def test_verified_hold_resets_streak(self, shared: dict[str, Any]) -> None:
        shared["adversary"] = {"signal": "PROBE"}
        shared["config"].adversary_max_rounds = 99
        shared["config"].adversary_max_unverifiable_rounds = 2
        n = AdversaryProveNode()
        assert n.post(shared, shared, _solved()) == "unlikely"           # streak 1
        assert n.post(shared, shared, _solved_verified()) == "unlikely"  # genuine proof -> reset
        assert n.post(shared, shared, _solved()) == "unlikely"           # streak back to 1, not 2
        assert shared["adversary_inconclusive_streak"] == 1

class TestAdversaryExit:
    def test_counterexample_routes_to_generator(self, shared: dict[str, Any]) -> None:
        shared["last_counterexample"] = {"traces": "t"}
        shared["gan_round"] = 1
        shared["config"].gan_max_rounds = 12
        assert AdversaryExitNode().post(shared, shared, None) == "counterexample"

    def test_gan_cap_forces_generalize(self, shared: dict[str, Any]) -> None:
        shared["last_counterexample"] = {"traces": "t"}
        shared["gan_round"] = 12
        shared["config"].gan_max_rounds = 12
        assert AdversaryExitNode().post(shared, shared, None) == "generalize"
        assert shared["done_reason"] == "gan_cap"

    def test_no_counterexample_generalizes(self, shared: dict[str, Any]) -> None:
        shared["last_counterexample"] = None
        assert AdversaryExitNode().post(shared, shared, None) == "generalize"


# --- resource limits accepted as too-large in run_validation ---------------- #
def _seed_pool(shared: dict[str, Any], names: tuple[str, ...] = ("t1.pddl", "t2.pddl")) -> Path:
    """Give the shared store a committed batch backed by real files + a sketch."""
    pool = shared["paths"].output_dir / "pool"
    pool.mkdir(parents=True, exist_ok=True)
    for n in names:
        (pool / n).write_text(f"(define (problem {Path(n).stem}))")
    sketch = shared["paths"].sketch_path(1)
    sketch.write_text("(:sketch (:features) (:rules))\n")
    shared["current_sketch_path"] = str(sketch)
    shared["current_batch"] = {
        "name": "b", "dir": str(pool), "solvable": list(names),
        "unsolvable": [], "status": "solvable",
    }
    return pool


def _ex(success: bool, status: str | None = None, task: str | None = None) -> dict[str, Any]:
    return {"primary": {"successful": success, "status": status, "failing_task": task}, "items": []}


def test_counterexample_pool_contains_only_explicit_failures(shared: dict[str, Any]) -> None:
    pool = _seed_pool(shared, names=("old-1.pddl", "old-2.pddl", "new-fail.pddl"))
    verdict = Verdict(
        False,
        True,
        "execute",
        "open_state",
        "traces",
        cast(ToolResult, _ex(False, "FAILURE", "new-fail.pddl")),
        "execution counterexample",
    )

    pe.accumulate_counterexamples(shared, verdict)

    assert shared["current_batch"]["solvable"] == ["new-fail.pddl"]
    generator_pool = Path(shared["current_batch"]["dir"])
    assert sorted(p.name for p in generator_pool.glob("*.pddl")) == ["new-fail.pddl"]
    assert sorted(p.name for p in pool.glob("*.pddl")) == ["new-fail.pddl", "old-1.pddl", "old-2.pddl"]



def test_explicit_primary_failure_names_are_authoritative() -> None:
    result = cast(
        ToolResult,
        {
            RunirKeys.PRIMARY: {
                Keys.FAILING_TASKS: ["primary.pddl"],
            },
            Keys.ITEMS: [
                {TyrKeys.TASK: "unrelated-item.pddl"},
            ],
        },
    )
    verdict = Verdict(False, True, "execute", "open_state", "", result, "failed")

    assert pe.failing_task_names(verdict) == ["primary.pddl"]



def _patch_runir(monkeypatch: pytest.MonkeyPatch, fake_invoke: Callable[..., dict[str, Any]]) -> None:
    def fake_find_solution(
        shared: dict[str, Any], **kwargs: Any
    ) -> tuple[dict[str, Any], None]:
        return fake_invoke(tool="typed.find_solution", args=kwargs), None

    monkeypatch.setattr(pe, "run_find_solution", fake_find_solution)

def _pr(category: str, per_task: list[dict[str, Any]] | None = None) -> dict[str, Any]:
    return {
        "primary": {
            "successful": category == "success",
            "category": category,
            "failure_category": None if category in {"success", "resource_limit"} else category,
            "task_statuses": per_task or [],
        },
        "items": [],
    }


class TestValidationLimits:
    def test_zero_solvable_config_does_not_advance_conclusive_round(
        self, shared: dict[str, Any], monkeypatch: pytest.MonkeyPatch
    ) -> None:
        _seed_pool(shared, names=("t1.pddl",))
        shared["current_batch"][Keys.ZERO_SOLVABLE_CONFIGS] = 1
        shared["adversary"] = {"signal": "PROBE"}
        initial_round = shared["adversary_round"]

        _patch_runir(
            monkeypatch,
            lambda *_args, **kwargs: (
                _pr("success")
                if kwargs["args"]["universal"] is True
                else _ex(True)
            ),
        )
        verdict = run_validation(
            shared, side="adversary", phase_label="adversary:validation"
        )

        assert verdict.solved and not verdict.verified
        assert "1 configuration(s) yielded no solvable probe" in verdict.detail
        assert route_adversary_terminal_verdict(shared, verdict) == "unlikely"
        assert shared["adversary_round"] == initial_round
        assert shared["adversary_inconclusive_streak"] == 1
        assert shared["train_batches"] == []

    def test_execute_evidence_category_beats_native_resource_status(
        self, shared: dict[str, Any], monkeypatch: pytest.MonkeyPatch
    ) -> None:
        _seed_pool(shared, names=("t1.pddl",))

        def fake_invoke(*_args: Any, **kwargs: Any) -> dict[str, Any]:
            if kwargs["args"]["universal"] is True:
                return _pr("success")
            return {
                "primary": {
                    "successful": False,
                    "category": "open_state",
                    "status": "out_of_states",
                    "failing_task": "t1.pddl",
                },
                "items": [{"category": "open_state", "task": "t1.pddl"}],
            }

        _patch_runir(monkeypatch, fake_invoke)

        verdict = run_validation(
            shared, side="generator", phase_label="generator:validation"
        )

        assert verdict.counterexample
        assert verdict.category == "open_state"
        assert shared["current_batch"]["solvable"] == ["t1.pddl"]

    def test_genuine_execute_failure_is_hard(self, shared: dict[str, Any], monkeypatch: pytest.MonkeyPatch) -> None:
        _seed_pool(shared)
        _patch_runir(monkeypatch, lambda *a, **k: _ex(False, "SketchProofStatus.FAILURE", "t1.pddl") if k["args"]["universal"] is False else _pr("success"))
        v = run_validation(shared, side="adversary", phase_label="adversary:validation")
        assert v.counterexample and v.stage == "execute"
        assert shared["current_batch"]["solvable"] == ["t1.pddl", "t2.pddl"]

    def test_execute_tool_error_is_hard_counterexample(self, shared: dict[str, Any], monkeypatch: pytest.MonkeyPatch) -> None:
        _seed_pool(shared)
        calls: list[bool] = []

        def fake_invoke(*a: Any, **k: Any):
            calls.append(k["args"]["universal"])
            if k["args"]["universal"] is False:
                raise ToolError(["tool"], 1, "Malformed symbol section :symbol")
            return _pr("success")

        _patch_runir(monkeypatch, fake_invoke)
        v = run_validation(shared, side="generator", phase_label="generator:validation")
        assert v.counterexample
        assert v.stage == "execute"
        assert v.category == "tool_error"
        assert "Malformed symbol" in v.traces
        assert calls == [False]

    def test_execute_uses_single_problem_arguments(self, shared: dict[str, Any], monkeypatch: pytest.MonkeyPatch) -> None:
        _seed_pool(shared)
        execute_args: list[dict[str, Any]] = []

        def fake_invoke(*a: Any, **k: Any):
            if k["args"]["universal"] is False:
                execute_args.append(k["args"])
                return _ex(True)
            return _pr("success")

        _patch_runir(monkeypatch, fake_invoke)
        v = run_validation(shared, side="generator", phase_label="generator:validation")

        assert v.solved
        assert execute_args
        assert "include_policy_metadata" not in execute_args[0]
        assert "problem_file" in execute_args[0]
        assert "problem_dir" not in execute_args[0]
        assert "sketch_file" in execute_args[0]
        assert "policy_file" not in execute_args[0]
        assert Path(execute_args[0]["output_dir"]).parts[-2:] == ("execute", "t1")

    def test_execute_collects_failures_from_all_problems(self, shared: dict[str, Any], monkeypatch: pytest.MonkeyPatch) -> None:
        _seed_pool(shared, names=("t1.pddl", "t2.pddl", "t3.pddl"))
        execute_tasks: list[str] = []
        shared["config"].adversary_batch_size = 2
        prove_calls: list[str] = []

        def fake_invoke(*a: Any, **k: Any):
            if k["args"]["universal"] is False:
                task = Path(k["args"]["problem_file"]).name
                execute_tasks.append(task)
                if task == "t2.pddl":
                    return _ex(True)
                return {
                    "primary": {"successful": False, "status": "open_state", "failing_task": task},
                    "items": [{"id": f"open_state-{task}", "category": "open_state", "task": task, "path": f"failures/open_state-{task}/witness.json"}],
                }
            if k["args"]["universal"] is True:
                prove_calls.append(k["tool"])
            return _pr("success")

        _patch_runir(monkeypatch, fake_invoke)

        v = run_validation(shared, side="adversary", phase_label="adversary:validation")

        assert v.counterexample
        assert v.stage == "execute"
        assert execute_tasks == ["t1.pddl", "t2.pddl", "t3.pddl"]
        assert prove_calls == []
        result = cast(dict[str, Any], v.result)
        primary = cast(dict[str, Any], result["primary"])
        assert primary["failing_tasks"] == ["t1.pddl", "t3.pddl"]
        assert primary["failure_count"] == 2
        assert len(cast(list[dict[str, Any]], result["items"])) == 2
        log = shared["paths"].run_log.read_text(encoding="utf-8")
        assert "Adversary Execute: Started" in log
        assert "Adversary Execute: Passed" in log
        assert "Adversary Execute: Counterexample" in log
        assert "Adversary Execute: Complete" in log
        assert "Input task: t1.pddl (1 of 3)" in log
        assert "Limits: 1,000,000 states" in log
        assert "Input task: t2.pddl (2 of 3)" in log
        assert "Input task: t3.pddl (3 of 3)" in log
        assert "Adversary Execute: Complete" in log
        assert "Passed: 1 (t2.pddl)." in log
        assert "Counterexamples: 2 (t1.pddl, t3.pddl)." in log
        assert "Attempt:" not in log
        assert shared["executed_frontier"] == {"batches": ["b"], "denominator": 3, "validated": 1, "resource": 0}


    def test_execute_stops_at_counterexample_cap_per_configuration(
        self,
        shared: dict[str, Any],
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        pool = _seed_pool(shared, names=("t1.pddl", "t2.pddl", "t3.pddl"))
        shared["current_batch"][Keys.TASK_BASE_CONFIG_INDICES] = {
            "t1.pddl": 0,
            "t2.pddl": 0,
            "t3.pddl": 1,
        }
        for name in ("t1.pddl", "t2.pddl", "t3.pddl"):
            (pool / name).write_text(
                f"(define (problem {name[:-5]}))",
                encoding="utf-8",
            )
        execute_tasks: list[str] = []
        prove_tasks: list[str] = []

        def fake_invoke(*_args: Any, **kwargs: Any) -> dict[str, Any]:
            task = Path(kwargs["args"]["problem_file"]).name
            if kwargs["args"]["universal"] is True:
                prove_tasks.append(task)
                return _pr("success")
            execute_tasks.append(task)
            return {
                RunirKeys.PRIMARY: {
                    RunirKeys.SUCCESSFUL: False,
                    RunirKeys.STATUS: "open_state",
                    Keys.FAILING_TASK: task,
                },
                Keys.ITEMS: [{TyrKeys.TASK: task}],
            }

        _patch_runir(monkeypatch, fake_invoke)
        verdict = run_validation(
            shared,
            side="adversary",
            phase_label="adversary:validation",
        )

        assert verdict.counterexample
        assert execute_tasks == ["t1.pddl", "t3.pddl"]
        assert prove_tasks == []
        assert shared[Keys.N_SKIPPED_AFTER_CAP_PROBES] == 1
        assert sorted(path.name for path in pool.glob("*.pddl")) == [
            "t1.pddl",
            "t2.pddl",
            "t3.pddl",
        ]

    def test_proof_stops_at_counterexample_cap_per_configuration(
        self,
        shared: dict[str, Any],
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        pool = _seed_pool(shared, names=("t1.pddl", "t2.pddl", "t3.pddl"))
        shared["current_batch"][Keys.TASK_BASE_CONFIG_INDICES] = {
            "t1.pddl": 0,
            "t2.pddl": 0,
            "t3.pddl": 1,
        }
        for name in ("t1.pddl", "t2.pddl", "t3.pddl"):
            (pool / name).write_text(
                f"(define (problem {name[:-5]}))",
                encoding="utf-8",
            )
        shared["staged_benchmark_batch"] = shared["current_batch"]
        proof_tasks: list[str] = []

        def fake_invoke(*_args: Any, **kwargs: Any) -> dict[str, Any]:
            task = Path(kwargs["args"]["problem_file"]).name
            if kwargs["args"]["universal"] is False:
                return _ex(True)
            proof_tasks.append(task)
            return {
                RunirKeys.PRIMARY: {
                    RunirKeys.SUCCESSFUL: False,
                    RunirKeys.CATEGORY: "open_state",
                    Keys.FAILURE_CATEGORY: "open_state",
                },
                Keys.ITEMS: [
                    {
                        TyrKeys.TASK: task,
                        RunirKeys.CATEGORY: "open_state",
                    }
                ],
            }

        _patch_runir(monkeypatch, fake_invoke)
        verdict = run_validation(
            shared,
            side="adversary",
            phase_label="adversary:validation",
        )

        assert verdict.counterexample
        assert verdict.stage == "prove"
        assert proof_tasks == ["t1.pddl", "t3.pddl"]
        assert shared[Keys.N_SKIPPED_AFTER_CAP_PROBES] == 1
        assert pe.failing_task_names(verdict) == ["t1.pddl", "t3.pddl"]

        route = route_adversary_terminal_verdict(shared, verdict)

        assert route == "unsolved"
        assert len(shared["train_batches"]) == 1
        assert shared["train_batches"][0][Keys.SOLVABLE] == [
            "t1.pddl",
            "t3.pddl",
        ]
        assert shared["current_batch"][Keys.SOLVABLE] == [
            "t1.pddl",
            "t3.pddl",
        ]
        generator_pool = shared["paths"].workspace_dir("generator") / "problems"
        assert sorted(path.name for path in generator_pool.glob("*.pddl")) == [
            "t1.pddl",
            "t3.pddl",
        ]

    @pytest.mark.parametrize("resource_stage", ("execute", "prove"))
    def test_adversary_stops_at_unverifiable_task_cap_per_configuration(
        self,
        shared: dict[str, Any],
        monkeypatch: pytest.MonkeyPatch,
        resource_stage: str,
    ) -> None:
        names = ("t1.pddl", "t2.pddl", "t3.pddl", "t4.pddl")
        _seed_pool(shared, names=names)
        shared["current_batch"][Keys.TASK_BASE_CONFIG_INDICES] = {
            "t1.pddl": 0,
            "t2.pddl": 0,
            "t3.pddl": 1,
            "t4.pddl": 1,
        }
        shared["config"].adversary_max_unverifiable_tasks = 1
        execute_tasks: list[str] = []
        prove_tasks: list[str] = []

        def fake_invoke(*_args: Any, **kwargs: Any) -> dict[str, Any]:
            task = Path(kwargs["args"]["problem_file"]).name
            if kwargs["args"]["universal"] is False:
                execute_tasks.append(task)
                return (
                    _ex(False, "resource_limit")
                    if resource_stage == "execute"
                    else _ex(True)
                )
            prove_tasks.append(task)
            return _pr("resource_limit")

        _patch_runir(monkeypatch, fake_invoke)
        verdict = run_validation(
            shared,
            side="adversary",
            phase_label="adversary:validation",
        )

        assert verdict.solved
        assert not verdict.counterexample
        assert not verdict.verified
        assert execute_tasks == (
            ["t1.pddl", "t3.pddl"]
            if resource_stage == "execute"
            else list(names)
        )
        assert prove_tasks == (
            [] if resource_stage == "execute" else ["t1.pddl", "t3.pddl"]
        )
        assert shared[Keys.N_RESOURCE_LIMITED_PROBES] == 2
        assert shared[Keys.N_SKIPPED_AFTER_UNVERIFIABLE_CAP_PROBES] == 2
        assert shared[Keys.N_SKIPPED_AFTER_CAP_PROBES] == 0

    def test_proof_feedback_keeps_proof_and_execute_successes_with_per_task_cap(
        self,
        shared: dict[str, Any],
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        _seed_pool(shared, names=("t1.pddl", "t2.pddl"))
        shared["config"].validation_num_rollouts = 2
        shared["config"].witness_trace = True

        def fake_invoke(*_args: Any, **kwargs: Any) -> dict[str, Any]:
            task = Path(kwargs["args"]["problem_file"]).name
            if kwargs["args"]["universal"] is False:
                return {
                    "primary": {"successful": True, "status": "success"},
                    "items": [],
                    "successes": [
                        {
                            "kind": "success",
                            "id": f"{task}-success-{index}",
                            "category": "success",
                            "task": task,
                            "witness_trace_path": f"successes/{task}-success-{index}/witness_trace.psv",
                        }
                        for index in (1, 2)
                    ],
                }
            if task == "t1.pddl":
                return {
                    "primary": {
                        "successful": False,
                        "category": "open_state",
                        "failure_category": "open_state",
                    },
                    "items": [
                        {
                            "id": "t1-proof",
                            "category": "open_state",
                            "task": task,
                            "path": "failures/t1-proof/witness.psv",
                        }
                    ],
                    "successes": [
                        {
                            "kind": "success",
                            "id": "t1-proof-success",
                            "category": "success",
                            "task": task,
                            "witness_trace_path": "successes/t1-proof-success/witness_trace.psv",
                        }
                    ],
                }
            return _pr("success")

        _patch_runir(monkeypatch, fake_invoke)

        verdict = run_validation(shared, side="adversary", phase_label="adversary:validation")

        assert verdict.counterexample
        result = cast(dict[str, Any], verdict.result)
        successes = cast(list[dict[str, Any]], result["successes"])
        assert len(successes) == 5
        assert [item["id"] for item in successes] == [
            "t1-proof-success",
            "t1.pddl-success-1",
            "t1.pddl-success-2",
            "t2.pddl-success-1",
            "t2.pddl-success-2",
        ]
        assert "t1-proof-success" in verdict.traces
        assert "t1.pddl-success-1" not in verdict.traces
        assert "t1.pddl-success-2" not in verdict.traces
        assert "t2.pddl-success-1" in verdict.traces
        assert "t2.pddl-success-2" in verdict.traces

    def test_execute_timeout_after_counterexample_keeps_collected_failures(self, shared: dict[str, Any], monkeypatch: pytest.MonkeyPatch) -> None:
        _seed_pool(shared, names=("t1.pddl", "t2.pddl", "t3.pddl"))
        execute_tasks: list[str] = []
        prove_calls: list[str] = []
        shared["config"].adversary_batch_size = 2

        def fake_invoke(*a: Any, **k: Any):
            if k["args"]["universal"] is False:
                task = Path(k["args"]["problem_file"]).name
                execute_tasks.append(task)
                if task == "t1.pddl":
                    return {
                        "primary": {"successful": False, "status": "open_state", "failing_task": task},
                        "items": [{"id": "open_state-t1", "category": "open_state", "task": task}],
                    }
                if task == "t2.pddl":
                    raise ToolError(["typed.find_solution"], -1, "timed out after 600.0s")
                return _ex(True)
            if k["args"]["universal"] is True:
                prove_calls.append(k["tool"])
            return _pr("success")

        _patch_runir(monkeypatch, fake_invoke)
        v = run_validation(shared, side="adversary", phase_label="adversary:validation")

        assert v.counterexample
        assert v.stage == "execute"
        assert execute_tasks == ["t1.pddl", "t2.pddl", "t3.pddl"]
        assert prove_calls == []
        result = cast(dict[str, Any], v.result)
        primary = cast(dict[str, Any], result["primary"])
        assert primary["failing_tasks"] == ["t1.pddl"]
        assert "t2.pddl" in shared["current_batch"]["solvable"]
        log = shared["paths"].run_log.read_text(encoding="utf-8")
        assert "Adversary Execute: Inconclusive" in log
        assert "Adversary Execute: Complete" in log
        assert "Input task: t1.pddl (1 of 3)" in log
        assert "Input task: t2.pddl (2 of 3)" in log
        assert "Input task: t3.pddl (3 of 3)" in log
        assert "Passed: 1 (t3.pddl)." in log
        assert "Counterexamples: 1 (t1.pddl)." in log
        assert "Retained inconclusive: 1 (t2.pddl)." in log
        assert shared["executed_frontier"] == {"batches": ["b"], "denominator": 2, "validated": 1, "resource": 1}

    def test_execute_timeout_without_counterexample_retains_inconclusive_probe(self, shared: dict[str, Any], monkeypatch: pytest.MonkeyPatch) -> None:
        pool = _seed_pool(shared, names=("t1.pddl", "t2.pddl"))
        execute_tasks: list[str] = []
        prove_calls: list[str] = []

        def fake_invoke(*a: Any, **k: Any):
            if k["args"]["universal"] is False:
                task = Path(k["args"]["problem_file"]).name
                execute_tasks.append(task)
                raise ToolError(["typed.find_solution"], -1, "timed out after 600.0s")
            if k["args"]["universal"] is True:
                prove_calls.append(k["tool"])
            return _pr("success")

        _patch_runir(monkeypatch, fake_invoke)
        v = run_validation(shared, side="adversary", phase_label="adversary:validation")

        assert v.solved
        assert not v.counterexample
        assert execute_tasks == ["t1.pddl", "t2.pddl"]
        assert prove_calls == []
        assert shared["current_batch"]["solvable"] == ["t1.pddl", "t2.pddl"]
        assert sorted(path.name for path in pool.glob("*.pddl")) == ["t1.pddl", "t2.pddl"]
        assert "resource-limited" in shared["benchmark_rejection"]
        assert shared["executed_frontier"] == {"batches": ["b"], "denominator": 0, "validated": 0, "resource": 2}

    def test_execute_resource_is_retained_without_bump(self, shared: dict[str, Any], monkeypatch: pytest.MonkeyPatch) -> None:
        pool = _seed_pool(shared)
        states: list[int] = []
        times: list[float] = []

        def fake_exec(*a: Any, **k: Any):
            if Path(k["problem_file"]).name != "t1.pddl":
                return _ex(True)
            states.append(k["max_num_states"])
            times.append(k["max_time_seconds"])
            return _ex(False, "SketchProofStatus.OUT_OF_STATES", "t1.pddl")  # t1 is always resource
        _patch_runir(monkeypatch, lambda *a, **k: fake_exec(**k["args"]) if k["args"]["universal"] is False else _pr("success"))
        v = run_validation(shared, side="generator", phase_label="generator:validation")
        assert states == [shared["config"].validation_max_num_states]
        assert times == [shared["config"].execute_max_time_s]
        assert v.solved
        assert not v.verified
        assert "t1.pddl" in shared["current_batch"]["solvable"]
        assert (pool / "t1.pddl").exists()
        assert shared["executed_frontier"] == {"batches": ["b"], "denominator": 1, "validated": 1, "resource": 1}
        assert shared["proved_frontier"] == {"batches": ["b"], "denominator": 0, "proved": 0, "resource": 0}

    def test_execute_time_limit_is_retained_without_bump(self, shared: dict[str, Any], monkeypatch: pytest.MonkeyPatch) -> None:
        pool = _seed_pool(shared)
        calls = {"n": 0}

        def fake_exec(*a: Any, **k: Any):
            calls["n"] += 1
            if Path(k["problem_file"]).name != "t1.pddl":
                return _ex(True)
            return _ex(False, "SketchProofStatus.OUT_OF_TIME", "t1.pddl")  # time limit
        _patch_runir(monkeypatch, lambda *a, **k: fake_exec(**k["args"]) if k["args"]["universal"] is False else _pr("success"))
        v = run_validation(shared, side="generator", phase_label="generator:validation")
        assert calls["n"] == 2                                   # NO bump on a time limit; second task still executes
        assert "t1.pddl" in shared["current_batch"]["solvable"]
        assert (pool / "t1.pddl").exists()
        assert v.solved
        assert not v.verified

    def test_prove_wall_timeout_retains_task_and_continues_without_bump(self, shared: dict[str, Any], monkeypatch: pytest.MonkeyPatch) -> None:
        pool = _seed_pool(shared)
        calls = {"n": 0}

        def fake_prove(*a: Any, **k: Any):
            calls["n"] += 1
            if Path(k["problem_file"]).name == "t1.pddl":
                raise ToolError(["typed.find_solution"], -1, "timed out")   # wall-timeout
            return _pr("success")

        _patch_runir(monkeypatch, lambda *a, **k: _ex(True) if k["args"]["universal"] is False else fake_prove(**k["args"]))
        v = run_validation(shared, side="adversary", phase_label="adversary:validation")
        assert calls["n"] == 2     # NO bump on timeout; the remaining task is still checked
        assert v.solved
        assert not v.verified
        assert "t1.pddl" in shared["current_batch"]["solvable"]
        assert (pool / "t1.pddl").exists()
        log = shared["paths"].run_log.read_text(encoding="utf-8")
        assert "Adversary Prove: Started" in log
        assert "Adversary Prove: Inconclusive" in log
        assert "Adversary Prove: Passed" in log
        assert "Adversary Prove: Complete" in log
        assert f"Inconclusive — could not disprove within the {shared['config'].prove_max_time_s:g} s wall limit" in log
        assert "Input task: t1.pddl (1 of 2)" in log
        assert "Input task: t2.pddl (2 of 2)" in log
        assert "Attempt:" not in log
        assert shared["executed_frontier"] == {"batches": ["b"], "denominator": 2, "validated": 2, "resource": 0}
        assert shared["proved_frontier"] == {"batches": ["b"], "denominator": 2, "proved": 1, "resource": 1}

    def test_prove_tool_error_is_failed_adversary_validation(self, shared: dict[str, Any], monkeypatch: pytest.MonkeyPatch) -> None:
        _seed_pool(shared)

        def fake_prove(*a: Any, **k: Any):
            raise ToolError(["typed.find_solution"], 2, "invalid JSON result")

        _patch_runir(monkeypatch, lambda *a, **k: _ex(True) if k["args"]["universal"] is False else fake_prove(**k["args"]))
        v = run_validation(shared, side="adversary", phase_label="adversary:validation")
        assert v.counterexample
        assert v.stage == "prove"
        assert v.category == "tool_error"
        assert route_adversary_terminal_verdict(shared, v) == "failed"
        assert shared["last_counterexample"] is None

    def test_prove_resource_is_retained_without_bump(self, shared: dict[str, Any], monkeypatch: pytest.MonkeyPatch) -> None:
        pool = _seed_pool(shared)
        pstates: list[int] = []

        def fake_prove(*a: Any, **k: Any):
            if Path(k["problem_file"]).name != "t1.pddl":
                return _pr("success")
            pstates.append(k["max_num_states"])
            return _pr("resource_limit", per_task=[{"task": "t1.pddl", "status": "OUT_OF_STATES"}])
        _patch_runir(monkeypatch, lambda *a, **k: _ex(True) if k["args"]["universal"] is False else fake_prove(**k["args"]))
        v = run_validation(shared, side="adversary", phase_label="adversary:validation")
        assert pstates == [shared["config"].validation_max_num_states]
        assert v.solved                                  # soft-accept
        assert not v.verified
        assert "t1.pddl" in shared["current_batch"]["solvable"]
        assert "t2.pddl" in shared["current_batch"]["solvable"]       # proved task kept
        assert (pool / "t1.pddl").exists()
        assert shared["executed_frontier"] == {"batches": ["b"], "denominator": 2, "validated": 2, "resource": 0}
        assert shared["proved_frontier"] == {"batches": ["b"], "denominator": 2, "proved": 1, "resource": 1}

    def test_prove_out_of_states_category_is_resource_not_counterexample(self, shared: dict[str, Any], monkeypatch: pytest.MonkeyPatch) -> None:
        pool = _seed_pool(shared)
        pstates: list[int] = []

        def fake_prove(*a: Any, **k: Any):
            if Path(k["problem_file"]).name != "t1.pddl":
                return _pr("success")
            pstates.append(k["max_num_states"])
            return {
                "primary": {
                    "successful": False,
                    "category": "OUT_OF_STATES",
                    "failure_category": "OUT_OF_STATES",
                    "task_statuses": [{"task": "t1.pddl", "status": "OUT_OF_STATES"}],
                },
                "items": [{"task": "t1.pddl", "failure_category": "OUT_OF_STATES"}],
            }

        _patch_runir(monkeypatch, lambda *a, **k: _ex(True) if k["args"]["universal"] is False else fake_prove(**k["args"]))
        v = run_validation(shared, side="generator", phase_label="generator:validation")

        assert pstates == [shared["config"].validation_max_num_states]
        assert v.solved
        assert not v.counterexample
        assert "t1.pddl" in shared["current_batch"]["solvable"]
        assert "t2.pddl" in shared["current_batch"]["solvable"]
        assert (pool / "t1.pddl").exists()
        log = shared["paths"].run_log.read_text(encoding="utf-8")
        assert "proof counterexamples" not in log
        assert "proof counterexamples" not in log
        assert "bumping states" not in log


def _build_ws(tmp_path: Path, side: Any):
    from lgp.runtime.workspace import build_workspace
    dom = tmp_path / "domain.pddl"
    dom.write_text("(define (domain d))")
    return build_workspace(
        side=side, output_dir=tmp_path / f"out_{side}", python="python",
        domain_pddl=dom, problem_dir=None, problem_names=[],
        current_sketch="(:sketch (:features) (:rules))", domain_name="gripper",
        trial_state_budget=1000,
        prove_max_time_s=180.0,
        validation_num_rollouts=5,
        execute_max_time_s=30.0,
    )


def test_workspace_prove_sh_wall_is_bounded(tmp_path: Path) -> None:
    """The agent's own ./prove.sh must use the bounded prove_max_time_s, not an unbounded wall."""
    txt = (_build_ws(tmp_path, "adversary") / "prove.sh").read_text()
    assert "lgp.runtime.runir_cli" in txt
    assert "find-solution" in txt and '"universal":True' in txt
    assert '"num_rollouts":5' in txt
    assert "max_time_seconds" in txt and "180" in txt
    assert "1000000000" not in txt


def test_workspace_copies_deadend_classifier_and_scripts_use_workspace_path(tmp_path: Path) -> None:
    from lgp.runtime.workspace import WORKSPACE_UNSOLVABILITY_CLASSIFIER, build_workspace

    dom = tmp_path / "domain.pddl"
    dom.write_text("(define (domain d))", encoding="utf-8")
    classifier = tmp_path / "classifier.txt"
    classifier.write_text("(:classifier (:symbol c) (:features) (:expression (or)))\n", encoding="utf-8")

    ws = build_workspace(
        side="generator", output_dir=tmp_path / "out", python="python",
        domain_pddl=dom, problem_dir=None, problem_names=[],
        current_sketch="(:sketch (:features) (:rules))", domain_name="gripper",
        trial_state_budget=1000,
        prove_max_time_s=180.0,
        validation_num_rollouts=5,
        execute_max_time_s=30.0,
        unsolvability_classifier_file=str(classifier),
    )

    copied = ws / WORKSPACE_UNSOLVABILITY_CLASSIFIER
    assert copied.read_text(encoding="utf-8") == classifier.read_text(encoding="utf-8")
    assert str(classifier) not in (ws / "execute.sh").read_text(encoding="utf-8")
    assert str(classifier) not in (ws / "prove.sh").read_text(encoding="utf-8")
    assert WORKSPACE_UNSOLVABILITY_CLASSIFIER in (ws / "execute.sh").read_text(encoding="utf-8")
    assert WORKSPACE_UNSOLVABILITY_CLASSIFIER in (ws / "prove.sh").read_text(encoding="utf-8")


def test_workspace_has_execute_first_self_check(tmp_path: Path) -> None:
    """Both sides get an ./execute.sh (cheap, ~5 traces) mirroring the orchestrator's execute gate."""
    for side in ("generator", "adversary"):
        ws = _build_ws(tmp_path, side)
        ex = ws / "execute.sh"
        assert ex.exists(), f"{side} missing execute.sh"
        txt = ex.read_text()
        assert "lgp.runtime.runir_cli" in txt
        assert "find-solution" in txt and '"universal":False' in txt
        assert "num_rollouts" in txt and "5" in txt and "max_time" in txt and "30" in txt
        assert "output_dir" in txt and "exec_checks" in txt
        assert "include_hstar" not in txt
        assert "include_hlmcut" not in txt
        assert "max_open_state_counterexamples" not in txt
    # common + role-specific scripts still present
    assert (_build_ws(tmp_path, "generator") / "check.sh").exists()
    assert (_build_ws(tmp_path, "adversary") / "check.sh").exists()
    assert (_build_ws(tmp_path, "adversary") / "benchmark.sh").exists()
    benchmark = (_build_ws(tmp_path, "adversary") / "benchmark.sh").read_text(encoding="utf-8")
    plan = (_build_ws(tmp_path, "adversary") / "plan.sh").read_text(encoding="utf-8")
    assert "generate_benchmark_tasks" in benchmark
    assert "find_satisficing_plan_result" in benchmark
    assert "PYTYR_MCP_BENCHMARK_ROOT" not in benchmark
    assert "planning-benchmarks" not in benchmark
    assert "find_satisficing_plan_result" in plan


def test_check_script_allocates_result_artifacts_without_overwrite(tmp_path: Path) -> None:
    ws = _build_ws(tmp_path, "generator")
    (ws.parent / "cycle_001" / "refinement_001" / "propose").mkdir(parents=True)
    (ws / ".current_cycle").write_text("cycle_001\n", encoding="utf-8")
    (ws / ".current_refinement").write_text("refinement_001\n", encoding="utf-8")
    (ws / ".current_node").write_text("propose\n", encoding="utf-8")
    checks = ws.parent / "cycle_001" / "refinement_001" / "propose" / "checks"
    checks.mkdir(exist_ok=True)
    old = checks / "check_001"
    old.mkdir()
    (old / "result.json").write_text("old\n", encoding="utf-8")
    fake_bin = tmp_path / "bin"
    fake_bin.mkdir()
    fake = fake_bin / "python"
    fake.write_text(
        """#!/usr/bin/env bash
out=""
while [ "$#" -gt 0 ]; do
  if [ "$1" = "--result-json" ]; then shift; out="$1"; fi
  shift || true
done
echo '{"primary":{"successful":true}}' > "$out"
cat "$out"
""",
        encoding="utf-8",
    )
    fake.chmod(0o755)

    proc = subprocess.run(
        ["bash", "./check.sh"],
        cwd=ws,
        env={"PATH": f"{fake_bin}:{os.environ.get('PATH', '')}"},
        text=True,
        capture_output=True,
        check=True,
    )

    created = checks / "check_002"
    assert old.joinpath("result.json").read_text(encoding="utf-8") == "old\n"
    assert created.joinpath("policy.txt").is_file()
    assert created.joinpath("result.json").read_text(encoding="utf-8") == '{"primary":{"successful":true}}\n'
    assert '{"primary":{"successful":true}}' in created.joinpath("stdout.txt").read_text(encoding="utf-8")
    assert created.joinpath("stderr.txt").read_text(encoding="utf-8") == ""
    assert '{"primary":{"successful":true}}' in proc.stdout


def test_proposal_prompt_includes_sketch_path_and_raw_counterexample_paths(tmp_path: Path) -> None:
    ws = tmp_path / "workspace"
    ws.mkdir()
    shared = {
        "config": RunConfig(
            "gripper",
            solution_witness=True,
            witness_trace=True,
            plan_trace=True,
            successors=True,
        ),
        "generator": {
            "ws": ws,
            "last_ce_traces": "artifact_root=/tmp/run\nwitness_trace: failures/open_state-001/witness_trace.json",
        }
    }

    prompt = build_proposal_prompt(cast(Any, shared))

    assert "## Required Proposal Context" in prompt
    assert "## Current Policy Path" in prompt
    assert (ws / "policy.txt").as_posix() in prompt
    assert "## Current Counterexample Evidence" in prompt
    assert "failures/open_state-001/witness_trace.json" in prompt
    assert "read the named files before proposing" in prompt
    assert "solution-witness, witness-trace, successor, and plan-trace files" in prompt
    assert "Resolve [facts] pK aliases through dicts/atoms.*" in prompt
    assert "static atoms are listed in atoms.* but not repeated" in prompt
    assert "## PHASE: PROPOSE" in prompt


def test_agent_refinement_phases_write_sketch_begin(shared: dict[str, Any]) -> None:
    sketch = shared["paths"].output_dir / "candidate.sketch"
    sketch.write_text("(:sketch (:features) (:rules))\n", encoding="utf-8")
    shared["current_sketch_path"] = str(sketch)
    shared["generator"] = {}

    from lgp.runtime.shared import enter_phase

    enter_phase(shared, "generator:enter")
    enter_phase(shared, "generator:propose")
    shared["config"].generator_max_iters = 1
    propose = prepare_propose(cast(Any, shared))
    assert propose.allowed is True
    assert shared["generator_iters"] == 1
    assert propose.output_dir.joinpath("policy.begin.txt").read_text(encoding="utf-8") == "(:sketch (:features) (:rules))\n"

    blocked = prepare_propose(cast(Any, shared))
    assert blocked.allowed is False
    assert exec_propose(blocked) is None
    assert shared["generator_iters"] == 1
    assert shared["done_reason"] == "generator_cap"


def test_proposal_prompt_without_failure_still_requires_input_reading() -> None:
    shared: dict[str, Any] = {
        "config": RunConfig("gripper"),
        "generator": {},
    }

    prompt = build_proposal_prompt(cast(Any, shared))

    assert prompt.startswith("## Required Proposal Context")
    assert "## Current Policy Path" in prompt
    assert "## Initial Proposal" in prompt


def test_proposal_prompt_includes_deadend_classifier_only_when_configured(tmp_path: Path) -> None:
    classifier = tmp_path / "winner_classifier.txt"
    classifier.write_text("(:classifier (:symbol c) (:features) (:expression (or)))\n", encoding="utf-8")

    absent = build_proposal_prompt(cast(Any, {
        "generator": {},
        "config": RunConfig("gripper"),
    }))
    present = build_proposal_prompt(cast(Any, {
        "generator": {},
        "config": RunConfig("gripper", unsolvability_classifier_file=str(classifier)),
    }))

    assert "## Dead-End Classifier Path" not in absent
    assert "## Dead-End Classifier Path" in present
    assert "unsolvability_classifier.txt" in present
    assert classifier.as_posix() not in present
    assert "features may reveal useful" in present


def test_generator_propose_constants_pin_phase_names() -> None:
    assert PROPOSE_PHASE_LABEL == "generator:propose"
    assert PROPOSE_PHASE == "propose"


def test_generator_propose_node_uses_typed_shared_contract() -> None:
    from typing import get_type_hints

    from lgp.flow.contracts import GeneratorNodeShared, GeneratorScratch
    from lgp.flow.propose.node import GeneratorProposeNode
    from lgp.flow.propose.types import ProposePrep

    assert get_type_hints(GeneratorProposeNode.prep)["shared"] is GeneratorNodeShared
    assert get_type_hints(GeneratorProposeNode.post)["shared"] is GeneratorNodeShared
    assert get_type_hints(ProposePrep)["shared"] is GeneratorNodeShared
    assert "ws" in GeneratorScratch.__required_keys__
    assert "generator" in GeneratorNodeShared.__required_keys__



def test_generator_propose_node_delegates_to_runtime_module() -> None:
    import inspect

    import lgp.flow.propose.node as propose_node
    import lgp.flow.propose.runtime as propose_runtime

    assert hasattr(propose_runtime, "prepare_propose")
    assert hasattr(propose_runtime, "exec_propose")
    assert hasattr(propose_runtime, "post_propose")

    propose_source = inspect.getsource(propose_node)
    for forbidden in ("run_phase_agent", "extract_sketch", "write_sketch", "write_proposal_artifacts"):
        assert forbidden not in propose_source



def test_prompt_docs_live_with_flow_resources() -> None:
    root = Path(__file__).resolve().parents[1]
    assert (root / "src/lgp/flow/propose/prompts/PROPOSE.md").is_file()
    flow_docs = root / "src/lgp/flow/docs"
    assert sorted(p.name for p in flow_docs.glob("*.md")) == ["INPUT_FILES.md", "RULES.md", "SCOPE.md"]
    assert not (root / "src/lgp/runtime/docs").exists()



def test_plan_script_rejects_path_like_problem_names(tmp_path: Path) -> None:
    ws = _build_ws(tmp_path, "adversary")

    proc = subprocess.run(
        ["bash", "./plan.sh", "../domain.pddl"],
        cwd=ws,
        text=True,
        capture_output=True,
    )

    assert proc.returncode == 2
    assert "problem name must be a file in problems/" in proc.stderr
    assert not (ws / "plan_checks").exists()


def test_workspace_scripts_route_artifacts_to_active_output(tmp_path: Path) -> None:
    """Agent-facing helper scripts must not use transient or destructive scratch dirs."""
    forbidden = ("mktemp", "rm -rf", "/tmp", "mkdir -p exec_check\n", "d=\"exec_check\"")
    for side in ("generator", "adversary"):
        ws = _build_ws(tmp_path, side)
        scripts = sorted(ws.glob("*.sh"))
        assert scripts
        text = "\n".join(p.read_text() for p in scripts)
        for token in forbidden:
            assert token not in text
        assert "wc -l" not in text
        assert "ls -d " not in text
        assert "ls problems/bench_" not in text
        assert " | tee " not in text
        for stale in (
            "plan.out",
            "plan.err",
            "gen.out",
            "gen.err",
            "solv.out",
            "solv.err",
        ):
            assert stale not in text
        assert '--result-json "$d/result.json"' in text
        assert '>"$d/stdout.txt" 2>"$d/stderr.txt"' in text
        assert "exec_checks/run_" in text
        assert "plan_checks/run_" in text
        assert '"$work/plan_result.json"' in text
        assert '>"$work/plan_stdout.txt" 2>"$work/plan_stderr.txt"' in text
        check = (ws / "check.sh").read_text(encoding="utf-8")
        assert "checks/check_" in check
        assert '--result-json "$d/result.json"' in check
        assert '>"$d/stdout.txt" 2>"$d/stderr.txt"' in check
        assert 'mkdir "$d" 2>/dev/null' in check
        assert 'mkdir "$d" 2>/dev/null' in text
        assert 'mkdir "$work" 2>/dev/null' in text
        assert 'mkdir -p "$d"' not in text
        assert 'mkdir -p "$work"' not in text
        assert "runir-mcp/.venv" not in text
        assert "tyr-mcp/.venv" not in text
        assert "runir-mcp/.venv/bin/python" not in text
        assert "tyr-mcp/.venv/bin/python" not in text
        assert "-m pytyr_mcp.invoke" not in text
        assert "lgp.runtime.runir_cli" in text
        assert "pytyr-mcp-invoke" not in text
        assert "find_satisficing_plan_result" in text
        assert "lgp.runtime.runir_cli" in text
        if side == "adversary":
            assert "generated_batches" in text and "batch_" in text
            assert '"$work/gen_result.json"' in text
            assert '>"$work/gen_stdout.txt" 2>"$work/gen_stderr.txt"' in text
            assert '"$work/solv_result.json"' in text
            assert '>"$work/solv_stdout.txt" 2>"$work/solv_stderr.txt"' in text


def test_workspace_uses_direct_planning_api(tmp_path: Path) -> None:
    for side in ("generator", "adversary"):
        ws = _build_ws(tmp_path, side)
        text = "\n".join(script.read_text(encoding="utf-8") for script in ws.glob("*.sh"))
        assert "pytyr-mcp-invoke" not in text
        assert "pytyr_mcp.invoke" not in text
        assert "find_satisficing_plan_result" in text
        if side == "adversary":
            assert "generate_benchmark_tasks" in text


def _write_run_dir(run_dir: Path, *, fmt: str = "psv", dictionaries: tuple[str, ...] = ("features", "rules", "actions", "atoms"), witness_id: str = "open_state-001") -> None:
    """Materialize a per-task run directory: dictionaries under dicts/, artifacts under failures/<id>/."""
    run_dir.mkdir(parents=True, exist_ok=True)
    dicts_dir = run_dir / "dicts"
    dicts_dir.mkdir(parents=True, exist_ok=True)
    for name in dictionaries:
        (dicts_dir / f"{name}.{fmt}").write_text("id\n", encoding="utf-8")
    (run_dir / f"summary.{fmt}").write_text("id\n", encoding="utf-8")
    failure = run_dir / "failures" / witness_id
    failure.mkdir(parents=True, exist_ok=True)
    for kind in ("witness", "witness_trace", "successors", "plan_trace", "facts"):
        (failure / f"{kind}.{fmt}").write_text("x\n", encoding="utf-8")



def testrelativize_execute_result_paths_normalizes_plan_trace_path(tmp_path: Path) -> None:
    result: dict[str, Any] = {
        "artifacts": {},
        "items": [
            {
                "id": "open_state-001",
                "path": "failures/open_state-001/witness.psv",
                "witness_trace_path": "failures/open_state-001/witness_trace.psv",
                "successors_path": "failures/open_state-001/successors.psv",
                "plan_trace_path": "failures/open_state-001/plan_trace.psv",
            }
        ],
    }
    task_output_dir = tmp_path / "execute" / "p1"
    normalized = pe.relativize_execute_result_paths(cast(ToolResult, result), task_output_dir, tmp_path / "execute")

    assert "items" in normalized
    item = normalized["items"][0]
    assert item["path"] == (task_output_dir / "failures/open_state-001/witness.psv").resolve().as_posix()
    assert item["witness_trace_path"] == (task_output_dir / "failures/open_state-001/witness_trace.psv").resolve().as_posix()
    assert item["successors_path"] == (task_output_dir / "failures/open_state-001/successors.psv").resolve().as_posix()
    assert item["plan_trace_path"] == (task_output_dir / "failures/open_state-001/plan_trace.psv").resolve().as_posix()


def test_format_prove_traces_groups_by_dir_with_dictionaries(tmp_path: Path) -> None:
    from lgp.runtime.common import format_prove_traces

    run_dir = tmp_path / "execute" / "p1"
    _write_run_dir(run_dir)

    text = format_prove_traces(
        {
            "output_dir": str(tmp_path / "execute"),
            "items": [
                {
                    "id": "open_state-001",
                    "category": "open_state",
                    "task": "p1.pddl",
                    "path": str(run_dir / "failures/open_state-001/witness.psv"),
                    "witness_trace_path": str(run_dir / "failures/open_state-001/witness_trace.psv"),
                    "successors_path": str(run_dir / "failures/open_state-001/successors.psv"),
                    "plan_trace_path": str(run_dir / "failures/open_state-001/plan_trace.psv"),
                }
            ],
        },
    )

    assert f"## dir={run_dir.as_posix()}" in text
    assert "dictionaries: dicts/features.psv dicts/rules.psv dicts/actions.psv dicts/atoms.psv" in text
    assert "summary: summary.psv" in text
    assert "- open_state-001 category=open_state" in text
    assert "task=p1.pddl" in text
    # the shared failures/<id>/ dir is named once, then the (self-labeling) filenames
    assert "failures/open_state-001/: witness.psv witness_trace.psv successors.psv plan_trace.psv" in text
    assert str(run_dir / "failures") not in text  # no absolute witness path


@pytest.mark.parametrize(
    ("include_witness_trace", "include_successors", "include_plan_trace"),
    tuple(product((False, True), repeat=3)),
)
def test_format_prove_traces_filters_optional_agent_evidence(
    tmp_path: Path,
    include_successors: bool,
    include_witness_trace: bool,
    include_plan_trace: bool,
) -> None:
    from lgp.runtime.common import format_prove_traces

    run_dir = tmp_path / "execute" / "p1"
    _write_run_dir(run_dir)
    failure = run_dir / "failures" / "open_state-001"
    text = format_prove_traces(
        {
            "output_dir": str(tmp_path / "execute"),
            "items": [{
                "id": "open_state-001",
                "category": "open_state",
                "task": "p1.pddl",
                "path": str(failure / "witness.psv"),
                "witness_trace_path": str(failure / "witness_trace.psv"),
                "successors_path": str(failure / "successors.psv"),
                "plan_trace_path": str(failure / "plan_trace.psv"),
                "facts_path": str(failure / "facts.psv"),
            }],
        },
        include_successors=include_successors,
        include_witness_trace=include_witness_trace,
        include_plan_trace=include_plan_trace,
    )

    assert "witness.psv" in text
    assert ("witness_trace.psv" in text) is include_witness_trace
    assert ("reference witness traces" in text) is include_witness_trace
    assert "facts.psv" in text
    assert ("successors.psv" in text) is include_successors
    assert ("plan_trace.psv" in text) is include_plan_trace


def test_format_prove_traces_renders_task_only_counterexample() -> None:
    from lgp.runtime.common import format_prove_traces

    text = format_prove_traces(
        {"items": [{"task": "p1.pddl"}]},
        include_solution_witness=False,
        include_witness_trace=False,
        include_successors=False,
        include_plan_trace=False,
    )

    assert text == "- counterexample task=p1.pddl"


def test_format_prove_traces_accepts_witness_and_facts_paths(tmp_path: Path) -> None:
    from lgp.runtime.common import format_prove_traces

    run_dir = tmp_path / "prove" / "p1"
    _write_run_dir(run_dir)

    text = format_prove_traces(
        {
            "output_dir": str(tmp_path / "prove"),
            "items": [
                {
                    "id": "open_state-001",
                    "category": "open_state",
                    "task": "p1.pddl",
                    "witness_path": str(run_dir / "failures/open_state-001/witness.psv"),
                    "facts_path": str(run_dir / "failures/open_state-001/facts.psv"),
                }
            ],
        }
    )

    assert f"## dir={run_dir.as_posix()}" in text
    assert "dictionaries: dicts/features.psv dicts/rules.psv dicts/actions.psv dicts/atoms.psv" in text
    assert "Static atoms are listed in `dicts/atoms.*`; per-state `[facts]` rows list only fluent/derived pK aliases." in text
    assert "failures/open_state-001/: witness.psv facts.psv" in text
    assert str(run_dir / "failures") not in text


def test_format_prove_traces_includes_success_references(tmp_path: Path) -> None:
    from lgp.runtime.common import format_prove_traces

    run_dir = tmp_path / "execute" / "p1"
    _write_run_dir(run_dir)
    success = run_dir / "successes" / "success-001"
    success.mkdir(parents=True, exist_ok=True)
    (success / "witness_trace.psv").write_text("x\n", encoding="utf-8")

    text = format_prove_traces(
        {
            "output_dir": str(tmp_path / "execute"),
            "items": [
                {
                    "id": "open_state-001",
                    "category": "open_state",
                    "task": "p1.pddl",
                    "path": str(run_dir / "failures/open_state-001/witness.psv"),
                }
            ],
            "successes": [
                {
                    "kind": "success",
                    "id": "success-001",
                    "category": "success",
                    "task": "p1.pddl",
                    "witness_trace_path": str(success / "witness_trace.psv"),
                }
            ],
        },
        max_evidence_per_task=2,
    )

    assert "- success-001 category=success (successful reference; preserve this working behavior) task=p1.pddl" in text
    assert "successes/success-001/: witness_trace.psv" in text


def test_format_prove_traces_caps_prompt_evidence_with_success_fill(tmp_path: Path) -> None:
    from lgp.runtime.common import format_prove_traces

    run_dir = tmp_path / "execute" / "p1"
    _write_run_dir(run_dir)
    for idx in range(1, 4):
        success = run_dir / "successes" / f"success-{idx:03d}"
        success.mkdir(parents=True, exist_ok=True)
        (success / "witness_trace.psv").write_text("x\n", encoding="utf-8")

    text = format_prove_traces(
        {
            "output_dir": str(tmp_path / "execute"),
            "items": [
                {
                    "id": f"open_state-{idx:03d}",
                    "category": "open_state",
                    "path": str(run_dir / f"failures/open_state-{idx:03d}/witness.psv"),
                }
                for idx in range(1, 5)
            ],
            "successes": [
                {
                    "kind": "success",
                    "id": f"success-{idx:03d}",
                    "category": "success",
                    "witness_trace_path": str(run_dir / f"successes/success-{idx:03d}/witness_trace.psv"),
                }
                for idx in range(1, 4)
            ],
        },
        max_evidence_per_task=5,
    )

    assert "open_state-001" in text
    assert "open_state-004" in text
    assert "success-001" in text
    assert "success-002" not in text
    assert "success-003" not in text


def test_format_prove_traces_explicit_none_keeps_all_prompt_evidence(tmp_path: Path) -> None:
    from lgp.runtime.common import format_prove_traces

    run_dir = tmp_path / "execute" / "p1"
    _write_run_dir(run_dir)

    text = format_prove_traces(
        {
            "items": [
                {"id": f"open_state-{idx:03d}", "category": "open_state", "path": f"failures/open_state-{idx:03d}/witness.psv"}
                for idx in range(1, 7)
            ],
            "successes": [
                {"kind": "success", "id": "success-001", "category": "success", "witness_trace_path": "successes/success-001/witness_trace.psv"}
            ],
        },
        max_evidence_per_task=None,
    )

    assert "open_state-006" in text
    assert "success-001" in text


def test_format_prove_traces_honors_output_format_flag(tmp_path: Path) -> None:
    from lgp.runtime.common import format_prove_traces

    run_dir = tmp_path / "execute" / "p1"
    _write_run_dir(run_dir, fmt="md")

    text = format_prove_traces(
        {
            "output_dir": str(tmp_path / "execute"),
            "items": [
                {
                    "id": "open_state-001",
                    "category": "open_state",
                    "path": str(run_dir / "failures/open_state-001/witness.psv"),
                    "witness_trace_path": str(run_dir / "failures/open_state-001/witness_trace.psv"),
                }
            ],
        },
        output_format="md",
    )

    assert "dictionaries: dicts/features.md dicts/rules.md dicts/actions.md dicts/atoms.md" in text
    assert "summary: summary.md" in text
    assert "failures/open_state-001/: witness.md witness_trace.md" in text
    assert ".psv" not in text


def test_format_prove_traces_keeps_cycle_outside_task_cap() -> None:
    from lgp.runtime.common import format_prove_traces

    text = format_prove_traces(
        {
            "items": [
                {"id": "open_state-001", "category": "open_state", "path": "failures/open_state-001/witness.psv"},
                {"id": "open_state-002", "category": "open_state", "path": "failures/open_state-002/witness.psv"},
                {"id": "cycle-003", "category": "cycle", "path": "failures/cycle-003/witness.psv"},
            ]
        },
        max_evidence_per_task=2,
    )

    assert "open_state-001" in text
    assert "open_state-002" in text
    assert "cycle-003" in text


def test_format_prove_traces_can_omit_cycle_explicitly() -> None:
    from lgp.runtime.common import format_prove_traces

    text = format_prove_traces(
        {
            "items": [
                {"id": "open_state-001", "category": "open_state", "path": "failures/open_state-001/witness.psv"},
                {"id": "cycle-002", "category": "cycle", "path": "failures/cycle-002/witness.psv"},
            ]
        },
        max_evidence_per_task=1,
        include_cycle=False,
    )

    assert "open_state-001" in text
    assert "cycle-002" not in text


def test_format_prove_traces_omits_unresolvable_paths() -> None:
    from lgp.runtime.common import format_prove_traces

    text = format_prove_traces(
        {
            "output_dir": "/run/prove",
            "items": [
                {"id": "ok", "category": "open_state", "path": "failures/ok/witness.psv"},
                {"id": "bad-parent", "category": "open_state", "path": "../secret.psv"},
                {"id": "bad-shallow", "category": "open_state", "path": "/tmp/secret.psv"},
            ],
        },
        max_evidence_per_task=None,
    )

    # a witness must resolve to a run directory (>=3 deep); the others can't and are omitted
    assert "## dir=/run/prove" in text
    assert "failures/ok/: witness.psv" in text
    assert "../secret.psv" not in text
    assert "/tmp/secret.psv" not in text
    assert "- bad-parent category=open_state" in text
    assert "- bad-shallow category=open_state" in text


def test_adversary_benchmark_refinement_rejects_empty_problem_pool(monkeypatch: pytest.MonkeyPatch, shared: dict[str, Any]) -> None:
    node = AdversaryBenchmarkProposeNode()
    ws = shared["paths"].side_dir("adversary") / "workspace"
    (ws / "problems").mkdir(parents=True, exist_ok=True)
    (ws / "domain.pddl").write_text("(define (domain gripper))", encoding="utf-8")
    (ws / "policy.txt").write_text("", encoding="utf-8")
    shared["adversary"]["ws"] = ws

    def fake_run_phase_agent(*_args: Any, **_kwargs: Any) -> AgentResult:
        return AgentResult(
            "helper failed before adding problems\nVERDICT: PROBE",
            "raw",
            "prompt",
            "dry-run",
            None,
            0,
            0.1,
        )

    monkeypatch.setattr("lgp.flow.benchmark_refinement.runtime.run_phase_agent", fake_run_phase_agent)

    prep = node.prep(shared)
    node.exec(prep)
    assert node.post(shared, prep, None) == "retry"
    assert shared["current_batch"] is None
    assert shared["train_batches"] == []
    assert shared["benchmark_rejection"] == "adversary benchmark agent did not return JSON"
    assert shared["benchmark_proposal_history"][-1]["status"] == "rejected"
