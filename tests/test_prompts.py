"""Characterization tests for the agent-response parsers.

These pin the *current* behavior of the regex/balance parsers — including the
subtle "last match wins" rule that handles backends (e.g. codex) echoing the
prompt before the model's own answer.
"""

from __future__ import annotations

from pathlib import Path
from typing import cast
from lgp.flow import prompts as flow_prompts
from lgp.flow.contracts import GeneratorNodeShared
from lgp.flow.propose import prompts as propose_prompts
from lgp.keys import Keys
from lgp.runtime.config import RunConfig
from lgp.runtime.harness.prompts import (
    assemble_prompt,
    extract_json,
    extract_sketch,
    render_context,
)

SKETCH = "(:sketch (:features (:numerical n_balls)) (:rules))"


class TestExtractSketch:
    def test_fenced_sketch_lang(self) -> None:
        text = f"prose\n```sketch\n{SKETCH}\n```\nmore"
        assert extract_sketch(text) == SKETCH

    def test_fenced_lisp_and_scheme(self) -> None:
        assert extract_sketch(f"```lisp\n{SKETCH}\n```") == SKETCH
        assert extract_sketch(f"```scheme\n{SKETCH}\n```") == SKETCH

    def test_fenced_no_lang(self) -> None:
        assert extract_sketch(f"```\n{SKETCH}\n```") == SKETCH

    def test_multiline_nested_sketch_not_truncated(self) -> None:
        body = "(:sketch\n  (:features\n    (:numerical n_balls))\n  (:rules))"
        assert extract_sketch(f"```sketch\n{body}\n```") == body

    def test_bare_balanced_sexpr(self) -> None:
        text = f"here it is: {SKETCH} done"
        assert extract_sketch(text) == SKETCH

    def test_last_match_wins_fenced(self) -> None:
        # codex-echo: the prompt (with an example sketch) precedes the answer.
        first = "(:sketch (:features) (:rules))"
        text = f"```sketch\n{first}\n```\n...\n```sketch\n{SKETCH}\n```"
        assert extract_sketch(text) == SKETCH

    def test_unbalanced_tail_falls_back_to_earlier(self) -> None:
        good = "(:sketch (:features) (:rules))"
        # later occurrence is truncated (unbalanced); scanner falls back earlier.
        text = f"{good}\nthen a broken one: (:sketch (:features) (:rules"
        assert extract_sketch(text) == good

    def test_no_sketch_returns_none(self) -> None:
        assert extract_sketch("no policy here at all") is None


class TestExtractJson:
    def test_fenced_json(self) -> None:
        assert extract_json('```json\n{"a": 1}\n```') == '{"a": 1}'

    def test_nested_object_via_balance_scanner(self) -> None:
        text = 'prefix {"a": {"b": [1, 2]}, "c": 3} suffix'
        assert extract_json(text) == '{"a": {"b": [1, 2]}, "c": 3}'

    def test_brace_inside_string_is_ignored(self) -> None:
        text = '{"k": "a } b", "n": 1}'
        assert extract_json(text) == text

    def test_escaped_quote_in_string(self) -> None:
        text = '{"k": "she said \\"hi\\" }", "n": 1}'
        assert extract_json(text) == text

    def test_no_json_returns_none(self) -> None:
        assert extract_json("no object here") is None


class TestRenderAndAssemble:
    def test_fence_hint_applied(self) -> None:
        out = render_context({"domain.pddl": "(define x)", "__fence__": {"domain.pddl": "lisp"}})
        assert "## domain.pddl" in out
        assert "```lisp\n(define x)\n```" in out
        assert "__fence__" not in out

    def test_dict_value_pretty_printed(self) -> None:
        out = render_context({"plan": {"b": 2, "a": 1}})
        assert '"a": 1' in out and '"b": 2' in out  # json.dumps(sort_keys=True)

    def test_assemble_prompt_has_all_sections(self) -> None:
        out = assemble_prompt("probe", {"x": "y"}, "CONTRACT")
        for section in ("# Hard Rules", "# Phase Task", "# Injected Artifacts",
                        "# Output Contract", "CONTRACT"):
            assert section in out


def test_agent_prompts_are_declarative_and_contextual() -> None:
    combined = "\n".join([
        flow_prompts.build_generator_preamble(),
        flow_prompts.build_adversary_preamble(),
        flow_prompts.BENCHMARK,
    ])

    assert "Return one fenced JSON object" in combined
    assert "Latest Benchmark Artifacts" not in combined
    assert "Previous Benchmark Proposals" not in combined
    assert "Rejection From Previous Proposal" in combined
    assert "max_successful_benchmark_rounds" in combined
    assert "Do not run" in combined
    assert "call MCP" in combined
    assert "exec_checks/run_NNN/" not in combined
    assert "small accepted diagnostic batch" not in combined
    assert "Top goal: Generality" in combined
    assert "proves on the scaled training frontier and executes beyond it" in combined
    assert "Soft goal 1: Total syntactic feature complexity" in combined
    assert "sum of the DL constructor-node counts of all declared feature expressions" in combined
    assert "Bounded-step features are banned" in combined
    assert "0-step, 1-step, 2-step" in combined
    assert "\\title{Runir's General Policies Syntax and Semantics}" in combined
    assert "\\title{Runir's Description Logic Feature Syntax and Semantics}" in combined
    assert "Feature Declarations" not in combined
    assert "\\section{General Policies}" in combined
    assert "\\section{Concept Constructors}" in combined
    assert "\\section{Role Constructors}" in combined
    assert "# Runir policy syntax cheat-sheet" not in combined
    assert "\\documentclass" in combined
    assert "## STEP BACK AND REDESIGN" in flow_prompts.REDESIGN_NOTE
    assert "\\title{Runir's General Policies Syntax and Semantics}" in flow_prompts.REDESIGN_NOTE
    assert "\\title{Runir's Description Logic Feature Syntax and Semantics}" in flow_prompts.REDESIGN_NOTE

    policy_tex = (Path(__file__).resolve().parents[1] / "docs" / "policy-syntax-semantics.tex").read_text(encoding="utf-8")
    assert "\\textbf{Top goal: Generality}" in policy_tex
    assert "\\textbf{Soft goal 1: Total syntactic feature complexity}" in policy_tex


def test_scope_is_read_only_declarative_and_orchestrated() -> None:
    from lgp.runtime.harness.prompts import agentic_rules

    text = agentic_rules()
    assert "Read-only/declarative contract" in text
    assert "explicitly injected artifacts, and files or" in text
    assert "artifact roots explicitly named by the current prompt" in text
    assert "run helper scripts" in text
    assert "do not call MCP" in text
    assert "validation/checking" in text
    assert "Return the requested value" in text
    assert "If a prompt names domain or problem paths" in text
    assert "you must read them before proposing" in text
    assert "counterexample or artifact paths" in text
    assert "predicates, actions, arities, objects, initial facts" in text
    assert "literals determine valid features" in text
    assert "The orchestrator writes files" in text
    assert "runs every MCP tool" in text
    assert "Declarative outputs only" in text



def test_generator_proposal_prompt_omits_repeat_failure_feedback(tmp_path: Path) -> None:
    from lgp.flow.propose.prompts import build_proposal_prompt

    ws = tmp_path / "ws"
    ws.mkdir()
    prompt = build_proposal_prompt(cast(GeneratorNodeShared, {
        "config": RunConfig(
            domain_name="hiking_binary",
            solution_witness=True,
            witness_trace=True,
            plan_trace=True,
            successors=True,
        ),
        "generator": {
            "ws": ws,
            "last_ce_traces": "trace/path.psv",
            "repeat_failure_feedback": "## Repeat Failure\nDo not repeat previous local guard patch.",
        },
    }))

    assert "## Repeat-Failure Feedback" not in prompt
    assert "Do not repeat previous local guard patch." not in prompt
    assert "## Current Counterexample Evidence" in prompt
    assert "plan-trace files" in prompt
    assert "task-level route to a goal, not policy execution" in prompt
    assert "Resolve [facts] pK aliases through dicts/atoms.*" in prompt
    assert "static atoms are listed in atoms.* but not repeated" in prompt



def test_adversary_benchmark_prompt_tells_agent_to_read_current_policy_path(tmp_path: Path) -> None:
    sketch = tmp_path / "policy.end.txt"
    sketch.write_text("(:sketch (:features) (:rules))\n", encoding="utf-8")
    prompt = flow_prompts.build_benchmark({
        "config": RunConfig(domain_name="hiking_binary"),
        "adversary": {},
        "current_sketch_path": sketch,
        "generator_signature": "make_problem(seed: int) -> str",
        "benchmark_proposal_history": [],
        "proved_frontier": {},
        "adversary_round": 0,
    })

    assert "## Current Policy Path" in prompt
    assert sketch.as_posix() in prompt
    assert "read the current policy path" in prompt
    assert "previous proposal artifacts" not in prompt
    assert "Propose exactly 3 seedless base configuration(s)" in prompt
    assert "max_configs_this_round" not in prompt


def test_adversary_benchmark_prompt_includes_previous_task_outcome() -> None:
    prompt = flow_prompts.build_benchmark({
        "config": RunConfig(domain_name="hiking_binary"),
        "benchmark_proposal_history": [{
            "status": "solvable",
            "configs": [{"n": 2, "seed": 7}, {"n": 2, "seed": 8}],
            "solvable": ["probe.pddl"],
            "task_identities": {"probe.pddl": "DO_NOT_PROMPT_FULL_TASK"},
            "batch_file": "DO_NOT_PROMPT_BATCH_OUTCOME.json",
            "proposal_file": "DO_NOT_PROMPT_PROPOSAL.json",
            "error_file": "DO_NOT_PROMPT_ERROR.json",
        }],
        Keys.LAST_TASK_OUTCOME: {
            "attempt": 3,
            "adversary_round": 1,
            "configs": [{"n": 2, "seed": 7}],
            "solvable": ["probe.pddl"],
            "stage": "prove",
            "verified": True,
            "executed_frontier": {"denominator": 1, "validated": 1, "resource": 0},
            "proved_frontier": {"denominator": 1, "proved": 1, "resource": 0},
        },
    })

    assert "## Configuration History" in prompt
    assert "```psv\nn\n2\n```" in prompt
    assert "Immediately Previous Proposed Task Outcome" in prompt
    assert "attempt|adversary_round|status|stage|category|verified|solvable_tasks|rejected_tasks" in prompt
    assert "3|1||prove||T|1|0|1|1|0|1|1|0" in prompt
    assert "probe.pddl" not in prompt
    assert "DO_NOT_PROMPT_BATCH_OUTCOME" not in prompt
    assert "DO_NOT_PROMPT_PROPOSAL" not in prompt
    assert "DO_NOT_PROMPT_ERROR" not in prompt
    assert "Scale parameters only when scale is part of the failure" in prompt
    assert "not as a size progression" in prompt
    assert "DO_NOT_PROMPT_FULL_TASK" not in prompt



def test_adversary_benchmark_prompt_includes_generator_signature() -> None:
    prompt = flow_prompts.build_benchmark({
        "config": RunConfig(domain_name="hiking_binary"),
        "generator_signature": "make_problem(num_couples: int, num_cars: int, num_places: int, seed: int | None = None) -> str | None",
        "generator_source_path": "/tmp/generator.py",
        "generator_source": "def make_problem(num_couples, num_cars, num_places):\n    if num_cars < num_couples + 1:\n        return None\n",
        "benchmark_proposal_history": [],
        "proved_frontier": {},
        "adversary_round": 0,
    })

    assert "Generator Signature" in prompt
    assert "num_couples" in prompt
    assert "Do not invent aliases" in prompt
    assert "Generator Source" in prompt
    assert "num_cars < num_couples + 1" in prompt
    assert "return None" in prompt


def test_adversary_benchmark_prompt_includes_only_promoted_workspace_problem_paths(tmp_path: Path) -> None:
    domain = tmp_path / "domain.pddl"
    domain.write_text("(define (domain hiking))", encoding="utf-8")
    problem_dir = tmp_path / "problems"
    problem_dir.mkdir()
    (problem_dir / "p1.pddl").write_text("(define (problem p1))", encoding="utf-8")
    (problem_dir / "p2.pddl").write_text("(define (problem p2))", encoding="utf-8")
    workspace = tmp_path / "adversary" / "workspace"
    workspace_problems = workspace / "problems"
    workspace_problems.mkdir(parents=True)
    (workspace / "domain.pddl").write_text(domain.read_text(encoding="utf-8"), encoding="utf-8")
    promoted = workspace_problems / "promoted.pddl"
    promoted.write_text("(define (problem promoted))", encoding="utf-8")

    prompt = flow_prompts.build_benchmark({
        "config": RunConfig(domain_name="hiking_binary"),
        "paths": type("Paths", (), {"domain_pddl": domain})(),
        "adversary": {"ws": workspace},
        "generator_signature": "make_problem(num_couples: int, num_cars: int, num_places: int) -> str",
        "benchmark_proposal_history": [],
        "proved_frontier": {},
        "adversary_round": 0,
        "current_batch": {
            "name": "b",
            "dir": str(problem_dir),
            "solvable": ["p1.pddl", "p2.pddl"],
            "unsolvable": [],
            "configs": [{"num_couples": 1}],
            "status": "solvable",
        },
        "train_batches": [],
    })

    assert "Input File Paths" not in prompt
    assert str(workspace / "domain.pddl") in prompt
    assert str(promoted) in prompt
    assert str(problem_dir / "p1.pddl") not in prompt
    assert str(problem_dir / "p2.pddl") not in prompt
    assert "Input File Contract" in prompt
    assert "must read the domain file and every listed problem file" in prompt
    assert "available predicates" in prompt
    assert "goal literals" in prompt
    assert "(define (problem p1))" not in prompt



def test_generator_proposal_prompt_carries_runir_artifact_paths_without_raw_tables(tmp_path: Path) -> None:
    ws = tmp_path / "ws"
    ws.mkdir()
    (ws / "policy.txt").write_text(SKETCH, encoding="utf-8")
    traces = (
        f"artifact_root={tmp_path / 'runir'}\n"
        f"## dir={tmp_path / 'runir'}\n"
        "dictionaries: dicts/actions.psv dicts/atoms.psv\n"
        "summary: summary.psv\n"
        "- open_state-001 category=open_state task=test-1.pddl\n"
        "    failures/open_state-001/: witness.psv witness_trace.psv successors.psv plan_trace.psv"
    )

    prompt = propose_prompts.build_proposal_prompt(cast(GeneratorNodeShared, {
        "generator": {"ws": ws.as_posix(), "last_ce_traces": traces},
        "config": RunConfig(
            domain_name="gripper",
            solution_witness=True,
            witness_trace=True,
            plan_trace=True,
            successors=True,
        ),
    }))

    assert "## Current Counterexample Evidence" in prompt
    assert "artifact_root=" in prompt
    assert "dicts/actions.psv dicts/atoms.psv" in prompt
    assert "failures/open_state-001/: witness.psv witness_trace.psv successors.psv plan_trace.psv" in prompt
    assert "plan_trace files as FF planner evidence" in prompt
    assert "Use witness_trace contents" in prompt
    assert "[state]" not in prompt
    assert "id|flags" not in prompt


def test_generator_proposal_prompt_hides_disabled_evidence_guidance(tmp_path: Path) -> None:
    ws = tmp_path / "ws"
    ws.mkdir()
    run_dir = tmp_path / "runir" / "task"
    failure_dir = run_dir / "failures" / "open_state-001"
    markers: dict[str, tuple[str, ...]] = {
        "solution": (
            "SOLUTION_PATH_MARKER",
            "SOLUTION_WITNESS_MARKER",
            "SOLUTION_FACTS_MARKER",
        ),
        "witness_trace": ("WITNESS_TRACE_MARKER",),
        "successors": ("SUCCESSORS_MARKER",),
        "plan_trace": ("PLAN_TRACE_MARKER",),
    }
    result = {
        "output_dir": str(run_dir),
        "items": [{
            "id": "open_state-001",
            "category": "open_state",
            "status": "failure",
            "task": "counterexample-task.pddl",
            "path": str(failure_dir / f"{markers['solution'][0]}.psv"),
            "witness_path": str(failure_dir / f"{markers['solution'][1]}.psv"),
            "facts_path": str(failure_dir / f"{markers['solution'][2]}.psv"),
            "witness_trace_path": str(
                failure_dir / f"{markers['witness_trace'][0]}.psv"
            ),
            "successors_path": str(
                failure_dir / f"{markers['successors'][0]}.psv"
            ),
            "plan_trace_path": str(
                failure_dir / f"{markers['plan_trace'][0]}.psv"
            ),
        }],
    }

    def render(
        config: RunConfig, last_result: dict[str, object] | None = None
    ) -> str:
        return propose_prompts.build_proposal_prompt(cast(GeneratorNodeShared, {
            "generator": {
                "ws": ws,
                "last_ce_traces": "RAW_STALE_MARKER",
                "last_ce_result": result if last_result is None else last_result,
            },
            "config": config,
        }))

    prompts = {
        "solution": render(RunConfig("gripper", solution_witness=True)),
        "witness_trace": render(RunConfig("gripper", witness_trace=True)),
        "successors": render(RunConfig("gripper", successors=True)),
        "plan_trace": render(RunConfig("gripper", plan_trace=True)),
    }
    all_off = render(
        RunConfig("gripper"),
        {
            "primary": {"category": "open_state", "status": "failure"},
            "observation": {"fingerprint": {"category": "open_state"}},
            "artifacts": {"result_json": str(run_dir / "result.json")},
            "items": [{"task": "counterexample-task.pddl"}],
        },
    )

    for enabled_family, prompt in prompts.items():
        assert "RAW_STALE_MARKER" not in prompt
        for family, family_markers in markers.items():
            for marker in family_markers:
                assert (marker in prompt) is (family == enabled_family)
    for family_markers in markers.values():
        assert all(marker not in all_off for marker in family_markers)
    assert "RAW_STALE_MARKER" not in all_off
    assert "counterexample-task.pddl" in all_off
    assert "- counterexample task=counterexample-task.pddl" in all_off
    assert "category=open_state" not in all_off
    assert "status=failure" not in all_off
    assert "open_state-001" not in all_off
    assert "result.json" not in all_off
    assert "Use the counterexample task below." in all_off
    assert "Use the counterexample task, category, and status below." not in all_off
    assert "artifact_root=" not in all_off
    assert "## Current Counterexamples" in all_off
    for disabled_name in (
        "solution-witness",
        "witness_trace",
        "successor",
        "plan_trace",
    ):
        assert disabled_name not in all_off
