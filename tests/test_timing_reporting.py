"""Deterministic timing attribution and terminal report tests."""

from __future__ import annotations

from itertools import product
from types import SimpleNamespace
from typing import Any, cast

import pytest
from pyrunir_mcp.keys import Keys as RunirKeys

from lgp.keys import Keys
from lgp.runtime import timing
from lgp.runtime.config import RunConfig
from lgp.runtime.reporting import render_summary
from lgp.runtime.shared import collect_metrics, write_result


def test_timing_snapshot_attributes_agentic_non_agentic_and_shared(monkeypatch: pytest.MonkeyPatch) -> None:
    clock = iter((2.0, 3.0, 5.0, 9.0, 10.0))
    monkeypatch.setattr(timing.time, "monotonic", lambda: next(clock))
    shared: dict[str, Any] = {
        "started_at": 0.0,
        "current_phase": "init",
        Keys.TIMING_STATE: timing.init_timing(0.0),
    }

    timing.transition_phase(shared)
    shared["current_phase"] = "generator:propose"
    with timing.agent_timer(shared, "generator"):
        pass
    timing.transition_phase(shared)
    shared["current_phase"] = "adversary:prove"
    snapshot = timing.snapshot_timing(shared)

    assert snapshot[Keys.GENERATOR] == {
        Keys.AGENTIC_S: 2.0,
        Keys.NON_AGENTIC_S: 5.0,
        Keys.TOTAL_S: 7.0,
        Keys.N_AGENT_CALLS: 1,
    }
    assert snapshot[Keys.ADVERSARY] == {
        Keys.AGENTIC_S: 0.0,
        Keys.NON_AGENTIC_S: 1.0,
        Keys.TOTAL_S: 1.0,
        Keys.N_AGENT_CALLS: 0,
    }
    assert snapshot[Keys.SHARED] == {Keys.NON_AGENTIC_S: 2.0, Keys.TOTAL_S: 2.0}
    aggregate = snapshot[Keys.AGGREGATE]
    assert aggregate[Keys.TOTAL_S] == 10.0
    assert aggregate[Keys.AGENTIC_S] == 2.0
    assert aggregate[Keys.NON_AGENTIC_S] == 8.0
    assert (
        snapshot[Keys.GENERATOR][Keys.TOTAL_S]
        + snapshot[Keys.ADVERSARY][Keys.TOTAL_S]
        + snapshot[Keys.SHARED][Keys.TOTAL_S]
        == aggregate[Keys.TOTAL_S]
    )


def test_fractional_timing_snapshot_uses_rounded_residuals(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(timing.time, "monotonic", lambda: 1.005)
    state = timing.init_timing(0.0)
    state.phase_total_s[Keys.GENERATOR] = 0.335
    state.phase_total_s[Keys.ADVERSARY] = 0.335
    state.agentic_s[Keys.GENERATOR] = 0.115
    state.agentic_s[Keys.ADVERSARY] = 0.115
    shared: dict[str, Any] = {
        "started_at": 0.0,
        "current_phase": "finalize",
        Keys.TIMING_STATE: state,
    }

    snapshot = timing.snapshot_timing(shared)
    generator = snapshot[Keys.GENERATOR]
    adversary = snapshot[Keys.ADVERSARY]
    aggregate = snapshot[Keys.AGGREGATE]

    assert round(
        float(generator[Keys.AGENTIC_S]) + float(generator[Keys.NON_AGENTIC_S]),
        2,
    ) == generator[Keys.TOTAL_S]
    assert round(
        float(adversary[Keys.AGENTIC_S]) + float(adversary[Keys.NON_AGENTIC_S]),
        2,
    ) == adversary[Keys.TOTAL_S]
    assert round(
        float(generator[Keys.TOTAL_S])
        + float(adversary[Keys.TOTAL_S])
        + float(snapshot[Keys.SHARED][Keys.TOTAL_S]),
        2,
    ) == aggregate[Keys.TOTAL_S]
    assert round(
        float(aggregate[Keys.AGENTIC_S]) + float(aggregate[Keys.NON_AGENTIC_S]),
        2,
    ) == aggregate[Keys.TOTAL_S]


def test_failed_agent_call_is_counted_in_finally(monkeypatch: pytest.MonkeyPatch) -> None:
    clock = iter((1.0, 4.0, 5.0))
    monkeypatch.setattr(timing.time, "monotonic", lambda: next(clock))
    shared: dict[str, Any] = {
        "started_at": 0.0,
        "current_phase": "generator:propose",
        Keys.TIMING_STATE: timing.init_timing(0.0),
    }

    with pytest.raises(RuntimeError, match="failed"):
        with timing.agent_timer(shared, "generator"):
            raise RuntimeError("failed")

    generator = timing.snapshot_timing(shared)[Keys.GENERATOR]
    assert generator[Keys.N_AGENT_CALLS] == 1
    assert generator[Keys.AGENTIC_S] == 3.0
    assert generator[Keys.NON_AGENTIC_S] == 2.0


def test_summary_has_exactly_five_metric_value_tables() -> None:
    timings: timing.Timings = {
        Keys.GENERATOR: {Keys.AGENTIC_S: 1.0, Keys.NON_AGENTIC_S: 2.0, Keys.TOTAL_S: 3.0, Keys.N_AGENT_CALLS: 1},
        Keys.ADVERSARY: {Keys.AGENTIC_S: 4.0, Keys.NON_AGENTIC_S: 5.0, Keys.TOTAL_S: 9.0, Keys.N_AGENT_CALLS: 2},
        Keys.SHARED: {Keys.NON_AGENTIC_S: 1.0, Keys.TOTAL_S: 1.0},
        Keys.AGGREGATE: {Keys.AGENTIC_S: 5.0, Keys.NON_AGENTIC_S: 8.0, Keys.TOTAL_S: 13.0, Keys.N_AGENT_CALLS: 3},
    }
    shared: dict[str, Any] = {
        "paths": SimpleNamespace(run_id="run-1"),
        Keys.TIMINGS: timings,
        "config": RunConfig("blocks_3"),
        "domain_name": "blocks_3",
        "done_reason": "success",
        Keys.WINNER_SKETCH: "/tmp/winner_policy.txt",
        Keys.SKETCH_INDEX: 4,
        Keys.FINAL_METRICS: {
            Keys.N_FEATURES: 2,
            Keys.N_BOOLEAN_FEATURES: 1,
            Keys.N_NUMERICAL_FEATURES: 1,
            Keys.FEATURE_COMPLEXITY_MAX: 3,
            Keys.FEATURE_COMPLEXITY_SUM: 5,
            Keys.N_RULES: 6,
        },
        Keys.PROVED_FRONTIER: {"proved": 4, "denominator": 4, "resource": 1},
        Keys.EXECUTED_FRONTIER: {"validated": 5, "denominator": 5, "resource": 0},
        Keys.GENERATOR_ITERS: 7,
        Keys.ADVERSARY_ITERS: 8,
        Keys.N_PROPOSED_CONFIGS: 1,
        Keys.N_SEEDS_ATTEMPTED: 2,
        Keys.N_INVALID_PROBES: 3,
        Keys.N_SOLVABILITY_REJECTED_PROBES: 4,
        Keys.N_SOLVABLE_PROBES: 5,
        Keys.N_EXECUTED_PROBES: 6,
        Keys.N_EXECUTION_COUNTEREXAMPLES: 7,
        Keys.N_PROOF_COUNTEREXAMPLES: 8,
        Keys.N_PROMOTED_TASKS: 9,
        Keys.N_PASSING_UNPROMOTED_PROBES: 10,
        Keys.N_RESOURCE_LIMITED_PROBES: 11,
        Keys.N_SKIPPED_AFTER_CAP_PROBES: 12,
        Keys.N_SKIPPED_AFTER_UNVERIFIABLE_CAP_PROBES: 14,
        Keys.N_UNIQUE_LEARNING_POOL_TASKS: 13,
        Keys.GAN_ROUND: 2,
        Keys.NODE_STEPS: 30,
        "train_batches": [{}, {}],
    }

    summary = render_summary(shared, timings)

    assert summary.count("| Metric | Value |") == 5
    assert [
        heading
        for heading in (
            "## Generator",
            "## Adversary",
            "## Aggregate",
            "## Ablation",
            "## Winner",
        )
        if heading in summary
    ] == [
        "## Generator",
        "## Adversary",
        "## Aggregate",
        "## Ablation",
        "## Winner",
    ]
    ablation_table = summary.split("## Ablation\n\n", 1)[1].split(
        "\n\n## Winner", 1
    )[0]
    assert "| Witness trace | Disabled |" in ablation_table
    assert "| Plan trace | Disabled |" in ablation_table
    assert "| Successor tables | Disabled |" in ablation_table
    non_winner_tables = summary.split("## Winner\n\n", 1)[0]
    winner_table = summary.split("## Winner\n\n", 1)[1]
    winner_rows = (
        "| Artifact | winner_policy.txt |",
        "| Artifact index | 4 |",
        "| Proved tasks | 4/4 |",
        "| Proof resource-limited tasks | 1 |",
        "| Executed tasks | 5/5 |",
        "| Execution resource-limited tasks | 0 |",
        "| Executed probes | 6 |",
        "| Execution counterexamples | 7 |",
        "| Proof counterexamples | 8 |",
        "| Passing unpromoted probes | 10 |",
        "| Resource-limited probes | 11 |",
        "| Features | 2 |",
        "| Boolean features | 1 |",
        "| Numerical features | 1 |",
        "| Maximum feature complexity | 3 |",
        "| Total feature complexity | 5 |",
        "| Rules | 6 |",
    )
    for row in winner_rows:
        assert row not in non_winner_tables
        assert row in winner_table
    assert [winner_table.index(row) for row in winner_rows] == sorted(
        winner_table.index(row) for row in winner_rows
    )
    for row in (
        "| Configuration hypotheses proposed | 1 |",
        "| Task-generation seeds attempted | 2 |",
        "| Invalid generated probes | 3 |",
        "| Solvability-rejected probes | 4 |",
        "| Solvable probes | 5 |",
        "| Promoted tasks | 9 |",
        "| Skipped after counterexample cap | 12 |",
        "| Skipped after unverifiable-task cap | 14 |",
        "| Unique learning-pool tasks | 13 |",
    ):
        assert row in non_winner_tables
        assert row not in winner_table

    assert "| Iterations | 7 |" in summary
    assert collect_metrics(shared)[Keys.GENERATOR_ITERS] == 7
    assert "| Iterations | 8 |" in summary
    assert collect_metrics(shared)[Keys.ADVERSARY_ITERS] == 8
    assert "| Total wall time | 13.00 s |" in summary
    assert "table_row" not in summary
    assert "\\\\" not in summary


@pytest.mark.parametrize(
    ("witness_trace", "plan_trace", "successors"),
    tuple(product((False, True), repeat=3)),
)
def test_ablation_table_and_metrics_cover_all_combinations(
    shared: dict[str, Any],
    witness_trace: bool,
    plan_trace: bool,
    successors: bool,
) -> None:
    config = shared["config"]
    config.witness_trace = witness_trace
    config.plan_trace = plan_trace
    config.successors = successors
    timings = timing.snapshot_timing(shared)

    summary = render_summary(shared, timings)
    ablation_table = summary.split("## Ablation\n\n", 1)[1].split(
        "\n\n## Winner", 1
    )[0]
    expected_rows = {
        "Solution witness": False,
        "Witness trace": witness_trace,
        "Plan trace": plan_trace,
        "Successor tables": successors,
    }
    for label, enabled in expected_rows.items():
        status = "Enabled" if enabled else "Disabled"
        assert f"| {label} | {status} |" in ablation_table

    metrics = collect_metrics(shared)
    assert metrics[Keys.ABLATION] == {
        RunirKeys.SOLUTION_WITNESS: False,
        RunirKeys.WITNESS_TRACE: witness_trace,
        RunirKeys.PLAN_TRACE: plan_trace,
        RunirKeys.SUCCESSORS: successors,
    }


def test_solution_witness_ablation_is_reported(shared: dict[str, Any]) -> None:
    shared["config"].solution_witness = True

    summary = render_summary(shared, timing.snapshot_timing(shared))

    assert "| Solution witness | Enabled |" in summary
    assert collect_metrics(shared)[Keys.ABLATION][RunirKeys.SOLUTION_WITNESS] is True


def test_write_result_serializes_one_timing_snapshot_and_no_tex(shared: dict[str, Any]) -> None:
    shared["done_reason"] = "success"
    shared[Keys.WINNER_SKETCH] = "/tmp/winner_policy.txt"
    shared[Keys.FINAL_METRICS] = {
        Keys.N_FEATURES: 0,
        Keys.N_BOOLEAN_FEATURES: 0,
        Keys.N_NUMERICAL_FEATURES: 0,
        Keys.FEATURE_COMPLEXITY_MAX: 0,
        Keys.FEATURE_COMPLEXITY_SUM: 0,
        Keys.N_RULES: 0,
    }

    result = write_result(shared, None)

    metrics = result[Keys.METRICS]
    assert isinstance(metrics, dict)
    timings = cast(timing.Timings, metrics[Keys.TIMINGS])
    assert result[Keys.ELAPSED_S] == timings[Keys.AGGREGATE][Keys.TOTAL_S]
    assert metrics[Keys.WINNER_SKETCH] == "winner_policy.txt"
    assert Keys.TIMINGS not in result
    summary = (shared["paths"].finalize_dir / "summary.md").read_text(encoding="utf-8")
    assert summary.count("| Metric | Value |") == 5
    assert not (shared["paths"].finalize_dir / "table_row.tex").exists()
    assert "final_row" not in shared["paths"].result_json.read_text(encoding="utf-8")
