"""Human-readable terminal summary tables."""

from __future__ import annotations

from pathlib import Path
from typing import Any, cast

from lgp.keys import Keys
from lgp.runtime.timing import TimingValue, Timings


def _cell(value: object) -> str:
    if value is None or value == "":
        return "Not available"
    return str(value).replace("|", "\\|").replace("\n", " ")


def _seconds(value: TimingValue) -> str:
    return f"{float(value or 0.0):.2f} s"


def _table(rows: list[tuple[str, object]]) -> str:
    lines = ["| Metric | Value |", "| --- | --- |"]
    lines.extend(f"| {_cell(metric)} | {_cell(value)} |" for metric, value in rows)
    return "\n".join(lines)


def _enabled(value: bool) -> str:
    return "Enabled" if value else "Disabled"


def render_summary(shared: dict[str, Any], timings: Timings) -> str:
    metrics_value = shared.get(Keys.FINAL_METRICS)
    metrics = cast(dict[str, object], metrics_value) if isinstance(metrics_value, dict) else {}
    winner = shared.get(Keys.WINNER_SKETCH)
    if isinstance(winner, (str, Path)):
        winner = Path(winner).name
    proved_value = shared.get(Keys.PROVED_FRONTIER)
    proved = cast(dict[str, object], proved_value) if isinstance(proved_value, dict) else {}
    executed_value = shared.get(Keys.EXECUTED_FRONTIER)
    executed = cast(dict[str, object], executed_value) if isinstance(executed_value, dict) else {}
    generator = timings[Keys.GENERATOR]
    adversary = timings[Keys.ADVERSARY]
    aggregate = timings[Keys.AGGREGATE]
    shared_timing = timings[Keys.SHARED]

    generator_rows: list[tuple[str, object]] = [
        ("Iterations", shared.get(Keys.GENERATOR_ITERS, 0)),
        ("Agent calls", generator[Keys.N_AGENT_CALLS]),
        ("Agentic wall time", _seconds(generator[Keys.AGENTIC_S])),
        ("Non-agentic wall time", _seconds(generator[Keys.NON_AGENTIC_S])),
        ("Total wall time", _seconds(generator[Keys.TOTAL_S])),
    ]
    adversary_rows: list[tuple[str, object]] = [
        ("Configuration hypotheses proposed", shared.get(Keys.N_PROPOSED_CONFIGS, 0)),
        ("Task-generation seeds attempted", shared.get(Keys.N_SEEDS_ATTEMPTED, 0)),
        ("Invalid generated probes", shared.get(Keys.N_INVALID_PROBES, 0)),
        ("Solvability-rejected probes", shared.get(Keys.N_SOLVABILITY_REJECTED_PROBES, 0)),
        ("Solvable probes", shared.get(Keys.N_SOLVABLE_PROBES, 0)),
        ("Promoted tasks", shared.get(Keys.N_PROMOTED_TASKS, 0)),
        ("Skipped after counterexample cap", shared.get(Keys.N_SKIPPED_AFTER_CAP_PROBES, 0)),
        (
            "Skipped after unverifiable-task cap",
            shared.get(Keys.N_SKIPPED_AFTER_UNVERIFIABLE_CAP_PROBES, 0),
        ),
        ("Unique learning-pool tasks", shared.get(Keys.N_UNIQUE_LEARNING_POOL_TASKS, 0)),
        ("Iterations", shared.get(Keys.ADVERSARY_ITERS, 0)),
        ("Agent calls", adversary[Keys.N_AGENT_CALLS]),
        ("Agentic wall time", _seconds(adversary[Keys.AGENTIC_S])),
        ("Non-agentic wall time", _seconds(adversary[Keys.NON_AGENTIC_S])),
        ("Total wall time", _seconds(adversary[Keys.TOTAL_S])),
    ]
    aggregate_rows: list[tuple[str, object]] = [
        ("Domain", shared.get(Keys.DOMAIN) or shared.get("domain_name")),
        ("Run ID", shared["paths"].run_id),
        ("Outcome", shared.get("done_reason")),
        ("Adversarial rounds", shared.get(Keys.GAN_ROUND, 0)),
        ("Training batches", len(shared.get("train_batches", []))),
        ("Node steps", shared.get(Keys.NODE_STEPS, 0)),
        ("Agent calls", aggregate[Keys.N_AGENT_CALLS]),
        ("Agentic wall time", _seconds(aggregate[Keys.AGENTIC_S])),
        ("Non-agentic wall time", _seconds(aggregate[Keys.NON_AGENTIC_S])),
        ("Shared overhead", _seconds(shared_timing[Keys.TOTAL_S])),
        ("Total wall time", _seconds(aggregate[Keys.TOTAL_S])),
    ]
    config = shared["config"]
    ablation_rows: list[tuple[str, object]] = [
        ("Solution witness", _enabled(config.solution_witness)),
        ("Witness trace", _enabled(config.witness_trace)),
        ("Plan trace", _enabled(config.plan_trace)),
        ("Successor tables", _enabled(config.successors)),
    ]
    winner_rows: list[tuple[str, object]] = [
        ("Artifact", winner),
        ("Artifact index", shared.get("winner_sketch_index", shared.get(Keys.SKETCH_INDEX, 0))),
        ("Proved tasks", f"{proved.get('proved', 0)}/{proved.get('denominator', 0)}"),
        ("Proof resource-limited tasks", proved.get("resource", 0)),
        ("Executed tasks", f"{executed.get('validated', 0)}/{executed.get('denominator', 0)}"),
        ("Execution resource-limited tasks", executed.get("resource", 0)),
        ("Executed probes", shared.get(Keys.N_EXECUTED_PROBES, 0)),
        ("Execution counterexamples", shared.get(Keys.N_EXECUTION_COUNTEREXAMPLES, 0)),
        ("Proof counterexamples", shared.get(Keys.N_PROOF_COUNTEREXAMPLES, 0)),
        ("Passing unpromoted probes", shared.get(Keys.N_PASSING_UNPROMOTED_PROBES, 0)),
        ("Resource-limited probes", shared.get(Keys.N_RESOURCE_LIMITED_PROBES, 0)),
        ("Features", metrics.get(Keys.N_FEATURES, 0)),
        ("Boolean features", metrics.get(Keys.N_BOOLEAN_FEATURES, 0)),
        ("Numerical features", metrics.get(Keys.N_NUMERICAL_FEATURES, 0)),
        ("Maximum feature complexity", metrics.get(Keys.FEATURE_COMPLEXITY_MAX, 0)),
        ("Total feature complexity", metrics.get(Keys.FEATURE_COMPLEXITY_SUM, 0)),
        ("Rules", metrics.get(Keys.N_RULES, 0)),
    ]
    return (
        "# Run Summary\n\n"
        "## Generator\n\n"
        f"{_table(generator_rows)}\n\n"
        "## Adversary\n\n"
        f"{_table(adversary_rows)}\n\n"
        "## Aggregate\n\n"
        f"{_table(aggregate_rows)}\n\n"
        "## Ablation\n\n"
        f"{_table(ablation_rows)}\n\n"
        "## Winner\n\n"
        f"{_table(winner_rows)}\n"
    )
