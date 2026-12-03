#!/usr/bin/env python3
"""Render the paper's held-out table from Lab's combined properties."""

import argparse
import json
import math
from pathlib import Path

DOMAINS = (
    ("barman", "Barman"), ("blocks_3", "Blocks-3"), ("blocks_4", "Blocks-4"),
    ("childsnack", "Childsnack"), ("delivery", "Delivery"),
    ("driverlog", "Driverlog"), ("ferry", "Ferry"), ("floortile", "Floortile"),
    ("goldminer", "Goldminer"), ("grid", "Grid"), ("gripper", "Gripper"),
    ("hiking_binary", "Hiking-Bin."), ("logistics", "Logistics"),
    ("miconic", "Miconic"), ("satellite", "Satellite"),
)
ALGORITHMS = ("lama-first", "dual-bfws", "siwr-lifted")
POLICY = "siwr-lifted"
HEADER = r"""\begin{tabular}{lccccccc}
\toprule
\multirow{2}{*}{Domain} & \multicolumn{2}{c}{\lama} & \multicolumn{2}{c}{\bfws} & \multicolumn{3}{c}{Policy}\\
\cmidrule(lr){2-3}\cmidrule(lr){4-5}\cmidrule(l){6-8}
 & S & T & S & T & S & T & T$_\text{x}$\\
\midrule"""


def geometric_mean(values: list[float]) -> float:
    if not values or any(value <= 0 for value in values):
        raise ValueError("runtime samples must be nonempty and positive")
    return math.exp(sum(math.log(value) for value in values) / len(values))


def render(properties_file: Path) -> str:
    if properties_file.is_dir():
        properties_file = properties_file / "combined-eval/properties"
    data = json.loads(properties_file.read_text())
    runs = list(data.values())
    if not all(isinstance(run, dict) for run in runs):
        raise ValueError(f"{properties_file}: expected a JSON object of runs")
    if {run["domain"] for run in runs} != {domain for domain, _ in DOMAINS}:
        raise ValueError(f"{properties_file}: domains do not match the paper table")

    rows = [f"% Data: {properties_file.parent.parent.name}/{properties_file.parent.name}", HEADER]
    domain_times = {algorithm: [] for algorithm in ALGORITHMS}
    execution_times = []
    totals = {algorithm: 0 for algorithm in ALGORITHMS}
    task_count = None
    for domain, label in DOMAINS:
        selected = [run for run in runs if run["domain"] == domain and run["algorithm"] in ALGORITHMS]
        by_task = {(run["algorithm"], run["problem"]): run for run in selected}
        tasks = {run["problem"] for run in selected}
        if len(by_task) != len(tasks) * len(ALGORITHMS):
            raise ValueError(f"{domain}: incomplete or duplicate algorithm/task results")
        if task_count is None:
            task_count = len(tasks)
        elif len(tasks) != task_count:
            raise ValueError("domains have different task counts")
        common = [task for task in tasks if all(by_task[algorithm, task].get("coverage") == 1 for algorithm in ALGORITHMS)]
        coverages = [sum(by_task[algorithm, task].get("coverage") == 1 for task in tasks) for algorithm in ALGORITHMS]
        best = max(coverages)
        cells = []
        for algorithm, coverage in zip(ALGORITHMS, coverages):
            runtime = geometric_mean([float(by_task[algorithm, task]["total_time"]) for task in common])
            totals[algorithm] += coverage
            domain_times[algorithm].append(runtime)
            cells.extend((f"\\textbf{{{coverage}}}" if coverage == best else str(coverage), f"{runtime:.2f}"))
        # T_x: policy execution time without start-up.
        execution = geometric_mean([float(by_task[POLICY, task]["search_time"]) for task in common])
        execution_times.append(execution)
        cells.append(f"{execution:.2f}")
        rows.append(f"{label:<12}\\numtasks{{{len(tasks)}}} & {' & '.join(cells)} \\\\")

    total_best = max(totals.values())
    total_cells = []
    for algorithm in ALGORITHMS:
        coverage = totals[algorithm]
        total_cells.extend((f"\\textbf{{{coverage}}}" if coverage == total_best else str(coverage), f"{geometric_mean(domain_times[algorithm]):.2f}"))
    total_cells.append(f"{geometric_mean(execution_times):.2f}")
    rows.extend(("\\midrule", f"{'Total':<12}\\numtasks{{{len(DOMAINS) * task_count}}} & {' & '.join(total_cells)} \\\\", "\\bottomrule", "\\end{tabular}"))
    return "\n".join(rows) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "properties",
        type=Path,
        help="held-out directory or combined-eval/properties file",
    )
    args = parser.parse_args()
    try:
        print(render(args.properties), end="")
    except (KeyError, OSError, TypeError, ValueError, json.JSONDecodeError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
