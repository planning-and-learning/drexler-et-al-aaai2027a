#!/usr/bin/env python3
"""Render the paper's two-condition learning table from run artifacts."""

import argparse
import json
from decimal import ROUND_HALF_UP, Decimal
from pathlib import Path

DOMAINS = (
    ("barman", "Barman"), ("blocks_3", "Blocks-3"), ("blocks_4", "Blocks-4"),
    ("childsnack", "Childsnack"), ("delivery", "Delivery"),
    ("driverlog", "Driverlog"), ("ferry", "Ferry"), ("floortile", "Floortile"),
    ("goldminer", "Goldminer"), ("grid", "Grid"), ("gripper", "Gripper"),
    ("hiking_binary", "Hiking-Bin."), ("logistics", "Logistics"),
    ("miconic", "Miconic"), ("satellite", "Satellite"),
)

HEADER = r"""\begin{tabular}{@{}l*{11}{r}@{\hspace{5pt}}*{11}{r}@{}}
\toprule
& \multicolumn{11}{c}{Detailed Failure Information}
& \multicolumn{11}{c}{Failing Task Only} \\
\cmidrule(lr){2-12}\cmidrule(l){13-23}
& \multicolumn{4}{c}{Synthesis} & \multicolumn{5}{c}{Policy} & \multicolumn{2}{c}{Final Checks}
& \multicolumn{4}{c}{Synthesis} & \multicolumn{5}{c}{Policy} & \multicolumn{2}{c}{Final Checks} \\
\cmidrule(lr){2-5}\cmidrule(lr){6-10}\cmidrule(lr){11-12}
\cmidrule(lr){13-16}\cmidrule(lr){17-21}\cmidrule(l){22-23}
\colDomain
& \colG & \colA & \colTag & \colTnon & \colFB & \colFN & \colCmax & \colCsum & \colR & \colPv & \colEx
& \colG & \colA & \colTag & \colTnon & \colFB & \colFN & \colCmax & \colCsum & \colR & \colPv & \colEx \\
\midrule"""
FOOTER = "\\bottomrule\n\\end{tabular}\n"


def load(root: Path, domain: str) -> dict:
    runs = [path for path in (root / domain).iterdir() if path.is_dir()]
    if len(runs) != 1:
        raise ValueError(f"{root / domain}: expected exactly one run, found {len(runs)}")
    paths = [runs[0] / "finalize/result.json", runs[0] / "failure/result.json"]
    existing = [path for path in paths if path.is_file()]
    if len(existing) != 1:
        raise ValueError(f"{runs[0]}: expected one finalize or failure result")
    data = json.loads(existing[0].read_text())
    if data.get("domain") != domain:
        raise ValueError(f"{existing[0]}: domain mismatch")
    return data["metrics"]


def rounded(value: object) -> str:
    return str(Decimal(str(value)).quantize(Decimal("1"), rounding=ROUND_HALF_UP))


def frontier(value: dict, success_key: str, *, missing: bool = False) -> str:
    success, resource, total = map(int, (value[success_key], value["resource"], value["denominator"]))
    if success > total:
        raise ValueError(f"invalid frontier: {value}")
    if missing and total == 0:
        return "--"
    if resource:
        return f"${success}^{{+{resource}}}$"
    return str(success) if success == total else f"{success}/{total}"


def cells(metrics: dict) -> list[str]:
    final, timing = metrics["final_metrics"], metrics["timings"]["aggregate"]
    generator = str(int(metrics["generator_iters"]))
    if metrics["done_reason"] == "generator_cap":
        generator = f"${generator}^{{\\dagger}}$"
    return [
        generator, str(int(metrics["gan_round"])),
        rounded(timing["agentic_s"]), rounded(timing["non_agentic_s"]),
        *[str(int(final[key])) for key in (
            "n_boolean_features", "n_numerical_features",
            "feature_complexity_max", "feature_complexity_sum", "n_rules",
        )],
        frontier(metrics["proved_frontier"], "proved", missing=True),
        frontier(metrics["executed_frontier"], "validated"),
    ]


def render(left: Path, right: Path) -> str:
    expected = {domain for domain, _ in DOMAINS}
    for root in (left, right):
        if {p.name for p in root.iterdir() if p.is_dir()} != expected:
            raise ValueError(f"{root}: domain directories do not match the paper table")
    rows = [f"% Left data source: {left.name}", f"% Right data source: {right.name}", HEADER]
    for domain, label in DOMAINS:
        rows.append(f"{label:<12} & {' & '.join(cells(load(left, domain)) + cells(load(right, domain)))} \\\\")
    return "\n".join(rows) + "\n" + FOOTER


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("detailed_runs", type=Path)
    parser.add_argument("failing_task_only_runs", type=Path)
    args = parser.parse_args()
    try:
        print(render(args.detailed_runs, args.failing_task_only_runs), end="")
    except (KeyError, OSError, TypeError, ValueError, json.JSONDecodeError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
