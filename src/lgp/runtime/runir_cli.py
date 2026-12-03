"""Diagnostic CLI for workspace scripts using the typed runir API."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, cast
from pyrunir_mcp.enums import DumpFormat
from pyrunir_mcp.keys import Keys as RunirKeys

from lgp.keys import Keys

from lgp.runtime.runir_api import run_find_solution, validation_state


def _read_args(path_or_json: str) -> dict[str, Any]:
    path = Path(path_or_json)
    text = path.read_text(encoding="utf-8") if path.exists() else path_or_json
    data = json.loads(text)
    if not isinstance(data, dict):
        raise ValueError("args JSON must be an object")
    return cast(dict[str, Any], data)


def _write_result(path: str | Path, data: dict[str, Any]) -> None:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(data, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def _reformat_policy(args: dict[str, Any]) -> dict[str, Any]:
    shared: dict[str, Any] = {}
    policy = validation_state(shared).policy(args[Keys.DOMAIN_FILE], args.get(Keys.SKETCH_FILE))
    return {
        RunirKeys.PRIMARY: {RunirKeys.SUCCESSFUL: True},
        RunirKeys.CANDIDATE: {RunirKeys.ID: policy.id, Keys.SOURCE_FILE: str(policy.source_file) if policy.source_file else None},
    }


def _boolean_arg(args: dict[str, Any], key: str) -> bool:
    value = args.get(key, True)
    if not isinstance(value, bool):
        raise ValueError(f"{key} must be a boolean")
    return value


def _find_solution(args: dict[str, Any]) -> dict[str, Any]:
    universal = args[RunirKeys.UNIVERSAL]
    if not isinstance(universal, bool):
        raise ValueError("universal must be a boolean")
    payload, _feedback = run_find_solution(
        {Keys.OUTPUT_FORMAT: args.get(Keys.OUTPUT_FORMAT, DumpFormat.PSV)},
        domain_file=args[Keys.DOMAIN_FILE],
        problem_file=args[Keys.PROBLEM_FILE],
        sketch_file=args.get(Keys.SKETCH_FILE),
        classifier_file=args.get(Keys.CLASSIFIER_FILE),
        output_dir=args[RunirKeys.OUTPUT_DIR],
        universal=universal,
        num_rollouts=int(args.get(Keys.NUM_ROLLOUTS, 1)),
        random_seed_start=int(args.get(Keys.RANDOM_SEED_START, 0)),
        max_num_states=args.get(Keys.MAX_NUM_STATES),
        max_time_seconds=args.get(RunirKeys.MAX_TIME_SECONDS),
        include_witness=_boolean_arg(args, RunirKeys.SOLUTION_WITNESS),
        include_witness_trace=_boolean_arg(args, RunirKeys.WITNESS_TRACE),
        include_plan_trace=_boolean_arg(args, RunirKeys.PLAN_TRACE),
        include_successors=_boolean_arg(args, RunirKeys.SUCCESSORS),
    )
    return payload


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("command", choices=("reformat-policy", "find-solution"))
    parser.add_argument("--args-json", required=True)
    parser.add_argument("--result-json", required=True)
    ns = parser.parse_args()
    args = _read_args(ns.args_json)
    if ns.command == "reformat-policy":
        result = _reformat_policy(args)
    elif ns.command == "find-solution":
        result = _find_solution(args)
    else:
        raise AssertionError(f"unhandled command {ns.command}")
    _write_result(ns.result_json, result)
    print(json.dumps(result, sort_keys=True))


if __name__ == "__main__":
    main()
