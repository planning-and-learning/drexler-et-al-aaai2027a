"""Runtime behavior for enter nodes."""

from __future__ import annotations

from typing import Any, cast

from pathlib import Path

from lgp.keys import Keys

from lgp.flow import prompts
from lgp.flow.enter.types import EnterResult, EnterRoute
from lgp.runtime.common import solvable_problem_dir
from lgp.runtime.shared import (
    write_json_once,
    write_once,
    append_event,
    copy_problem_pool,
    node_output_dir,
    sync_workspace_markers,
)
from lgp.runtime.workspace import build_workspace


def _read_sketch(shared: dict[str, Any]) -> str:
    cur = shared.get("current_sketch_path")
    if cur and Path(cur).exists():
        return Path(cur).read_text(encoding="utf-8")
    return shared["empty_sketch_text"]




def exec_generator_enter(shared: dict[str, Any]) -> EnterResult:
    cfg = shared["config"]
    paths = shared["paths"]
    rec_value = shared.get("current_batch")
    rec = cast(dict[str, Any], rec_value) if isinstance(rec_value, dict) else None
    domain = Path(str(rec[Keys.DOMAIN_PDDL])) if rec and rec.get(Keys.DOMAIN_PDDL) else paths.domain_pddl
    problem_dir = solvable_problem_dir(rec) if (rec and rec.get(Keys.SOLVABLE)) else None
    problem_names = [str(name) for name in cast(list[object], rec.get(Keys.SOLVABLE, []))] if rec and rec.get(Keys.SOLVABLE) else []
    return build_workspace(
        side="generator",
        output_dir=paths.output_dir,
        python=cfg.python,
        domain_pddl=domain,
        problem_dir=problem_dir,
        problem_names=problem_names,
        current_sketch=_read_sketch(shared),
        domain_name=cfg.domain_name,
        trial_state_budget=cfg.validation_max_num_states,
        prove_max_time_s=cfg.prove_max_time_s,
        unsolvability_classifier_file=cfg.unsolvability_classifier_file,
        validation_num_rollouts=cfg.validation_num_rollouts,
        solution_witness=cfg.solution_witness,
        witness_trace=cfg.witness_trace,
        plan_trace=cfg.plan_trace,
        successors=cfg.successors,
        execute_max_time_s=cfg.execute_max_time_s,
        plan_state_budget=cfg.solvability_max_num_states,
        plan_max_time=cfg.solvability_max_time_s,
    )


def post_generator_enter(shared: dict[str, Any], ws: EnterResult) -> EnterRoute:
    out = node_output_dir(shared)
    write_json_once(out / "meta.json", {Keys.GAN_ROUND: shared.get("gan_round"), Keys.SKETCH_INDEX: shared.get("sketch_index")})
    write_once(out / "policy.txt", _read_sketch(shared))
    copy_problem_pool(shared, shared.get("current_batch"), out / "problem_pool")
    g = cast(dict[str, Any], shared["generator"])
    g["ws"] = ws
    sync_workspace_markers(shared, "generator")
    if not g.get("preamble"):
        g["preamble"] = prompts.build_generator_preamble()
    counterexample_value = shared.get("last_counterexample")
    if isinstance(counterexample_value, dict):
        counterexample = cast(dict[str, Any], counterexample_value)
        traces = counterexample.get("traces")
        if traces:
            g["last_ce_traces"] = traces
        g["last_ce_result"] = counterexample.get("result")
        shared["last_counterexample"] = None
        g.pop("counterexample_note", None)
    append_event(
        shared, "Generator Enter", "Complete",
        f"Outcome: Workspace {ws.name} is ready for adversarial round {shared.get(Keys.GAN_ROUND)}.\nNext: Propose a policy.",
    )
    return "default"


def exec_adversary_enter(shared: dict[str, Any]) -> EnterResult:
    cfg = shared["config"]
    paths = shared["paths"]
    rec_value = shared.get("current_batch")
    rec = cast(dict[str, Any], rec_value) if isinstance(rec_value, dict) else None
    domain = Path(str(rec[Keys.DOMAIN_PDDL])) if rec and rec.get(Keys.DOMAIN_PDDL) else paths.domain_pddl
    problem_dir = solvable_problem_dir(rec) if (rec and rec.get(Keys.SOLVABLE)) else None
    problem_names = [str(name) for name in cast(list[object], rec.get(Keys.SOLVABLE, []))] if rec and rec.get(Keys.SOLVABLE) else []
    return build_workspace(
        side="adversary",
        output_dir=paths.output_dir,
        python=cfg.python,
        domain_pddl=domain,
        problem_dir=problem_dir,
        problem_names=problem_names,
        current_sketch=_read_sketch(shared),
        domain_name=cfg.domain_name,
        trial_state_budget=cfg.validation_max_num_states,
        prove_max_time_s=cfg.prove_max_time_s,
        unsolvability_classifier_file=cfg.unsolvability_classifier_file,
        validation_num_rollouts=cfg.validation_num_rollouts,
        solution_witness=cfg.solution_witness,
        witness_trace=cfg.witness_trace,
        plan_trace=cfg.plan_trace,
        successors=cfg.successors,
        execute_max_time_s=cfg.execute_max_time_s,
        plan_state_budget=cfg.solvability_max_num_states,
        plan_max_time=cfg.solvability_max_time_s,
    )


def post_adversary_enter(shared: dict[str, Any], ws: EnterResult) -> EnterRoute:
    out = node_output_dir(shared)
    write_json_once(out / "meta.json", {Keys.GAN_ROUND: shared.get("gan_round"), Keys.SKETCH_INDEX: shared.get("sketch_index")})
    write_once(out / "policy.txt", _read_sketch(shared))
    copy_problem_pool(shared, shared.get("current_batch"), out / "problem_pool")
    d = shared["adversary"]
    d["ws"] = ws
    sync_workspace_markers(shared, "adversary")
    if not d.get("preamble"):
        d["preamble"] = prompts.build_adversary_preamble()
    append_event(
        shared, "Adversary Enter", "Complete",
        f"Outcome: Policy {shared.get(Keys.SKETCH_INDEX)} is available in workspace {ws.name}.\nNext: Propose a benchmark.",
    )
    return "default"
