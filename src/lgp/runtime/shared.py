"""Shared-store schema + helpers for the flow.

The store is a plain dict (PocketFlow's cross-node ``shared``). All loop state
lives here because PocketFlow shallow-copies node instances per step, so nodes
must stay stateless. Python owns ``run.log``, node-local prompt/response files, and root side-specific agent logs.
"""

from __future__ import annotations

import json
import re
import time
from dataclasses import asdict
from pathlib import Path
from typing import Any, cast
from pyrunir_mcp.keys import Keys as RunirKeys
from pytyr_mcp.keys import Keys as TyrKeys

from lgp.enums import BatchStatus, RunCategory
from lgp.keys import Keys


from .config import RunConfig
from .paths import Paths, make_paths
from .reporting import render_summary
from .timing import Timings, init_timing, snapshot_timing, transition_phase

_TRANSCRIPT_FILENAME_RE = re.compile(r"[^A-Za-z0-9_-]+")


def _ensure_empty_once(path: Path) -> None:
    try:
        with path.open("x", encoding="utf-8"):
            pass
    except FileExistsError:
        if path.read_text(encoding="utf-8") != "":
            raise


def write_json_once(path: Path, data: dict[str, Any]) -> None:
    payload = json.dumps(data, indent=2, default=str) + "\n"
    with path.open("x", encoding="utf-8") as fh:
        fh.write(payload)


def init_shared(config: RunConfig) -> dict[str, Any]:
    paths = make_paths(
        config.domain_name,
        run_root=Path(config.run_root) if config.run_root else None,
        run_id=config.run_id,
    ).reserve_output_dir()
    config.run_id = paths.run_id
    paths.ensure_dirs()
    started_at = time.monotonic()
    shared: dict[str, Any] = {
        "config": config,
        "domain_name": config.domain_name,
        "paths": paths,
        # liveness / watchdog
        "current_phase": "init",
        "node_steps": 0,
        "deadline": None if config.run_watchdog_s <= 0 else time.monotonic() + config.run_watchdog_s,
        "started_at": started_at,
        Keys.TIMING_STATE: init_timing(started_at),
        "repeat_failures": 0,
        "last_failure_sig": None,
        # the train pools. `train_batches` records every committed batch (provenance);
        # `current_batch` is the committed policy-under-test benchmark batch.
        # Adversary attack batches are proposed declaratively and committed by Python.
        "train_batches": [],            # list[BatchRec]
        "current_batch": None,          # the committed batch execute/prove runs on
        "generator_signature": None,
        "generator_source_path": None,
        "generator_source": None,
        # sketch / policy loop
        "sketch_index": 0,
        "current_sketch_text": None,
        "current_sketch_path": None,    # None => factory empty sketch
        # ---- the two INDEPENDENT agents (generator + adversary) ----
        # Each scratch holds: session_id (resumed across the whole run), ws (stable
        # workspace dir), seeded, preamble, loop counters, last counterexample traces,
        # committed artifact. Populated by initialize.
        "generator": {},
        "adversary": {},
        # GAN-level state
        "gan_round": 0,                 # generator<->adversary round-trips taken
        "adversary_round": 0,       # adversary keep-probing loops in the CURRENT visit
        "adversary_inconclusive_streak": 0,  # consecutive unresolved adversary probes
        "last_counterexample": None,    # a counterexample task the adversary handed back
        "committed_policy_path": None,  # the policy the generator last committed for the adversary to test
        "committed_policy_text": None,
        # patched = policy changed since the last commit boundary (kept for finalize bookkeeping).
        "patched": False,
        # results
        "prove_result": None,
        "execute_result": None,
        # frontier
        "proved_frontier": {"sizes": [], "denominator": 0, "proved": 0, "resource": 0},
        "executed_frontier": {"sizes": [], "denominator": 0, "validated": 0, "resource": 0},
        Keys.WINNER_SKETCH: None,
        "boundary_reason": None,
        # guards
        "generator_iters": 0,       # cumulative logical generator proposals
        "adversary_iters": 0,       # cumulative logical adversary proposals
        "adversary_task_seed_cursor": config.adversary_task_seed_start,
        "staged_benchmark_batch": None,
        "latest_adversary_probe_batch": None,
        "adversary_replay_pool": None,
        "adversary_replay_active": False,
        "adversary_replayed_sketch_indices": set(),
        "adversary_generated_task_identities": set(),
        "adversary_solvable_task_identities": set(),
        "adversary_promoted_task_identities": set(),
        "adversary_learning_task_identities": set(),
        "adversary_skipped_after_cap_identities": set(),
        "adversary_skipped_after_unverifiable_cap_identities": set(),
        "adversary_task_outcomes": {0: {}},
        Keys.N_PROPOSED_CONFIGS: 0,
        Keys.N_SEEDS_ATTEMPTED: 0,
        Keys.N_INVALID_PROBES: 0,
        Keys.N_SOLVABILITY_REJECTED_PROBES: 0,
        Keys.N_SOLVABLE_PROBES: 0,
        Keys.N_EXECUTED_PROBES: 0,
        Keys.N_EXECUTION_COUNTEREXAMPLES: 0,
        Keys.N_PROOF_COUNTEREXAMPLES: 0,
        Keys.N_PROMOTED_TASKS: 0,
        Keys.N_PASSING_UNPROMOTED_PROBES: 0,
        Keys.N_RESOURCE_LIMITED_PROBES: 0,
        Keys.N_SKIPPED_AFTER_CAP_PROBES: 0,
        Keys.N_SKIPPED_AFTER_UNVERIFIABLE_CAP_PROBES: 0,
        Keys.N_UNIQUE_LEARNING_POOL_TASKS: 0,
        "redesign_escalations": 0,
        "done_reason": None,
        # output directory cursors
        "generator_cycle": 0,
        "adversary_cycle": 0,
        "generator_refinement": 0,
        "adversary_refinement": 0,
        "current_node_output_dir": None,
        # provenance kept in memory; prompt/response files are node-local artifacts.
        "agent_records": [],
    }
    # Single live, timestamped run.log (the console stream + the append_log narrative).
    _ensure_empty_once(paths.run_log)
    from .console import console, set_console_logfile

    set_console_logfile(paths.run_log)
    for log_path in (paths.agent_side_log("generator"), paths.agent_side_log("adversary")):
        try:
            log_path.touch(exist_ok=True)
        except OSError:
            pass
    run_budget = "unlimited" if config.run_watchdog_s <= 0 else f"{config.run_watchdog_s}s"
    console(f"run start: domain={config.domain_name} backend={config.backend} "
            f"model={config.resolved_model()} run_watchdog_s={run_budget}")
    append_log(shared, "RunConfig", json.dumps(asdict(config), indent=2, default=str))
    console(
        "ablation: "
        f"solution_witness={'enabled' if config.solution_witness else 'disabled'} "
        f"witness_trace={'enabled' if config.witness_trace else 'disabled'} "
        f"plan_trace={'enabled' if config.plan_trace else 'disabled'} "
        f"successors={'enabled' if config.successors else 'disabled'}"
    )
    return shared


def append_log(shared: dict[str, Any], section: str, body: str) -> None:
    """Record a narrative event into the single live ``run.log`` (timestamped header
    + indented body), interleaved with the phase/tool/agent timeline."""
    import textwrap

    from .console import console
    body = (body or "").rstrip()
    console(section if not body else f"{section}\n{textwrap.indent(body, '      ')}")


def append_event(shared: dict[str, Any], phase: str, outcome: str, body: str) -> None:
    """Write one consistently titled human-facing semantic event."""
    append_log(shared, f"{_event_label(phase)}: {_event_label(outcome)}", body)


def _event_label(value: object) -> str:
    return " ".join(str(value).replace(":", " ").replace("_", " ").split()).title()


def _numbered_file_pair(directory: Path, stem: str) -> tuple[Path, Path]:
    for index in range(1, 10000):
        suffix = "" if index == 1 else f"_{index:03d}"
        prompt = directory / f"{stem}{suffix}.prompt.md"
        response = directory / f"{stem}{suffix}.response.txt"
        if not prompt.exists() and not response.exists():
            return prompt, response
    raise RuntimeError(f"could not allocate prompt/response files under {directory}")


def write_transcript(shared: dict[str, Any], entry: dict[str, Any]) -> None:
    entry = {Keys.TS: time.time(), **entry}
    agent_records = cast(list[dict[str, Any]], shared["agent_records"])
    agent_records.append(entry)
    _append_agent_log(shared, entry)

    phase = str(entry.get(Keys.PHASE, "agent"))
    stem = phase.split(":", 1)[-1] or "agent"
    stem = _TRANSCRIPT_FILENAME_RE.sub("_", stem).strip("_") or "agent"
    node_dir = current_node_output_dir(shared)
    node_dir.mkdir(parents=True, exist_ok=True)
    prompt_path, response_path = _numbered_file_pair(node_dir, stem)
    metadata = (
        f"backend: {entry.get(Keys.BACKEND)}\n"
        f"model: {entry.get(Keys.MODEL)}\n"
        f"returncode: {entry.get(Keys.RETURN_CODE)}\n"
        f"duration_s: {entry.get(Keys.DURATION_S)}\n"
        f"workspace: {entry.get(Keys.WORKSPACE)}\n"
    )
    prompt_text = f"# {phase} prompt\n\n```text\n{metadata}```\n\n{entry.get(Keys.PROMPT, '')}\n"
    prompt_path.write_text(prompt_text, encoding="utf-8")
    response_path.write_text(str(entry.get(Keys.ANSWER, "")), encoding="utf-8")


def _append_agent_log(shared: dict[str, Any], entry: dict[str, Any]) -> None:
    phase = str(entry.get(Keys.PHASE, "agent"))
    side, _, _ = phase.partition(":")
    if side not in ("generator", "adversary"):
        return
    paths: Paths = shared["paths"]
    node = phase.split(":", 1)[1] if ":" in phase else phase
    cycle = shared.get(f"{side}_cycle")
    refinement = shared.get(f"{side}_refinement")
    location: list[str] = []
    if cycle:
        location.append(f"cycle_{int(cycle):03d}")
    if refinement:
        location.append(f"refinement_{int(refinement):03d}")
    location.append(str(node))
    lines = [
        "",
        "=" * 88,
        f"# {phase}",
        f"location: {'/'.join(location)}",
        "=" * 88,
        f"timestamp: {entry.get(Keys.TS)}",
        f"kind: {entry.get(RunirKeys.KIND)}",
        f"backend: {entry.get(Keys.BACKEND)}",
        f"model: {entry.get(Keys.MODEL)}",
        f"returncode: {entry.get(Keys.RETURN_CODE)}",
        f"duration_s: {entry.get(Keys.DURATION_S)}",
        f"workspace: {entry.get(Keys.WORKSPACE)}",
        "",
        "## Prompt",
        str(entry.get(Keys.PROMPT, "")),
        "",
        "## Reasoning",
        str(entry.get(Keys.REASONING, "")),
        "",
        "## Answer",
        str(entry.get(Keys.ANSWER, "")),
        "",
        "## Raw Backend Output",
        str(entry.get(Keys.RAW, "")),
        "",
        "## Backend Stderr",
        str(entry.get(Keys.STDERR, "")),
        "",
        "---",
        "",
    ]
    with paths.agent_side_log(side).open("a", encoding="utf-8") as fh:
        fh.write("\n".join(lines))



def _ensure_cycle(shared: dict[str, Any], side: str) -> Path:
    paths: Paths = shared["paths"]
    key = f"{side}_cycle"
    if not shared.get(key):
        shared[key] = 1
    cycle = paths.cycle_dir(side, int(shared[key]))
    cycle.mkdir(parents=True, exist_ok=True)
    return cycle


def _ensure_refinement(shared: dict[str, Any], side: str) -> Path:
    cycle = _ensure_cycle(shared, side)
    key = f"{side}_refinement"
    if not shared.get(key):
        shared[key] = 1
    ref = cycle / f"refinement_{int(shared[key]):03d}"
    ref.mkdir(parents=True, exist_ok=True)
    return ref


def _phase_output_dir(shared: dict[str, Any], phase: str) -> Path:
    paths: Paths = shared["paths"]
    if phase in ("init", "initialize"):
        return paths.initialize_dir
    if phase == "finalize":
        return paths.finalize_dir
    if ":" not in phase:
        return paths.output_dir / phase
    side, node = phase.split(":", 1)
    if side not in ("generator", "adversary"):
        return paths.output_dir / side / node
    if node == "enter":
        shared[f"{side}_cycle"] = int(shared.get(f"{side}_cycle", 0)) + 1
        shared[f"{side}_refinement"] = 0
        return paths.cycle_dir(side, int(shared[f"{side}_cycle"])) / "enter"

    previous_phase = str(shared.get("previous_phase") or "")
    previous_side, _, previous_node = previous_phase.partition(":")
    starts_generator_refinement = side == "generator" and node == "propose"
    starts_adversary_retry_refinement = (
        side == "adversary"
        and node == "benchmark_propose"
        and not (previous_side == "adversary" and previous_node == "reformat")
    )
    if node == "benchmark_refinement" or starts_generator_refinement or starts_adversary_retry_refinement:
        _ensure_cycle(shared, side)
        shared[f"{side}_refinement"] = int(shared.get(f"{side}_refinement", 0)) + 1
        return _ensure_refinement(shared, side) / node
    if node == "exit":
        return _ensure_cycle(shared, side) / "exit"
    return _ensure_refinement(shared, side) / node



def sync_workspace_markers(shared: dict[str, Any], side: str) -> None:
    ws = shared.get(side, {}).get("ws")
    if not ws:
        return
    phase = str(shared.get("current_phase") or "")
    node = phase.split(":", 1)[1] if ":" in phase else phase
    cycle = shared.get(f"{side}_cycle")
    refinement = shared.get(f"{side}_refinement")
    root = Path(ws)
    root.mkdir(parents=True, exist_ok=True)
    (root / ".current_cycle").write_text(f"cycle_{int(cycle):03d}\n" if cycle else "", encoding="utf-8")
    (root / ".current_refinement").write_text(f"refinement_{int(refinement):03d}\n" if refinement else "", encoding="utf-8")
    (root / ".current_node").write_text(f"{node}\n", encoding="utf-8")

def current_node_output_dir(shared: dict[str, Any]) -> Path:
    current = shared.get("current_node_output_dir")
    if current:
        return Path(current)
    return _phase_output_dir(shared, str(shared.get("current_phase") or "initialize"))


def node_output_dir(shared: dict[str, Any], *parts: str) -> Path:
    path = current_node_output_dir(shared)
    for part in parts:
        path = path / part
    path.mkdir(parents=True, exist_ok=True)
    return path


def copy_problem_pool(shared: dict[str, Any], rec: dict[str, Any] | None, dest: Path) -> None:
    paths: Paths = shared["paths"]
    dest.mkdir(parents=True, exist_ok=True)
    domain = Path((rec or {}).get(Keys.DOMAIN_PDDL, str(paths.domain_pddl)))
    if domain.exists():
        (dest / "domain.pddl").write_text(domain.read_text(encoding="utf-8"), encoding="utf-8")
    problems = dest / "problems"
    solvable = dest / "solvable"
    problems.mkdir(exist_ok=True)
    solvable.mkdir(exist_ok=True)
    if rec and rec.get(Keys.DIR):
        source = Path(rec[Keys.DIR])
        for p in sorted(source.glob("*.pddl")):
            copy_problem_preserving_conflicts(p, problems, p.name)
        try:
            source_solvable = solvable_problem_dir_for_copy(rec)
        except Exception:
            source_solvable = None
        if source_solvable is not None:
            for p in sorted(source_solvable.glob("*.pddl")):
                copy_problem_preserving_conflicts(p, solvable, p.name)
    batches = shared.get("train_batches", [])
    write_json_once(dest / "batches.json", {Keys.CURRENT_BATCH: rec, Keys.BATCHES: batches})


def solvable_problem_dir_for_copy(rec: dict[str, Any]) -> Path | None:
    batch_dir = Path(rec[Keys.DIR])
    if not batch_dir.exists():
        return None
    if not rec.get(Keys.UNSOLVABLE):
        return batch_dir
    filtered = batch_dir.parent / f"{batch_dir.name}__solvable"
    return filtered if filtered.exists() else batch_dir

def write_once(path: Path, text: str) -> Path:
    content = text if text.endswith("\n") else text + "\n"
    try:
        with path.open("x", encoding="utf-8") as fh:
            fh.write(content)
    except FileExistsError:
        if path.read_text(encoding="utf-8") != content:
            raise
    return path


def copy_problem_preserving_conflicts(src: Path, dst_dir: Path, name: str | None = None) -> Path | None:
    """Copy a PDDL task without overwriting a different task with the same name."""
    if not src.exists():
        return None
    content = src.read_text(encoding="utf-8")
    base = Path(name or src.name)
    for index in range(1, 10000):
        suffix = "" if index == 1 else f"__{index:03d}"
        candidate = dst_dir / f"{base.stem}{suffix}{base.suffix}"
        try:
            with candidate.open("x", encoding="utf-8") as fh:
                fh.write(content)
            return candidate
        except FileExistsError:
            if candidate.read_text(encoding="utf-8") == content:
                return candidate
            continue
    raise RuntimeError(f"could not copy {src} without clobbering under {dst_dir}")


def _read_current_sketch_text(shared: dict[str, Any]) -> str:
    current = shared.get("current_sketch_path")
    if current and Path(current).exists():
        return Path(current).read_text(encoding="utf-8")
    return str(shared.get("empty_sketch_text") or "")


def write_sketch_begin(shared: dict[str, Any]) -> Path:
    """Persist the sketch visible at the beginning of the active agent phase."""
    return write_once(node_output_dir(shared) / "policy.begin.txt", _read_current_sketch_text(shared))


def write_sketch(shared: dict[str, Any], index: int, text: str) -> Path:
    """Persist the current proposed sketch under the active propose node."""
    path = node_output_dir(shared) / "policy.end.txt"
    return write_once(path, text)


def write_final_sketch(shared: dict[str, Any], text: str) -> Path:
    """Promote the final sketch under finalize/."""
    paths: Paths = shared["paths"]
    paths.finalize_dir.mkdir(parents=True, exist_ok=True)
    return write_once(paths.final_sketch, text)




def fresh_batch_name(batches: list[dict[str, Any]], prefix: str) -> str:
    occupied = {str(batch.get(TyrKeys.NAME)) for batch in batches}
    for index in range(1, 10000):
        name = f"{prefix}_{index:03d}"
        if name not in occupied:
            return name
    raise RuntimeError(f"could not allocate batch name for prefix {prefix!r}")

def new_batch_rec(name: str, problem_dir: Path, configs: list[dict[str, Any]]) -> dict[str, Any]:
    return {
        TyrKeys.NAME: name,
        Keys.DIR: str(problem_dir),
        Keys.CONFIGS: configs,
        Keys.SOLVABLE: [],
        Keys.UNSOLVABLE: [],
        Keys.STATUS: BatchStatus.PENDING,
        Keys.REASON: None,
    }


class WatchdogStop(RuntimeError):
    """Raised when the per-run wall-clock or node-step budget is exceeded."""


def enter_phase(shared: dict[str, Any], phase: str) -> None:
    """Record the current phase and enforce the step/time watchdog.

    Called at the start of every node ``prep``. Raises ``WatchdogStop`` if a
    budget is exceeded so the run ends cleanly instead of spinning/hanging.
    """
    transition_phase(shared)
    shared["previous_phase"] = shared.get("current_phase")
    shared["current_phase"] = phase
    shared["node_steps"] += 1
    out_dir = _phase_output_dir(shared, phase)
    out_dir.mkdir(parents=True, exist_ok=True)
    shared["current_node_output_dir"] = str(out_dir)
    if ":" in phase:
        sync_workspace_markers(shared, phase.split(":", 1)[0])
    config: RunConfig = shared["config"]
    from .console import console

    console(f"--> phase '{phase}' (step {shared['node_steps']}, sketch_index={shared.get('sketch_index')})")
    if shared["node_steps"] > config.run_max_node_steps:
        raise WatchdogStop(f"run_max_node_steps={config.run_max_node_steps} exceeded at phase {phase}")
    if shared["deadline"] is not None and time.monotonic() > shared["deadline"]:
        raise WatchdogStop(f"run_watchdog_s={config.run_watchdog_s} exceeded at phase {phase}")


def agent_timeout(shared: dict[str, Any]) -> float:
    """Effective timeout for an agent call within the remaining run budget."""
    config: RunConfig = shared["config"]
    if shared["deadline"] is None:  # no wall-clock limit
        return config.agent_timeout_s
    remaining = shared["deadline"] - time.monotonic()
    if remaining <= 0:
        raise WatchdogStop(f"run_watchdog_s={config.run_watchdog_s} exceeded before agent call")
    return min(config.agent_timeout_s, remaining)


def note_failure_signature(shared: dict[str, Any], signature: str) -> bool:
    """Track repeated identical failures; return True if the no-progress bound is hit."""
    if signature == shared.get("last_failure_sig"):
        shared["repeat_failures"] += 1
    else:
        shared["last_failure_sig"] = signature
        shared["repeat_failures"] = 1
    return shared["repeat_failures"] >= shared["config"].generator_max_repeat_failures


def collect_metrics(shared: dict[str, Any]) -> dict[str, Any]:
    config: RunConfig = shared["config"]
    timings = shared.get(Keys.TIMINGS)
    n_agent_calls = len(shared.get("agent_records", []))
    winner = shared.get(Keys.WINNER_SKETCH)
    if isinstance(winner, (str, Path)):
        winner = Path(winner).name
    if isinstance(timings, dict):
        aggregate = cast(Timings, timings).get(Keys.AGGREGATE)
        if isinstance(aggregate, dict):
            calls = aggregate.get(Keys.N_AGENT_CALLS)
            if isinstance(calls, int):
                n_agent_calls = calls
    unique_pool_tasks = int(shared.get(Keys.N_UNIQUE_LEARNING_POOL_TASKS, 0))
    return {
        Keys.DONE_REASON: shared.get("done_reason"),
        Keys.SKETCH_INDEX: shared.get("winner_sketch_index", shared.get("sketch_index")),
        Keys.GAN_ROUND: shared.get("gan_round"),
        Keys.GENERATOR_ITERS: shared.get(Keys.GENERATOR_ITERS, 0),
        Keys.ADVERSARY_ITERS: shared.get(Keys.ADVERSARY_ITERS, 0),
        Keys.N_PROPOSED_CONFIGS: shared.get(Keys.N_PROPOSED_CONFIGS, 0),
        Keys.N_SEEDS_ATTEMPTED: shared.get(Keys.N_SEEDS_ATTEMPTED, 0),
        Keys.N_INVALID_PROBES: shared.get(Keys.N_INVALID_PROBES, 0),
        Keys.N_SOLVABILITY_REJECTED_PROBES: shared.get(Keys.N_SOLVABILITY_REJECTED_PROBES, 0),
        Keys.N_SOLVABLE_PROBES: shared.get(Keys.N_SOLVABLE_PROBES, 0),
        Keys.N_EXECUTED_PROBES: shared.get(Keys.N_EXECUTED_PROBES, 0),
        Keys.N_EXECUTION_COUNTEREXAMPLES: shared.get(Keys.N_EXECUTION_COUNTEREXAMPLES, 0),
        Keys.N_PROOF_COUNTEREXAMPLES: shared.get(Keys.N_PROOF_COUNTEREXAMPLES, 0),
        Keys.N_PROMOTED_TASKS: shared.get(Keys.N_PROMOTED_TASKS, 0),
        Keys.N_PASSING_UNPROMOTED_PROBES: shared.get(Keys.N_PASSING_UNPROMOTED_PROBES, 0),
        Keys.N_RESOURCE_LIMITED_PROBES: shared.get(Keys.N_RESOURCE_LIMITED_PROBES, 0),
        Keys.N_SKIPPED_AFTER_CAP_PROBES: shared.get(Keys.N_SKIPPED_AFTER_CAP_PROBES, 0),
        Keys.N_SKIPPED_AFTER_UNVERIFIABLE_CAP_PROBES: shared.get(
            Keys.N_SKIPPED_AFTER_UNVERIFIABLE_CAP_PROBES, 0
        ),
        Keys.N_UNIQUE_LEARNING_POOL_TASKS: unique_pool_tasks,
        Keys.PATCHED: shared.get("patched"),
        Keys.NODE_STEPS: shared.get("node_steps"),
        Keys.BOUNDARY_REASON: shared.get("boundary_reason"),
        Keys.PROVED_FRONTIER: shared.get("proved_frontier"),
        Keys.EXECUTED_FRONTIER: shared.get("executed_frontier"),
        Keys.N_TRAIN_BATCHES: len(shared.get("train_batches", [])),
        Keys.N_AGENT_CALLS: n_agent_calls,
        Keys.WINNER_SKETCH: winner,
        Keys.FINAL_METRICS: shared.get("final_metrics"),
        Keys.ABLATION: {
            RunirKeys.SOLUTION_WITNESS: config.solution_witness,
            RunirKeys.WITNESS_TRACE: config.witness_trace,
            RunirKeys.PLAN_TRACE: config.plan_trace,
            RunirKeys.SUCCESSORS: config.successors,
        },
        Keys.TIMINGS: shared.get(Keys.TIMINGS),
    }


def write_result(shared: dict[str, Any], failure: dict[str, Any] | None) -> dict[str, Any]:
    """Always-callable result dump (used in main()'s finally)."""
    paths: Paths = shared["paths"]
    timings = snapshot_timing(shared)
    shared[Keys.TIMINGS] = timings
    stage = str(shared.get("current_phase") or "runtime")
    result: dict[str, Any] = {
        Keys.DOMAIN: shared.get("domain_name"),
        Keys.RUN_ID: paths.run_id,
        Keys.OUTPUT_DIR: str(paths.output_dir),
        Keys.PHASE_AT_END: stage,
        Keys.ELAPSED_S: timings[Keys.AGGREGATE][Keys.TOTAL_S],
        Keys.FAILURE: failure,
        Keys.METRICS: collect_metrics(shared),
    }
    from .console import console
    from .run_result import category_for_done_reason

    terminal_category = category_for_done_reason(shared.get("done_reason"))
    if failure is not None:
        paths.failure_dir.mkdir(parents=True, exist_ok=True)
        write_json_once(paths.failure_result_json, result)
        message = f"{failure.get('type')} @ {failure.get('phase')}: {failure.get('message')}"
        write_once(paths.failure_dir / "error.md", message)
        console(f"END: FAILURE {message}")
    elif terminal_category is not RunCategory.CLEAN:
        paths.failure_dir.mkdir(parents=True, exist_ok=True)
        write_json_once(paths.failure_result_json, result)
        message = shared.get("benchmark_rejection") or shared.get("boundary_reason") or shared.get("done_reason")
        write_once(paths.failure_dir / "error.md", f"# Failure\n\nphase: `{stage}`\n\nreason: `{shared.get('done_reason')}`\n\n{message}\n")
        console(f"END: FAILURE {shared.get('done_reason')}: {message}")
    else:
        paths.finalize_dir.mkdir(parents=True, exist_ok=True)
        write_json_once(paths.result_json, result)
        summary = render_summary(shared, timings)
        write_once(paths.finalize_dir / "summary.md", summary)
        append_event(shared, "Finalize", "Summary", summary)
        console(f"END: done_reason={shared.get('done_reason')} "
                f"(elapsed {result[Keys.ELAPSED_S]}s, steps {shared.get(Keys.NODE_STEPS)})")
    return result
