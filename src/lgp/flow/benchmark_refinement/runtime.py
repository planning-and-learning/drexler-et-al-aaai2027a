"""Runtime behavior for benchmark refinement."""

from __future__ import annotations

import json

from lgp.runtime.run_result import DoneReason
from pyrunir_mcp.keys import Keys as RunirKeys
from pytyr_mcp.keys import Keys as TyrKeys

from pathlib import Path
from lgp.enums import BatchStatus, BenchmarkVerdictStatus
from lgp.keys import Keys
from typing import Any, cast

from lgp.runtime.common import solvable_problem_dir
from lgp.runtime.harness.prompts import extract_json
from lgp.runtime.phase_agent import run_phase_agent
from lgp.runtime.planning_api import find_satisficing_plan_result, generate_benchmark_tasks
from lgp.runtime.runir_api import task_identity
from lgp.flow.benchmark_refinement.types import BenchmarkCreateRoute, BenchmarkProposeRoute
from lgp.runtime.shared import (
    write_json_once,
    append_event,
    copy_problem_pool,
    new_batch_rec,
    node_output_dir,
)
from lgp.flow import prompts


def _dict_value(data: dict[str, Any], key: str) -> dict[str, Any]:
    value = data.get(key)
    return cast(dict[str, Any], value) if isinstance(value, dict) else {}


def _dict_items(data: dict[str, Any], key: str) -> list[dict[str, Any]]:
    value = data.get(key)
    if not isinstance(value, list):
        return []
    return [cast(dict[str, Any], item) for item in cast(list[object], value) if isinstance(item, dict)]




def _artifact_summary(result: dict[str, Any] | None) -> dict[str, Any]:
    if not isinstance(result, dict):
        return {}
    artifacts = _dict_value(result, RunirKeys.ARTIFACTS)
    primary = _dict_value(result, RunirKeys.PRIMARY)
    summary: dict[str, Any] = {
        RunirKeys.OUTPUT_DIR: result.get(RunirKeys.OUTPUT_DIR) or artifacts.get(RunirKeys.OUTPUT_DIR),
        Keys.MANIFEST_JSON: artifacts.get(Keys.MANIFEST_JSON),
        Keys.SUMMARY_MD: artifacts.get(Keys.SUMMARY_MD),
        Keys.PROMPT_SUMMARY: result.get(Keys.PROMPT_SUMMARY),
    }
    for key in (RunirKeys.SIGNATURE, RunirKeys.COUNTS, Keys.INVALID):
        if key in primary:
            summary[key] = primary[key]
    for key in (Keys.TASK_NAME, Keys.TASK_STATUS, TyrKeys.SOLVED):
        if key in result:
            summary[key] = result[key]
    return summary


def sample_rejection_reason(sample: dict[str, Any]) -> str:
    primary = _dict_value(sample, RunirKeys.PRIMARY)
    source: dict[str, Any] = primary or sample
    parts = ["sample_generator produced no solvable benchmark task"]
    signature = source.get(RunirKeys.SIGNATURE)
    if signature:
        parts.append(f"generator signature: make_problem{signature}")
    counts = source.get(RunirKeys.COUNTS)
    if isinstance(counts, dict):
        parts.append(f"counts: {json.dumps(counts, sort_keys=True)}")
    invalid = source.get(Keys.INVALID)
    if isinstance(invalid, list) and invalid:
        for item in cast(list[object], invalid)[:3]:
            if not isinstance(item, dict):
                continue
            item = cast(dict[str, Any], item)
            cfg = item.get(RunirKeys.CONFIG)
            cfg_text = json.dumps(cfg, sort_keys=True) if isinstance(cfg, dict) else str(cfg)
            reason = item.get(Keys.REASON) or item.get(RunirKeys.KIND) or "invalid config"
            parts.append(f"invalid config {item.get(RunirKeys.INDEX, '?')}: {reason}; config={cfg_text}")
    return "; ".join(parts)


def _copy_text_once(src: Path, dst: Path) -> None:
    text = src.read_text(encoding="utf-8")
    with dst.open("x", encoding="utf-8") as fh:
        fh.write(text)


def _add_stat(shared: dict[str, Any], key: Keys, value: int = 1) -> None:
    shared[key] = int(shared.get(key, 0)) + value


def _identity_set(shared: dict[str, Any], key: str) -> set[str]:
    value = shared.setdefault(key, set())
    assert isinstance(value, set)
    return cast(set[str], value)


def _canonical_task_identity(
    shared: dict[str, Any], domain: Path, problem: Path
) -> str:
    return task_identity(shared, domain, problem)


def _batch_task_identity(
    shared: dict[str, Any], rec: dict[str, Any], name: str, source: Path
) -> str:
    identities = rec.get(Keys.TASK_IDENTITIES)
    if isinstance(identities, dict):
        identity = cast(dict[str, object], identities).get(name)
        if isinstance(identity, str):
            return identity
    return _canonical_task_identity(shared, shared["paths"].domain_pddl, source)


def _copy_task_once(source: Path, target: Path) -> None:
    if target.exists():
        if target.read_text(encoding="utf-8") != source.read_text(encoding="utf-8"):
            raise FileExistsError(target)
        return
    _copy_text_once(source, target)


def archive_staged_probes(
    shared: dict[str, Any], stage: dict[str, Any]
) -> dict[str, Any] | None:
    """Append one staged batch to the failure-neutral replay pool."""
    names = cast(list[str], stage.get(Keys.SOLVABLE) or [])
    if not names:
        return None
    pool_value = shared.get("adversary_replay_pool")
    if isinstance(pool_value, dict):
        pool = cast(dict[str, Any], pool_value)
    else:
        root = shared["paths"].output_dir / "adversary_probe_pool"
        problems = root / "problems"
        solvable = root / "solvable"
        problems.mkdir(parents=True, exist_ok=True)
        solvable.mkdir(parents=True, exist_ok=True)
        pool = new_batch_rec("adversary_replay_pool", problems, [])
        pool.update({
            Keys.ROLE: "adversary_replay",
            Keys.BASE_CONFIGS: [],
            Keys.TASK_CONFIGS: {},
            Keys.TASK_BASE_CONFIG_INDICES: {},
            Keys.TASK_IDENTITIES: {},
            Keys.SOURCE_BATCHES: [],
            Keys.UNSOLVABLE: [],
        })
        domain_source = Path(
            str(stage.get(Keys.DOMAIN_PDDL) or shared["paths"].domain_pddl)
        )
        domain_target = root / "domain.pddl"
        _copy_task_once(domain_source, domain_target)
        pool[Keys.DOMAIN_PDDL] = str(domain_target)
        shared["adversary_replay_pool"] = pool

    source_dir = solvable_problem_dir(stage)
    pool_dir = Path(str(pool[Keys.DIR]))
    pool_solvable = pool_dir.parent / "solvable"
    base_configs = cast(list[dict[str, Any]], pool[Keys.BASE_CONFIGS])
    base_offset = len(base_configs)
    base_configs.extend(cast(list[dict[str, Any]], stage.get(Keys.BASE_CONFIGS) or []))
    cast(list[dict[str, Any]], pool[Keys.CONFIGS]).extend(
        cast(list[dict[str, Any]], stage.get(Keys.CONFIGS) or [])
    )
    pool_task_configs = cast(dict[str, dict[str, Any]], pool[Keys.TASK_CONFIGS])
    stage_task_configs = cast(
        dict[str, dict[str, Any]], stage.get(Keys.TASK_CONFIGS) or {}
    )
    pool_indices = cast(dict[str, int], pool[Keys.TASK_BASE_CONFIG_INDICES])
    stage_indices = cast(
        dict[str, int], stage.get(Keys.TASK_BASE_CONFIG_INDICES) or {}
    )
    pool_identities = cast(dict[str, str], pool[Keys.TASK_IDENTITIES])
    stage_identities = cast(dict[str, str], stage.get(Keys.TASK_IDENTITIES) or {})
    copied: list[str] = []
    for name in names:
        source = source_dir / name
        if not source.exists():
            continue
        _copy_task_once(source, pool_dir / name)
        _copy_task_once(source, pool_solvable / name)
        cast(list[str], pool[Keys.SOLVABLE]).append(name)
        copied.append(name)
        if name in stage_task_configs:
            pool_task_configs[name] = stage_task_configs[name]
        pool_indices[name] = base_offset + stage_indices.get(name, 0)
        pool_identities[name] = stage_identities.get(
            name, _batch_task_identity(shared, stage, name, source)
        )
    cast(list[dict[str, Any]], pool[Keys.SOURCE_BATCHES]).append({
        TyrKeys.NAME: stage.get(TyrKeys.NAME),
        Keys.TASKS: copied,
        Keys.TASK_IDENTITIES: {
            name: pool_identities[name] for name in copied
        },
        "base_config_offset": base_offset,
    })
    pool[Keys.STATUS] = BatchStatus.SOLVABLE
    pool[Keys.REASON] = None
    return pool


def prepare_adversary_replay(shared: dict[str, Any]) -> bool:
    """Select the historical pool once for the newly committed policy."""
    pool_value = shared.get("adversary_replay_pool")
    if not isinstance(pool_value, dict):
        return False
    pool = cast(dict[str, Any], pool_value)
    if not pool.get(Keys.SOLVABLE):
        return False
    index = int(shared.get(Keys.SKETCH_INDEX, 0))
    replayed_value = shared.setdefault("adversary_replayed_sketch_indices", set())
    assert isinstance(replayed_value, set)
    replayed = cast(set[int], replayed_value)
    if index in replayed:
        return False
    replayed.add(index)
    shared["adversary_replay_active"] = True
    shared["staged_benchmark_batch"] = pool
    shared["current_batch"] = pool
    append_event(
        shared,
        "Adversary Replay",
        "Started",
        (
            f"Policy: {index}.\n"
            f"Input tasks: {len(cast(list[object], pool[Keys.SOLVABLE]))}.\n"
            "Next: Execute the complete historical adversarial probe pool."
        ),
    )
    return True


def expand_probe_configs(
    shared: dict[str, Any], base_configs: list[dict[str, Any]]
) -> tuple[list[dict[str, Any]], list[int], list[dict[str, Any]]]:
    config = shared["config"]
    accepts_seed = bool(shared.get(Keys.GENERATOR_ACCEPTS_SEED, False))
    cursor = int(shared["adversary_task_seed_cursor"])
    expanded: list[dict[str, Any]] = []
    base_indices: list[int] = []
    seed_windows: list[dict[str, Any]] = []
    for base_index, base_config in enumerate(base_configs):
        seed_start = cursor
        seed_stop = seed_start + config.adversary_max_seed_attempts
        if accepts_seed:
            for seed in range(seed_start, seed_stop):
                expanded.append({**base_config, "seed": seed})
                base_indices.append(base_index)
            cursor = seed_stop
        else:
            expanded.append(dict(base_config))
            base_indices.append(base_index)
        # ``seed_stop`` is the exclusive end of the assigned seed window.
        seed_windows.append({
            RunirKeys.INDEX: base_index + 1,
            RunirKeys.CONFIG: base_config,
            Keys.SEED_START: seed_start if accepts_seed else None,
            Keys.SEED_STOP: seed_stop if accepts_seed else None,
        })
    if accepts_seed:
        shared["adversary_task_seed_cursor"] = cursor
        _add_stat(shared, Keys.N_SEEDS_ATTEMPTED, len(expanded))
    return expanded, base_indices, seed_windows


def stage_agentic_benchmark_batch(
    shared: dict[str, Any], base_configs: list[dict[str, Any]], *, intent: str = ""
) -> dict[str, Any]:
    """Generate and solvability-filter a probe without adding it to training."""
    config = shared["config"]
    batches = cast(list[dict[str, Any]], shared["train_batches"])
    out_root = node_output_dir(shared)
    attempt_dir = out_root / "attempts" / "attempt_001"
    generated_root = attempt_dir / "generated_batch"
    staged_dir = generated_root / "problems"
    generated_root.mkdir(parents=True, exist_ok=True)
    batch_name = f"agent_probe_{int(shared.get('adversary_iters', 0)):03d}"
    expanded_configs, base_indices, seed_windows = expand_probe_configs(shared, base_configs)
    rec: dict[str, Any] = new_batch_rec(batch_name, staged_dir, expanded_configs)
    rec[Keys.BASE_CONFIGS] = base_configs
    rec[Keys.TASK_CONFIGS] = {}
    rec[Keys.TASK_BASE_CONFIG_INDICES] = {}
    rec[Keys.TASK_IDENTITIES] = {}
    rec[Keys.SOURCE_BATCHES] = seed_windows
    rec[Keys.ZERO_SOLVABLE_CONFIGS] = 0
    rec[Keys.GENERATOR_ACCEPTS_SEED] = bool(
        shared.get(Keys.GENERATOR_ACCEPTS_SEED, False)
    )
    rec[Keys.ROLE] = "adversary_probe"
    rec[Keys.INTENT] = intent
    rec[Keys.STATUS] = BatchStatus.DISCARDED
    rec[Keys.REASON] = "no proposed solvable task"
    rec[RunirKeys.ARTIFACTS] = {}
    rejected_tasks: list[dict[str, Any]] = []
    rec[Keys.REJECTED_TASKS] = rejected_tasks
    solved_per_config = [0] * len(base_configs)

    try:
        sample = generate_benchmark_tasks(
            config,
            output_dir=attempt_dir / "sample",
            batch_name=batch_name,
            configs=expanded_configs,
        )
    except Exception as exc:
        rec[Keys.REASON] = "sample_generator tool failure"
        rec[Keys.TOOL_ERROR] = str(exc)
        shared["current_batch"] = rec
        shared["staged_benchmark_batch"] = rec
        append_event(
            shared, "Adversary Benchmark Create", "Tool Error",
            f"Outcome: Sample generation failed.\nDetails: {str(exc)[-1000:]}\nNext: Stop and report the integration error.",
        )
        return rec

    artifacts = cast(dict[str, Any], rec[RunirKeys.ARTIFACTS])
    artifacts[Keys.SAMPLE] = _artifact_summary(sample)
    primary = _dict_value(sample, RunirKeys.PRIMARY)
    invalid = _dict_items(primary, Keys.INVALID)
    _add_stat(shared, Keys.N_INVALID_PROBES, len(invalid))
    domain_value = primary.get(RunirKeys.DOMAIN_PATH)
    problem_value = primary.get(Keys.PROBLEM_DIR)
    domain_pddl = Path(domain_value) if domain_value else None
    problem_dir = Path(problem_value) if problem_value else None
    generated = [item for item in _dict_items(sample, Keys.ITEMS) if item.get(TyrKeys.NAME)]

    if domain_pddl is not None and domain_pddl.exists():
        _copy_text_once(domain_pddl, generated_root / "domain.pddl")
        rec[Keys.DOMAIN_PDDL] = str(generated_root / "domain.pddl")

    if generated and problem_dir is not None and problem_dir.exists():
        solvability_artifacts: list[dict[str, Any]] = []
        artifacts[Keys.SOLVABILITY] = solvability_artifacts
        solvability_root = attempt_dir / "solvability"
        staged_dir.mkdir(parents=True, exist_ok=True)
        solvable_dir = generated_root / "solvable"
        solvable_dir.mkdir(parents=True, exist_ok=True)
        generated_identities = _identity_set(
            shared, "adversary_generated_task_identities"
        )
        solvable_identities = _identity_set(
            shared, "adversary_solvable_task_identities"
        )
        for item in generated:
            raw_index = item.get(RunirKeys.INDEX)
            if not isinstance(raw_index, int) or not 1 <= raw_index <= len(expanded_configs):
                continue
            base_index = base_indices[raw_index - 1]
            task_config_value = item.get(RunirKeys.CONFIG)
            task_config = (
                cast(dict[str, Any], task_config_value)
                if isinstance(task_config_value, dict)
                else expanded_configs[raw_index - 1]
            )
            source_name = str(item[TyrKeys.NAME])
            source = problem_dir / source_name
            if not source.exists():
                continue
            try:
                identity = _canonical_task_identity(
                    shared,
                    shared["paths"].domain_pddl,
                    source,
                )
            except Exception as exc:
                _add_stat(shared, Keys.N_SOLVABILITY_REJECTED_PROBES)
                rejected_tasks.append({
                    TyrKeys.TASK: source_name,
                    RunirKeys.CONFIG: task_config,
                    Keys.REASON: "invalid generated task",
                    Keys.DETAIL: str(exc),
                })
                continue
            if identity in generated_identities:
                if identity in solvable_identities:
                    solved_per_config[base_index] += 1
                rejected_tasks.append({
                    TyrKeys.TASK: source_name,
                    RunirKeys.CONFIG: task_config,
                    Keys.REASON: "duplicate solvable probe",
                    Keys.DETAIL: "same canonical planning task as an earlier generated probe",
                })
                continue
            generated_identities.add(identity)
            try:
                solv = find_satisficing_plan_result(
                    domain_file=str(domain_pddl or shared["paths"].domain_pddl),
                    problem_file=str(source),
                    output_dir=solvability_root / source.stem,
                    max_num_states=config.solvability_max_num_states,
                    max_time_seconds=config.solvability_max_time_s,
                )
            except Exception as exc:
                _add_stat(shared, Keys.N_SOLVABILITY_REJECTED_PROBES)
                rejected_tasks.append({
                    TyrKeys.TASK: source_name,
                    RunirKeys.CONFIG: task_config,
                    Keys.REASON: "solvability tool failure",
                    Keys.DETAIL: str(exc),
                    Keys.ARTIFACT_DIR: str(solvability_root / source.stem),
                })
                append_event(
                    shared, "Adversary Benchmark Solvability", "Rejected",
                    (
                        f"Input task: {source_name}\n"
                        f"Limits: {config.solvability_max_num_states:,} states; {config.solvability_max_time_s:g} s wall\n"
                        "Outcome: The solvability check failed; the task was not staged.\n"
                        f"Details: {str(exc)[-1000:]}\n"
                        "Next: Continue with the remaining generated tasks."
                    ),
                )
                continue
            summary = _artifact_summary(solv)
            summary[Keys.PROBLEM] = source_name
            summary[RunirKeys.CONFIG] = task_config
            solvability_artifacts.append(summary)
            if solv.get(TyrKeys.SOLVED) is not True:
                _add_stat(shared, Keys.N_SOLVABILITY_REJECTED_PROBES)
                rejected_tasks.append({
                    TyrKeys.TASK: source_name,
                    RunirKeys.CONFIG: task_config,
                    Keys.REASON: "not solved",
                })
                continue

            solvable_names = cast(list[str], rec[Keys.SOLVABLE])
            solved_per_config[base_index] += 1
            new_name = f"{batch_name}-{len(solvable_names) + 1:03d}.pddl"
            _copy_text_once(source, staged_dir / new_name)
            _copy_text_once(source, solvable_dir / new_name)
            solvable_names.append(new_name)
            cast(dict[str, dict[str, Any]], rec[Keys.TASK_CONFIGS])[new_name] = task_config
            cast(dict[str, int], rec[Keys.TASK_BASE_CONFIG_INDICES])[new_name] = base_index
            cast(dict[str, str], rec[Keys.TASK_IDENTITIES])[new_name] = identity
            solvable_identities.add(identity)
            shared[Keys.N_SOLVABLE_PROBES] = len(solvable_identities)

    zero_solvable_configs = sum(count == 0 for count in solved_per_config)
    if cast(list[str], rec[Keys.SOLVABLE]):
        rec[Keys.STATUS] = BatchStatus.STAGED
        rec[Keys.REASON] = (
            f"{zero_solvable_configs} configuration(s) produced no solvable probe"
            if zero_solvable_configs else None
        )
    else:
        rec[Keys.REASON] = (
            rejected_tasks[0].get(Keys.REASON)
            if rejected_tasks
            else sample_rejection_reason(sample)
        )
    rec[Keys.ZERO_SOLVABLE_CONFIGS] = zero_solvable_configs
    write_json_once(generated_root / "batches.json", {
        Keys.CURRENT_BATCH: rec,
        Keys.BATCHES: batches,
    })
    shared["staged_benchmark_batch"] = rec
    shared["latest_adversary_probe_batch"] = rec
    shared["current_batch"] = rec
    archive_staged_probes(shared, rec)
    append_event(
        shared, "Adversary Benchmark Create", "Complete",
        (
            f"Batch: {batch_name}\n"
            f"Outcome: Staged {len(cast(list[str], rec[Keys.SOLVABLE]))} solvable task(s) "
            f"from {len(base_configs)} seedless configuration(s); status {rec[Keys.STATUS]}.\n"
            f"Details: Intent: {intent or '(none)'}.\n"
            "Next: Execute the policy on the staged probes."
        ),
    )
    return rec


def promote_staged_failures(
    shared: dict[str, Any], failing_tasks: list[str]
) -> dict[str, Any] | None:
    stage_value = shared.pop("staged_benchmark_batch", None)
    if not isinstance(stage_value, dict):
        return None
    stage = cast(dict[str, Any], stage_value)
    failures = set(failing_tasks)
    selected = [
        name for name in cast(list[str], stage.get(Keys.SOLVABLE, [])) if name in failures
    ]
    if not selected:
        return None

    batches = cast(list[dict[str, Any]], shared["train_batches"])
    root = node_output_dir(shared, "promoted_batch")
    problems = root / "problems"
    solvable = root / "solvable"
    problems.mkdir(parents=True, exist_ok=True)
    solvable.mkdir(parents=True, exist_ok=True)
    source_dir = solvable_problem_dir(stage)
    task_configs = cast(dict[str, dict[str, Any]], stage.get(Keys.TASK_CONFIGS) or {})
    task_base_config_indices = cast(
        dict[str, int], stage.get(Keys.TASK_BASE_CONFIG_INDICES) or {}
    )
    task_identities = cast(dict[str, str], stage.get(Keys.TASK_IDENTITIES) or {})
    promoted_identities = _identity_set(
        shared, "adversary_promoted_task_identities"
    )
    matched_sources = 0
    promoted_configs: list[dict[str, Any]] = []
    promoted_names: list[str] = []
    promoted_task_configs: dict[str, dict[str, Any]] = {}
    promoted_task_base_config_indices: dict[str, int] = {}
    promoted_task_identities: dict[str, str] = {}
    for name in selected:
        source = source_dir / name
        if not source.exists():
            continue
        matched_sources += 1
        identity = task_identities.get(
            name, _batch_task_identity(shared, stage, name, source)
        )
        if identity in promoted_identities:
            continue
        promoted_identities.add(identity)
        _copy_text_once(source, problems / name)
        _copy_text_once(source, solvable / name)
        promoted_names.append(name)
        promoted_task_identities[name] = identity
        if name in task_configs:
            promoted_configs.append(task_configs[name])
            promoted_task_configs[name] = task_configs[name]
        if name in task_base_config_indices:
            promoted_task_base_config_indices[name] = task_base_config_indices[name]
    if not matched_sources:
        return None
    if not promoted_names:
        shared["current_batch"] = stage
        append_event(
            shared, "Adversary Benchmark Promotion", "Duplicate",
            (
                "Outcome: Every explicit failing task was already present in the unique learning pool.\n"
                "Next: Reuse the existing failure-only pool without adding provenance."
            ),
        )
        return stage

    batch_name = str(stage[TyrKeys.NAME])
    rec = new_batch_rec(batch_name, problems, promoted_configs)
    rec[Keys.SOLVABLE] = promoted_names
    rec[Keys.STATUS] = BatchStatus.SOLVABLE
    rec[Keys.ROLE] = "adversary_attack"
    rec[Keys.INTENT] = stage.get(Keys.INTENT)
    rec[Keys.BASE_CONFIGS] = stage.get(Keys.BASE_CONFIGS, [])
    rec[Keys.TASK_CONFIGS] = promoted_task_configs
    rec[Keys.TASK_BASE_CONFIG_INDICES] = promoted_task_base_config_indices
    rec[Keys.TASK_IDENTITIES] = promoted_task_identities
    rec[Keys.SOURCE_BATCHES] = stage.get(Keys.SOURCE_BATCHES, [])
    rec[Keys.ZERO_SOLVABLE_CONFIGS] = stage.get(Keys.ZERO_SOLVABLE_CONFIGS, 0)
    rec[Keys.GENERATOR_ACCEPTS_SEED] = stage.get(Keys.GENERATOR_ACCEPTS_SEED, False)
    domain_value = stage.get(Keys.DOMAIN_PDDL)
    if domain_value and Path(str(domain_value)).exists():
        _copy_text_once(Path(str(domain_value)), root / "domain.pddl")
        rec[Keys.DOMAIN_PDDL] = str(root / "domain.pddl")
    batches.append(rec)
    shared["current_batch"] = rec
    shared[Keys.N_PROMOTED_TASKS] = len(promoted_identities)
    write_json_once(root / "batches.json", {
        Keys.CURRENT_BATCH: rec,
        Keys.BATCHES: batches,
    })
    append_event(
        shared, "Adversary Benchmark Promotion", "Complete",
        (
            f"Batch: {batch_name}\n"
            f"Outcome: Promoted {len(promoted_names)} execution/proof counterexample task(s).\n"
            "Next: Update the generator's failure-only learning pool."
        ),
    )
    return rec


def release_staged_benchmark(shared: dict[str, Any]) -> None:
    shared.pop("staged_benchmark_batch", None)
    if shared.get("adversary_replay_active"):
        shared["current_batch"] = shared.get("latest_adversary_probe_batch")

def validate_benchmark_proposal(data: object, *, batch_size: int) -> dict[str, Any]:
    if not isinstance(data, dict):
        raise ValueError("benchmark_propose must return a JSON object")
    obj = cast(dict[str, Any], data)
    configs_value = obj.get(Keys.CONFIGS)
    if not isinstance(configs_value, list):
        raise ValueError(f"benchmark_propose proposal must contain exactly {batch_size} config(s)")
    configs = cast(list[object], configs_value)
    if len(configs) != batch_size:
        raise ValueError(f"benchmark_propose proposal must contain exactly {batch_size} config(s)")
    clean_configs: list[dict[str, Any]] = []
    for cfg_value in configs:
        if not isinstance(cfg_value, dict) or not cfg_value:
            raise ValueError("benchmark_propose proposal contained an invalid config object")
        cfg = cast(dict[str, Any], cfg_value)
        clean = {
            key: value
            for key, value in cfg.items()
            if key.strip() and (isinstance(value, (str, int, float, bool)) or value is None)
        }
        if not clean:
            raise ValueError("benchmark_propose proposal contained an invalid config object")
        clean_configs.append(clean)
    try:
        verdict = BenchmarkVerdictStatus(str(obj.get(Keys.VERDICT) or BenchmarkVerdictStatus.PROBE).upper())
    except ValueError:
        verdict = BenchmarkVerdictStatus.PROBE
    return {
        Keys.VERDICT: verdict,
        Keys.INTENT: str(obj.get(Keys.INTENT) or obj.get(Keys.NOTES) or ""),
        Keys.CONFIGS: clean_configs,
        Keys.NOTES: str(obj.get(Keys.NOTES) or ""),
    }


def validate_learning_benchmark_proposal(
    data: object, *, num_configs: int
) -> dict[str, Any]:
    proposal = validate_benchmark_proposal(data, batch_size=num_configs)
    if any(
        any(key.strip() == "seed" for key in config)
        for config in cast(list[dict[str, Any]], proposal[Keys.CONFIGS])
    ):
        raise ValueError("benchmark_propose configs must omit orchestrator-owned seed")
    return proposal


def exec_benchmark_propose(shared: dict[str, Any]) -> None:
    run_phase_agent(shared, "adversary", "benchmark_propose", prompts.build_benchmark(shared))
    return None


def post_benchmark_propose(shared: dict[str, Any]) -> BenchmarkProposeRoute:
    d = shared["adversary"]
    out = node_output_dir(shared)
    result = d.get("last_result")
    text = result.text if result is not None else ""
    raw = extract_json(text or "")
    proposal: dict[str, Any] | None = None
    if raw is None:
        reason = "adversary benchmark agent did not return JSON"
        write_json_once(out / "benchmark_proposal_error.json", {RunirKeys.ERROR: reason})
    else:
        try:
            proposal = validate_learning_benchmark_proposal(
                json.loads(raw), num_configs=shared["config"].adversary_num_configs
            )
        except (json.JSONDecodeError, ValueError) as exc:
            reason = str(exc)
            write_json_once(out / "benchmark_proposal_error.json", {RunirKeys.ERROR: reason, Keys.RAW_JSON: raw})
        else:
            proposal_path = out / "benchmark_proposal.json"
            write_json_once(proposal_path, proposal)
            shared["pending_benchmark_proposal"] = proposal
            shared["pending_benchmark_proposal_file"] = str(proposal_path)
            d["signal"] = proposal.get(Keys.VERDICT, BenchmarkVerdictStatus.PROBE)
            write_json_once(out / "meta.json", {
                Keys.VERDICT: d["signal"],
                Keys.ADVERSARY_ROUND: shared.get("adversary_round"),
                Keys.PROPOSAL: proposal,
            })
            shared["last_benchmark_proposal"] = proposal
            _add_stat(shared, Keys.N_PROPOSED_CONFIGS, len(proposal[Keys.CONFIGS]))
            append_event(
                shared, "Adversary Benchmark Propose", "Complete",
                (
                    f"Attempt: {shared.get('adversary_iters', 0)}.\n"
                    f"Outcome: Accepted {len(proposal[Keys.CONFIGS])} task configuration(s).\n"
                    f"Details: Verdict: {d['signal']}; intent: {proposal.get(Keys.INTENT) or '(none)'}.\n"
                    "Next: Generate and filter the benchmark tasks."
                ),
            )
            return "ok"

    rec: dict[str, Any] = {Keys.STATUS: BatchStatus.REJECTED, Keys.REASON: reason, Keys.SOLVABLE: []}
    d["signal"] = BenchmarkVerdictStatus.PROBE
    write_json_once(out / "meta.json", {
        Keys.VERDICT: d["signal"],
        Keys.ADVERSARY_ROUND: shared.get("adversary_round"),
        Keys.PROPOSAL: None,
        Keys.BATCH: rec,
    })
    _record_benchmark_history(shared, proposal=None, rec=rec, out=out)
    shared["last_benchmark_proposal"] = None
    return _route_benchmark_rejection(shared, rec)


def _record_benchmark_history(shared: dict[str, Any], *, proposal: dict[str, Any] | None,
                              rec: dict[str, Any], out: Path,
                              proposal_file: str | None = None) -> None:
    attempt = len(shared.setdefault("benchmark_proposal_history", [])) + 1
    history_entry = {
        Keys.ATTEMPT: attempt,
        Keys.ADVERSARY_ROUND: shared.get("adversary_round"),
        Keys.STATUS: rec.get(Keys.STATUS),
        Keys.REASON: rec.get(Keys.REASON),
        Keys.INTENT: proposal.get(Keys.INTENT) if proposal else None,
        Keys.CONFIGS: proposal.get(Keys.CONFIGS) if proposal else None,
        Keys.SOLVABLE: rec.get(Keys.SOLVABLE),
        Keys.REJECTED_TASKS: rec.get(Keys.REJECTED_TASKS),
        Keys.TASK_CONFIGS: rec.get(Keys.TASK_CONFIGS),
        Keys.SOURCE_BATCHES: rec.get(Keys.SOURCE_BATCHES),
        Keys.ZERO_SOLVABLE_CONFIGS: rec.get(Keys.ZERO_SOLVABLE_CONFIGS),
        Keys.GENERATOR_ACCEPTS_SEED: rec.get(Keys.GENERATOR_ACCEPTS_SEED),
        Keys.PROPOSAL_FILE: proposal_file or (str(out / "benchmark_proposal.json") if (out / "benchmark_proposal.json").exists() else None),
        Keys.BATCH_FILE: str(out / "attempts" / "attempt_001" / "outcome.json") if (out / "attempts" / "attempt_001" / "outcome.json").exists() else None,
        Keys.ERROR_FILE: str(out / "benchmark_proposal_error.json") if (out / "benchmark_proposal_error.json").exists() else None,
    }
    shared["benchmark_proposal_history"].append(history_entry)
    shared[Keys.LAST_TASK_OUTCOME] = history_entry


def _route_benchmark_rejection(shared: dict[str, Any], rec: dict[str, Any]) -> BenchmarkCreateRoute:
    shared["benchmark_rejection"] = rec.get(Keys.REASON) or "proposal produced no solvable benchmark tasks"
    if shared["adversary_iters"] >= shared["config"].adversary_max_iters:
        shared["done_reason"] = shared.get("done_reason") or DoneReason.BENCHMARK_CAP
        append_event(
            shared, "Adversary Benchmark", "Stopped",
            (
                f"Limits: {shared['config'].adversary_max_iters} adversary iterations.\n"
                f"Outcome: {shared['benchmark_rejection']}.\n"
                "Next: Finalize without another benchmark proposal."
            ),
        )
        return "failed"
    append_event(
        shared, "Adversary Benchmark", "Retrying",
        (
            f"Attempt: {shared['adversary_iters']} of {shared['config'].adversary_max_iters}.\n"
            f"Outcome: {shared['benchmark_rejection']}.\n"
            "Next: Ask the adversary for another proposal."
        ),
    )
    return "retry"


def post_benchmark_create(shared: dict[str, Any]) -> BenchmarkCreateRoute:
    out = node_output_dir(shared)
    proposal_value = shared.pop("pending_benchmark_proposal", None)
    proposal_file_value = shared.pop("pending_benchmark_proposal_file", None)
    if not isinstance(proposal_value, dict):
        rec: dict[str, Any] = {
            Keys.STATUS: BatchStatus.REJECTED,
            Keys.REASON: "missing benchmark proposal",
            Keys.SOLVABLE: [],
        }
        return _route_benchmark_rejection(shared, rec)
    proposal = cast(dict[str, Any], proposal_value)
    proposal_file = str(proposal_file_value) if proposal_file_value is not None else None
    attempt_dir = out / "attempts" / "attempt_001"
    attempt_dir.mkdir(parents=True, exist_ok=True)
    write_json_once(attempt_dir / "meta.json", {
        Keys.ATTEMPT: 1,
        Keys.ADVERSARY_ROUND: shared.get("adversary_round"),
        Keys.PROPOSAL_FILE: proposal_file,
        Keys.INTENT: proposal.get(Keys.INTENT),
        Keys.CONFIGS: proposal.get(Keys.CONFIGS),
    })
    write_json_once(attempt_dir / "benchmark_proposal.json", proposal)
    rec = stage_agentic_benchmark_batch(
        shared, proposal[Keys.CONFIGS], intent=proposal[Keys.INTENT]
    )
    write_json_once(out / "meta.json", {
        Keys.VERDICT: shared.get("adversary", {}).get("signal", BenchmarkVerdictStatus.PROBE),
        Keys.ADVERSARY_ROUND: shared.get("adversary_round"),
        Keys.PROPOSAL: proposal,
        Keys.BATCH: rec,
    })
    write_json_once(attempt_dir / "outcome.json", rec)
    _record_benchmark_history(
        shared, proposal=proposal, rec=rec, out=out, proposal_file=proposal_file
    )

    if rec.get(Keys.TOOL_ERROR):
        shared["boundary_reason"] = (
            rec.get(Keys.TOOL_ERROR)
            or rec.get(Keys.REASON)
            or "benchmark creation tool failure"
        )
        return "failed"

    if rec.get(Keys.SOLVABLE):
        copy_problem_pool(shared, rec, out / "staged_batch")
    append_event(
        shared, "Adversary Benchmark", "Routing",
        (
            f"Batch: {rec[TyrKeys.NAME]}\n"
            f"Outcome: Staged {len(rec.get(Keys.SOLVABLE, []))} solvable probe task(s); "
            "none have entered the learning pool.\n"
            f"Details: Verdict: {shared.get('adversary', {}).get('signal', BenchmarkVerdictStatus.PROBE)}; "
            f"intent: {proposal.get(Keys.INTENT) or '(none)'}.\n"
            "Next: Execute the policy sequentially on the staged probes."
        ),
    )
    return "ok"
