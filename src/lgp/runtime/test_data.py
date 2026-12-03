"""Generate a separate held-out OOD task set after learning is sealed."""

from __future__ import annotations

import argparse
from collections.abc import Iterable, Mapping
import hashlib
import json
from pathlib import Path
import re
import sys
import time
from typing import Any, cast

from pyrunir_mcp.keys import Keys as RunirKeys
from pytyr_mcp.keys import Keys as TyrKeys

from lgp.enums import DoneReason, TestDataStatus
from lgp.flow import prompts
from lgp.keys import Keys
from lgp.model_profiles import CODEX_REASONING_EFFORTS
from lgp.flow.benchmark_refinement.runtime import validate_benchmark_proposal

from .config import RunConfig
from .harness.agent import run_agent
from .harness.prompts import extract_json
from .paths import Paths, make_paths
from .planning_api import generate_benchmark_tasks
from .run_result import classify
from .shared import write_json_once, write_once

_COMMENT_RE = re.compile(r";[^\n]*")


def config_fingerprint(config: Mapping[str, object]) -> str:
    canonical = json.dumps(config, sort_keys=True, separators=(",", ":"), ensure_ascii=True)
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def seedless_config(config: Mapping[str, object]) -> dict[str, object]:
    """Return the generator configuration identity independent of sampling seed."""
    return {key: value for key, value in config.items() if key != "seed"}


def _normalize_pddl(text: str) -> tuple[str, bool]:
    text = _COMMENT_RE.sub("", text)
    tokens = re.findall(r"\(|\)|[^\s()]+", text.casefold())
    is_problem = False
    for index in range(len(tokens) - 2):
        if tokens[index : index + 2] == ["(", "problem"]:
            tokens[index + 2] = "<problem-name>"
            is_problem = True
            break
    return " ".join(tokens), is_problem


def pddl_fingerprint(text: str) -> str:
    canonical, _ = _normalize_pddl(text)
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def _dicts(value: object) -> list[dict[str, Any]]:
    if not isinstance(value, list):
        return []
    return [
        cast(dict[str, Any], item)
        for item in cast(list[object], value)
        if isinstance(item, dict)
    ]


def _training_configs(shared: dict[str, Any]) -> list[dict[str, Any]]:
    configs: list[dict[str, Any]] = []
    for batch in _dicts(shared.get("train_batches")):
        configs.extend(_dicts(batch.get(Keys.CONFIGS)))
    for proposal in _dicts(shared.get("benchmark_proposal_history")):
        configs.extend(_dicts(proposal.get(Keys.CONFIGS)))
    return configs


def _unique_seedless_configs(
    configs: Iterable[Mapping[str, object]],
) -> list[dict[str, object]]:
    unique: dict[str, dict[str, object]] = {}
    for config in configs:
        base = seedless_config(config)
        unique.setdefault(config_fingerprint(base), base)
    return list(unique.values())


def _compact_proposal_history(shared: dict[str, Any]) -> list[dict[str, object]]:
    result: list[dict[str, object]] = []
    for proposal in _dicts(shared.get("benchmark_proposal_history")):
        record: dict[str, object] = {
            Keys.CONFIGS: _unique_seedless_configs(_dicts(proposal.get(Keys.CONFIGS))),
        }
        for key in (Keys.INTENT, Keys.STATUS, Keys.REASON):
            if key in proposal:
                record[key] = proposal[key]
        result.append(record)
    return result


def _compact_test_round(record: dict[str, Any]) -> dict[str, object]:
    compact: dict[str, object] = {
        Keys.PROPOSAL_ROUND: record.get(Keys.PROPOSAL_ROUND),
        Keys.STATUS: record.get(Keys.STATUS),
        Keys.ACCEPTED_COUNT: record.get(Keys.ACCEPTED_COUNT, 0),
        Keys.CONFIGS: _unique_seedless_configs(_dicts(record.get(Keys.CONFIGS))),
    }
    if record.get(Keys.REASON):
        compact[Keys.REASON] = record[Keys.REASON]
    rejection_reasons = {
        str(rejection.get(Keys.REASON))
        for rejection in _dicts(record.get(Keys.REJECTED_TASKS))
        if rejection.get(Keys.REASON)
    }
    if rejection_reasons:
        compact[Keys.REJECTED_TASKS] = sorted(rejection_reasons)
    return compact


def _accepted_configs(history: list[dict[str, Any]]) -> list[dict[str, Any]]:
    accepted: dict[str, dict[str, Any]] = {}
    for record in history:
        for task in _dicts(record.get(Keys.TASKS)):
            config = task.get(RunirKeys.CONFIG)
            if isinstance(config, dict):
                typed_config = cast(dict[str, Any], config)
                accepted.setdefault(config_fingerprint(typed_config), typed_config)
    return list(accepted.values())


def _training_index(
    shared: dict[str, Any],
    paths: Paths,
) -> tuple[dict[str, Any], set[str], set[str]]:
    config_records: list[dict[str, Any]] = []
    config_fingerprints: set[str] = set()
    for config in _training_configs(shared):
        base = seedless_config(config)
        fingerprint = config_fingerprint(base)
        if fingerprint in config_fingerprints:
            continue
        config_fingerprints.add(fingerprint)
        config_records.append({
            RunirKeys.CONFIG: base,
            Keys.CONFIG_FINGERPRINT: fingerprint,
        })

    task_records: dict[str, str] = {}
    for problem in sorted(paths.output_dir.rglob("*.pddl")):
        if paths.finalize_dir in problem.parents:
            continue
        try:
            text = problem.read_text(encoding="utf-8")
        except OSError:
            continue
        normalized, is_problem = _normalize_pddl(text)
        if not is_problem:
            continue
        fingerprint = hashlib.sha256(normalized.encode("utf-8")).hexdigest()
        task_records.setdefault(
            fingerprint,
            problem.relative_to(paths.output_dir).as_posix(),
        )
    return (
        {
            Keys.CONFIGS: config_records,
            Keys.TASKS: [
                {Keys.PATH: path, Keys.PDDL_FINGERPRINT: fingerprint}
                for fingerprint, path in task_records.items()
            ],
        },
        config_fingerprints,
        set(task_records),
    )


def _parse_proposal(text: str, batch_size: int) -> dict[str, Any]:
    raw = extract_json(text)
    if raw is None:
        raise ValueError("held-out adversary did not return JSON")
    return validate_benchmark_proposal(json.loads(raw), batch_size=batch_size)


def _winner_policy_path(shared: dict[str, Any]) -> Path:
    value = shared.get(Keys.WINNER_SKETCH)
    if isinstance(value, (str, Path)):
        return Path(value)
    return cast(Paths, shared["paths"]).final_sketch


def _prompt(
    shared: dict[str, Any],
    training_index: dict[str, Any],
    history: list[dict[str, Any]],
    accepted_count: int,
    batch_size: int,
) -> str:
    config = cast(RunConfig, shared["config"])
    paths = cast(Paths, shared["paths"])
    winner_policy = _winner_policy_path(shared)
    return prompts.render_template(
        "test_data.md.j2",
        domain_name=config.domain_name,
        domain_pddl=paths.domain_pddl.as_posix(),
        domain_pddl_text=paths.domain_pddl.read_text(encoding="utf-8"),
        winner_policy=winner_policy.as_posix(),
        winner_policy_text=winner_policy.read_text(encoding="utf-8"),
        generator_signature=shared.get("generator_signature") or "make_problem(<generator config JSON>)",
        generator_source_path=shared.get("generator_source_path") or paths.generator_py.as_posix(),
        generator_source=shared.get("generator_source") or "(generator source unavailable)",
        training_configs=json.dumps(
            [record[RunirKeys.CONFIG] for record in _dicts(training_index.get(Keys.CONFIGS))],
            indent=2,
            sort_keys=True,
            default=str,
        ),
        proposal_history=json.dumps(
            _compact_proposal_history(shared), indent=2, sort_keys=True, default=str
        ),
        previous_test_rounds=json.dumps(
            [_compact_test_round(record) for record in history],
            indent=2,
            sort_keys=True,
            default=str,
        ),
        accepted_configs=json.dumps(
            _accepted_configs(history), indent=2, sort_keys=True, default=str
        ),
        accepted_count=accepted_count,
        target_count=config.test_data_target_tasks,
        batch_size=batch_size,
        config_examples=json.dumps(
            [
                {"<generator_param>": f"<json value for configuration {index}>"}
                for index in range(1, batch_size + 1)
            ],
            indent=2,
        ),
        **{
            Keys.LAST_TASK_OUTCOME.value: json.dumps(
                _compact_test_round(history[-1]) if history else {},
                indent=2,
                sort_keys=True,
                default=str,
            )
        },
    )


def _item_config(
    item: dict[str, Any],
    configs: list[dict[str, Any]],
) -> dict[str, Any] | None:
    value = item.get(RunirKeys.CONFIG)
    if isinstance(value, dict):
        return cast(dict[str, Any], value)
    index = item.get(RunirKeys.INDEX)
    if isinstance(index, int) and 1 <= index <= len(configs):
        return configs[index - 1]
    return None


def _summary(payload: dict[str, Any]) -> str:
    timings = cast(dict[str, object], payload[Keys.TIMINGS])
    lines = [
        "# Held-Out OOD Test Data",
        "",
        f"- Status: `{payload[Keys.STATUS]}`",
        f"- Target tasks: {payload[Keys.TARGET_COUNT]}",
        f"- Accepted tasks: {payload[Keys.ACCEPTED_COUNT]}",
        f"- Batch size: {payload[Keys.TEST_DATA_BATCH_SIZE]}",
        f"- Proposal rounds: {payload[Keys.PROPOSAL_ROUND]}",
        f"- Proposal-round limit: {payload[Keys.MAX_TEST_DATA_ITERS]}",
        f"- Agent calls: {timings[Keys.N_AGENT_CALLS]}",
        f"- Agentic wall time: {timings[Keys.AGENTIC_S]} s",
        f"- Non-agentic wall time: {timings[Keys.NON_AGENTIC_S]} s",
        f"- Total wall time: {timings[Keys.TOTAL_S]} s",
        "",
        "The learned policy was not executed or proved on these tasks.",
    ]
    reason = payload.get(Keys.REASON)
    if reason:
        lines.extend(["", f"Reason: {reason}"])
    error = payload.get(RunirKeys.ERROR)
    if error:
        lines.extend(["", f"Error: `{error}`"])
    tasks = _dicts(payload.get(Keys.TASKS))
    if tasks:
        lines.extend([
            "",
            "| Rank | Task | Config |",
            "| ---: | --- | --- |",
        ])
        for task in tasks:
            config = json.dumps(task.get(RunirKeys.CONFIG), sort_keys=True).replace("|", "\\|")
            lines.append(
                f"| {task[Keys.DIFFICULTY_RANK]} | {task[TyrKeys.NAME]} | `{config}` |"
            )
    return "\n".join(lines) + "\n"


def generate_test_data(shared: dict[str, Any]) -> dict[str, Any]:
    """Contain held-out setup failures so learning success remains unchanged."""
    try:
        return _generate_test_data(shared)
    except Exception as exc:  # noqa: BLE001 - held-out failures are isolated
        config = cast(RunConfig, shared["config"])
        paths = cast(Paths, shared["paths"])
        root = paths.test_data_dir
        root.mkdir(parents=True, exist_ok=True)
        error = f"{type(exc).__name__}: {exc}"
        payload: dict[str, Any] = {
            Keys.STATUS: TestDataStatus.ERROR,
            Keys.TARGET_COUNT: config.test_data_target_tasks,
            Keys.ACCEPTED_COUNT: 0,
            Keys.TEST_DATA_BATCH_SIZE: config.test_data_batch_size,
            Keys.PROPOSAL_ROUND: 0,
            Keys.MAX_TEST_DATA_ITERS: config.test_data_max_iters,
            Keys.TASKS: [],
            Keys.TIMINGS: {
                Keys.AGENTIC_S: 0.0,
                Keys.NON_AGENTIC_S: 0.0,
                Keys.TOTAL_S: 0.0,
                Keys.N_AGENT_CALLS: 0,
            },
            RunirKeys.ERROR: error,
        }
        write_json_once(root / "result.json", payload)
        write_once(root / "summary.md", _summary(payload))
        return payload


def _generate_test_data(shared: dict[str, Any]) -> dict[str, Any]:
    """Generate held-out tasks without mutating learning state or timing."""
    config = cast(RunConfig, shared["config"])
    paths = cast(Paths, shared["paths"])
    root = paths.test_data_dir
    root.mkdir(parents=True, exist_ok=False)
    problems_dir = root / "problems"
    proposals_dir = root / "proposals"
    problems_dir.mkdir()
    agent_calls = 0
    proposals_dir.mkdir()

    started = time.monotonic()
    agentic_s = 0.0
    accepted: list[dict[str, Any]] = []
    history: list[dict[str, Any]] = []
    proposal_round = 0
    status = TestDataStatus.INCOMPLETE
    error: str | None = None
    reason: str | None = None

    training_index, training_base_configs, seen_pddl = _training_index(shared, paths)
    seen_heldout_configs: set[str] = set()
    write_json_once(root / "training_index.json", training_index)
    write_once(root / "domain.pddl", paths.domain_pddl.read_text(encoding="utf-8"))
    write_once(
        root / "winner_policy.txt",
        _winner_policy_path(shared).read_text(encoding="utf-8"),
    )

    # Each prompt carries the prior-round history; held-out calls stay stateless.
    try:
        for proposal_round in range(1, config.test_data_max_iters + 1):
            requested_count = min(
                config.test_data_batch_size,
                config.test_data_target_tasks - len(accepted),
            )
            agent_calls += 1
            round_dir = proposals_dir / f"round_{proposal_round:03d}"
            round_dir.mkdir()
            prompt = _prompt(
                shared,
                training_index,
                history,
                len(accepted),
                requested_count,
            )
            context: dict[str, object] = {"held_out_test_data": prompt}
            agent_started = time.monotonic()
            try:
                agent = run_agent(
                    "test_data",
                    context,
                    "Follow the JSON output contract in the held-out test-data instructions.",
                    config,
                    timeout=config.agent_timeout_s,
                )
            finally:
                agentic_s += max(0.0, time.monotonic() - agent_started)
            write_once(round_dir / "raw.txt", agent.raw)
            if agent.stderr:
                write_once(round_dir / "stderr.txt", agent.stderr)
            write_once(round_dir / "prompt.md", agent.prompt)
            write_once(round_dir / "response.txt", agent.text)
            if agent.returncode != 0:
                raise RuntimeError(
                    f"held-out adversary exited {agent.returncode}: "
                    f"{(agent.stderr or agent.text)[-1000:]}"
                )

            record: dict[str, Any]
            try:
                proposal = _parse_proposal(agent.text, requested_count)
            except (json.JSONDecodeError, ValueError) as exc:
                record = {
                    Keys.PROPOSAL_ROUND: proposal_round,
                    Keys.STATUS: TestDataStatus.INCOMPLETE,
                    Keys.REASON: str(exc),
                    Keys.ACCEPTED_COUNT: 0,
                }
                write_json_once(round_dir / "outcome.json", record)
                history.append(record)
                continue
            write_json_once(round_dir / "proposal.json", proposal)

            proposed_configs = cast(list[dict[str, Any]], proposal[Keys.CONFIGS])
            fresh: list[dict[str, Any]] = []
            rejected: list[dict[str, Any]] = []
            for candidate in proposed_configs:
                fingerprint = config_fingerprint(candidate)
                base_fingerprint = config_fingerprint(seedless_config(candidate))
                if base_fingerprint in training_base_configs:
                    rejected.append({
                        RunirKeys.CONFIG: candidate,
                        Keys.CONFIG_FINGERPRINT: fingerprint,
                        Keys.REASON: "non-seed parameters duplicate training config",
                    })
                    continue
                if fingerprint in seen_heldout_configs:
                    rejected.append({
                        RunirKeys.CONFIG: candidate,
                        Keys.CONFIG_FINGERPRINT: fingerprint,
                        Keys.REASON: "duplicate held-out config",
                    })
                    continue
                seen_heldout_configs.add(fingerprint)
                fresh.append(candidate)

            round_tasks: list[dict[str, Any]] = []
            generated_status: object = TestDataStatus.INCOMPLETE
            if fresh:
                generated = generate_benchmark_tasks(
                    config,
                    output_dir=round_dir / "generation",
                    batch_name=f"test_{proposal_round:03d}",
                    configs=fresh,
                )
                generated_status = generated.get(Keys.STATUS)
                for item in _dicts(generated.get(Keys.ITEMS)):
                    if len(accepted) >= config.test_data_target_tasks:
                        break
                    source_value = item.get(Keys.PATH)
                    candidate = _item_config(item, fresh)
                    if not source_value or candidate is None:
                        continue
                    source = Path(str(source_value))
                    if not source.is_file():
                        continue
                    fingerprint = pddl_fingerprint(source.read_text(encoding="utf-8"))
                    if fingerprint in seen_pddl:
                        rejected.append({
                            RunirKeys.CONFIG: candidate,
                            Keys.PDDL_FINGERPRINT: fingerprint,
                            Keys.REASON: "duplicate training or held-out PDDL",
                        })
                        continue
                    seen_pddl.add(fingerprint)
                    rank = len(accepted) + 1
                    name = f"task_{rank:03d}.pddl"
                    write_once(problems_dir / name, source.read_text(encoding="utf-8"))
                    task: dict[str, Any] = {
                        TyrKeys.NAME: name,
                        Keys.PATH: f"problems/{name}",
                        RunirKeys.CONFIG: candidate,
                        Keys.CONFIG_FINGERPRINT: config_fingerprint(candidate),
                        Keys.PDDL_FINGERPRINT: fingerprint,
                        Keys.DIFFICULTY_RANK: rank,
                        Keys.PROPOSAL_ROUND: proposal_round,
                    }
                    accepted.append(task)
                    round_tasks.append(task)

            record = {
                Keys.PROPOSAL_ROUND: proposal_round,
                Keys.STATUS: generated_status,
                Keys.CONFIGS: proposed_configs,
                Keys.ACCEPTED_COUNT: len(round_tasks),
                Keys.TASKS: round_tasks,
                Keys.REJECTED_TASKS: rejected,
            }
            write_json_once(round_dir / "outcome.json", record)
            history.append(record)
            if len(accepted) >= config.test_data_target_tasks:
                status = TestDataStatus.COMPLETE
                break
    except Exception as exc:  # noqa: BLE001 - held-out failures are separate from learning
        status = TestDataStatus.ERROR
        error = f"{type(exc).__name__}: {exc}"
    if status == TestDataStatus.INCOMPLETE:
        reason = (
            f"reached test_data_max_iters={config.test_data_max_iters} with "
            f"{len(accepted)}/{config.test_data_target_tasks} accepted tasks"
        )

    elapsed = max(time.monotonic() - started, agentic_s)
    timings = {
        Keys.AGENTIC_S: round(agentic_s, 2),
        Keys.NON_AGENTIC_S: round(max(0.0, elapsed - agentic_s), 2),
        Keys.TOTAL_S: round(elapsed, 2),
        Keys.N_AGENT_CALLS: agent_calls,
    }
    payload: dict[str, Any] = {
        Keys.STATUS: status,
        Keys.TARGET_COUNT: config.test_data_target_tasks,
        Keys.ACCEPTED_COUNT: len(accepted),
        Keys.TEST_DATA_BATCH_SIZE: config.test_data_batch_size,
        Keys.PROPOSAL_ROUND: proposal_round,
        Keys.MAX_TEST_DATA_ITERS: config.test_data_max_iters,
        Keys.TASKS: accepted,
        Keys.TIMINGS: timings,
    }
    if reason is not None:
        payload[Keys.REASON] = reason
    if error is not None:
        payload[RunirKeys.ERROR] = error
    write_json_once(root / "result.json", payload)
    write_once(root / "summary.md", _summary(payload))
    return payload


def _read_json_object(path: Path) -> dict[str, Any]:
    value: object = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError(f"expected a JSON object: {path}")
    return cast(dict[str, Any], value)


def _previous_test_data_result(paths: Paths) -> dict[str, Any] | None:
    if not paths.test_data_dir.exists():
        return None
    result_path = paths.test_data_dir / "result.json"
    if not result_path.is_file():
        raise RuntimeError(f"refusing to replace held-out data without result.json: {paths.test_data_dir}")
    result = _read_json_object(result_path)
    status = result.get(Keys.STATUS)
    if status == TestDataStatus.COMPLETE:
        raise RuntimeError(f"held-out data is already complete: {paths.test_data_dir}")
    if status not in (TestDataStatus.INCOMPLETE, TestDataStatus.ERROR):
        raise RuntimeError(f"refusing to replace held-out data with status {status!r}")
    return result


def _archive_test_data(paths: Paths) -> Path | None:
    if not paths.test_data_dir.exists():
        return None
    for index in range(1, 10_000):
        archive = paths.finalize_dir / f"test_data.previous_{index:03d}"
        if not archive.exists():
            paths.test_data_dir.rename(archive)
            return archive
    raise RuntimeError(f"could not allocate held-out archive under {paths.finalize_dir}")


def _load_proposal_history(paths: Paths) -> list[dict[str, Any]]:
    history: list[dict[str, Any]] = []
    pattern = "adversary/cycle_*/refinement_*/benchmark_propose/benchmark_proposal.json"
    for path in sorted(paths.output_dir.glob(pattern)):
        history.append(_read_json_object(path))
    return history


def _standalone_policy(paths: Paths) -> Path:
    if paths.final_sketch.is_file():
        return paths.final_sketch

    candidates = list(
        paths.output_dir.glob("generator/cycle_*/exit/committed_policy.txt")
    )
    marker_pattern = (
        "generator/cycle_*/refinement_*/reformat/checks/check_001/result.json"
    )
    for marker in paths.output_dir.glob(marker_pattern):
        candidate = marker.parents[2] / "policy.end.txt"
        if candidate.is_file():
            candidates.append(candidate)
    candidates.extend(
        paths.output_dir.glob(
            "generator/cycle_*/refinement_*/reformat/repair_attempt_*/check/policy.repaired.txt"
        )
    )
    if not candidates:
        raise FileNotFoundError(f"no valid policy found under: {paths.output_dir}")
    return max(candidates, key=lambda path: path.as_posix())


def _standalone_result(run_dir: Path) -> dict[str, Any]:
    finalized = run_dir / "finalize" / "result.json"
    if finalized.is_file():
        result = _read_json_object(finalized)
        if not classify(result).ok:
            raise RuntimeError(f"learning run did not finish cleanly: {finalized}")
        return result

    failed = run_dir / "failure" / "result.json"
    if not failed.is_file():
        raise FileNotFoundError(f"terminal result not found under: {run_dir}")
    result = _read_json_object(failed)
    classified = classify(result)
    if (
        classified.failure is not None
        or classified.done_reason is not DoneReason.GENERATOR_CAP
    ):
        raise RuntimeError(f"learning run did not stop at the generator cap: {failed}")
    return result


def _standalone_shared(
    config: RunConfig,
    paths: Paths,
    winner_policy: Path,
) -> dict[str, Any]:
    description = _read_json_object(paths.initialize_dir / "generator_description.json")
    primary_value = description.get(RunirKeys.PRIMARY)
    if not isinstance(primary_value, dict):
        raise ValueError("generator description has no primary result")
    primary = cast(dict[str, Any], primary_value)
    signature = primary.get(RunirKeys.SIGNATURE)
    generator_source_path = paths.initialize_dir / "generator.py"
    if not generator_source_path.is_file():
        raise FileNotFoundError(f"persisted generator source not found: {generator_source_path}")
    return {
        "config": config,
        "paths": paths,
        "train_batches": [],
        "benchmark_proposal_history": _load_proposal_history(paths),
        "generator_signature": f"make_problem{signature}" if signature else None,
        "generator_source_path": generator_source_path.as_posix(),
        "generator_source": generator_source_path.read_text(encoding="utf-8"),
        Keys.WINNER_SKETCH: winner_policy,
    }


def _standalone_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Generate held-out tasks for a clean or generator-cap prompt-prove-patch run.",
        argument_default=argparse.SUPPRESS,
        allow_abbrev=False,
    )
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--backend", choices=("claude", "codex"))
    parser.add_argument("--model")
    parser.add_argument(
        "--reasoning-effort",
        choices=CODEX_REASONING_EFFORTS,
        dest="reasoning_effort",
    )
    parser.add_argument("--agent-timeout-s", type=float, dest="agent_timeout_s")
    parser.add_argument("--agent-dry-run-dir", dest="agent_dry_run_dir")
    parser.add_argument("--test-data-target-tasks", type=int, dest="test_data_target_tasks")
    parser.add_argument("--test-data-batch-size", type=int, dest="test_data_batch_size")
    parser.add_argument("--test-data-max-iters", type=int, dest="test_data_max_iters")
    return parser


def _main(argv: list[str] | None = None) -> int:
    values = vars(_standalone_parser().parse_args(argv))
    run_dir = cast(Path, values.pop("run_dir")).resolve()
    result = _standalone_result(run_dir)
    domain = result.get(Keys.DOMAIN)
    if not isinstance(domain, str):
        raise ValueError(f"terminal result has no domain under: {run_dir}")
    paths = make_paths(domain, run_root=run_dir.parents[1], run_id=run_dir.name)
    if paths.output_dir.resolve() != run_dir:
        raise ValueError(f"run directory does not have <run-root>/<domain>/<run-id> layout: {run_dir}")
    winner_policy = _standalone_policy(paths)

    previous = _previous_test_data_result(paths)
    defaults = RunConfig(domain_name=domain)
    for key, default in (
        (Keys.TARGET_COUNT, defaults.test_data_target_tasks),
        (Keys.TEST_DATA_BATCH_SIZE, defaults.test_data_batch_size),
        (Keys.MAX_TEST_DATA_ITERS, defaults.test_data_max_iters),
    ):
        field = {
            Keys.TARGET_COUNT: "test_data_target_tasks",
            Keys.TEST_DATA_BATCH_SIZE: "test_data_batch_size",
            Keys.MAX_TEST_DATA_ITERS: "test_data_max_iters",
        }[key]
        if field not in values:
            prior_value = previous.get(key) if previous is not None else None
            values[field] = prior_value if isinstance(prior_value, int) else default
    config = RunConfig(
        domain_name=domain,
        run_root=str(run_dir.parents[1]),
        run_id=run_dir.name,
        **values,
    )
    config.validate()
    shared = _standalone_shared(config, paths, winner_policy)
    archive = _archive_test_data(paths)
    payload = generate_test_data(shared)
    status = payload.get(Keys.STATUS)
    print(f"status={status}")
    print(f"test_data={paths.test_data_dir}")
    if archive is not None:
        print(f"archived_test_data={archive}")
    if status == TestDataStatus.COMPLETE:
        return 0
    if status == TestDataStatus.INCOMPLETE:
        return 1
    return 2


def main(argv: list[str] | None = None) -> int:
    try:
        return _main(argv)
    except (FileNotFoundError, json.JSONDecodeError, RuntimeError, ValueError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
