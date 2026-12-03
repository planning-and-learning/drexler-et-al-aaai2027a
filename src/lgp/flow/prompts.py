"""Template-backed prompts for flow agents."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, cast

from jinja2 import Environment, FileSystemLoader

from pytyr_mcp.keys import Keys as TyrKeys
from pyrunir_mcp.json_types import JsonValue
from pyrunir_mcp.keys import Keys as RunirKeys
from pyrunir_mcp.tables import Table, render

from lgp.keys import Keys

from lgp.runtime.common import FEATURE_SYNTAX_SEMANTICS, SKETCH_SYNTAX_SEMANTICS
from lgp.runtime.harness.prompts import agentic_rules, hard_rules, read_doc

_TEMPLATES = Path(__file__).resolve().parent / "templates"
_JINJA = Environment(
    loader=FileSystemLoader(str(_TEMPLATES)),
    autoescape=False,
    keep_trailing_newline=True,
    trim_blocks=True,
    lstrip_blocks=True,
)


def render_template(name: str, **ctx: object) -> str:
    return _JINJA.get_template(name).render(**ctx)


def build_generator_preamble() -> str:
    return render_template(
        "generator_preamble.md.j2",
        agentic_rules=agentic_rules(),
        hard_rules=hard_rules(),
        sketch_syntax_semantics=SKETCH_SYNTAX_SEMANTICS,
        feature_syntax_semantics=FEATURE_SYNTAX_SEMANTICS,
    )


REDESIGN_NOTE = render_template(
    "generator_redesign.md.j2",
    sketch_syntax_semantics=SKETCH_SYNTAX_SEMANTICS,
    feature_syntax_semantics=FEATURE_SYNTAX_SEMANTICS,
)



def _dict_list(value: object) -> list[dict[str, Any]]:
    if not isinstance(value, list):
        return []
    return [cast(dict[str, Any], item) for item in cast(list[object], value) if isinstance(item, dict)]


def _read_current_artifact(shared: dict[str, Any]) -> tuple[str, str]:
    current = shared.get("current_sketch_path")
    if current and Path(current).exists():
        return str(current), Path(current).read_text(encoding="utf-8")
    return "(empty policy)", shared.get("empty_sketch_text", "")


def _problem_paths(shared: dict[str, Any]) -> list[dict[str, str]]:
    adversary = cast(dict[str, Any], shared.get("adversary") or {})
    workspace = adversary.get("ws")
    if not workspace:
        return []
    problem_dir = Path(str(workspace)) / "problems"
    return [
        {
            Keys.BATCH: "learning_pool",
            TyrKeys.NAME: path.name,
            Keys.PATH: path.as_posix(),
        }
        for path in sorted(problem_dir.glob("*.pddl"))
        if path.is_file()
    ]


def _input_paths(shared: dict[str, Any]) -> dict[str, Any]:
    adversary = cast(dict[str, Any], shared.get("adversary") or {})
    workspace = adversary.get("ws")
    domain_path = (Path(workspace) / "domain.pddl").as_posix() if workspace else str(shared.get("paths", "") and shared["paths"].domain_pddl)
    return {"domain_pddl": domain_path, "problems": _problem_paths(shared)}


def _configuration_history(shared: dict[str, Any]) -> str:
    unique: dict[str, dict[str, Any]] = {}
    for proposal in _dict_list(shared.get("benchmark_proposal_history")):
        for config in _dict_list(proposal.get(Keys.CONFIGS)):
            seedless = {key: value for key, value in config.items() if key != "seed"}
            fingerprint = json.dumps(seedless, sort_keys=True, separators=(",", ":"), default=str)
            unique.setdefault(fingerprint, seedless)
    configs = list(unique.values())
    if not configs:
        return "(none yet)"
    columns = sorted({key for config in configs for key in config})
    rows = [
        [cast(JsonValue, config.get(column)) for column in columns]
        for config in configs
    ]
    return render(Table(name="configurations", columns=columns, rows=rows), "psv")


def _count(value: object) -> int:
    return len(cast(list[object], value)) if isinstance(value, list) else 0


def _frontier_value(outcome: dict[str, Any], frontier_key: Keys, value_key: str) -> JsonValue:
    frontier = outcome.get(frontier_key)
    if not isinstance(frontier, dict):
        return None
    return cast(JsonValue, cast(dict[str, Any], frontier).get(value_key))


def _last_outcome(shared: dict[str, Any]) -> str:
    value = shared.get(Keys.LAST_TASK_OUTCOME)
    outcome = dict(cast(dict[str, Any], value)) if isinstance(value, dict) else {}
    if not outcome:
        return "(none yet)"
    columns = [
        "attempt",
        "adversary_round",
        "status",
        "stage",
        "category",
        "verified",
        "solvable_tasks",
        "rejected_tasks",
        "execution_total_tasks",
        "executed_tasks",
        "execution_resource_limited_tasks",
        "proof_total_tasks",
        "proved_tasks",
        "proof_resource_limited_tasks",
    ]
    row: list[JsonValue] = [
        cast(JsonValue, outcome.get(Keys.ATTEMPT)),
        cast(JsonValue, outcome.get(Keys.ADVERSARY_ROUND)),
        cast(JsonValue, outcome.get(Keys.STATUS)),
        cast(JsonValue, outcome.get(Keys.STAGE)),
        cast(JsonValue, outcome.get(RunirKeys.CATEGORY)),
        cast(JsonValue, outcome.get(Keys.VERIFIED)),
        _count(outcome.get(Keys.SOLVABLE)),
        _count(outcome.get(Keys.REJECTED_TASKS)),
        _frontier_value(outcome, Keys.EXECUTED_FRONTIER, "denominator"),
        _frontier_value(outcome, Keys.EXECUTED_FRONTIER, "validated"),
        _frontier_value(outcome, Keys.EXECUTED_FRONTIER, "resource"),
        _frontier_value(outcome, Keys.PROVED_FRONTIER, "denominator"),
        _frontier_value(outcome, Keys.PROVED_FRONTIER, "proved"),
        _frontier_value(outcome, Keys.PROVED_FRONTIER, "resource"),
    ]
    return render(Table(name="outcome", columns=columns, rows=[row]), "psv")


def _json_text(value: object) -> str:
    return json.dumps(value, indent=2, sort_keys=True, default=str)


def _generator_source_context(shared: dict[str, Any]) -> dict[str, str]:
    return {
        "path": str(shared.get("generator_source_path") or "(unknown)"),
        "source": str(shared.get("generator_source") or "(generator source unavailable)"),
    }


def build_adversary_preamble() -> str:
    return render_template(
        "adversary_preamble.md.j2",
        agentic_rules=agentic_rules(),
        hard_rules=hard_rules(),
    )


def build_benchmark(shared: dict[str, Any]) -> str:
    path, artifact = _read_current_artifact(shared)
    cfg = shared["config"]
    rejection = shared.pop("benchmark_rejection", None) or "(none)"
    return render_template(
        "adversary_benchmark.md.j2",
        current_artifact_path=path,
        current_artifact=artifact,
        input_file_paths=_json_text(_input_paths(shared)),
        input_file_contract=read_doc("INPUT_FILES.md"),
        configuration_history=_configuration_history(shared),
        generator_signature=shared.get("generator_signature") or "make_problem(<generator config JSON>)",
        generator_source=_generator_source_context(shared),
        rejection=rejection,
        proved_frontier=_json_text(shared.get("proved_frontier") or {}),
        adversary_num_configs=cfg.adversary_num_configs,
        adversary_batch_size=cfg.adversary_batch_size,
        adversary_max_unverifiable_tasks=cfg.adversary_max_unverifiable_tasks,
        adversary_max_seed_attempts=cfg.adversary_max_seed_attempts,
        adversary_task_seed_cursor=shared.get("adversary_task_seed_cursor"),
        generator_accepts_seed=shared.get(Keys.GENERATOR_ACCEPTS_SEED, False),
        max_successful_benchmark_rounds=cfg.adversary_max_rounds,
        adversary_round=shared.get("adversary_round"),
        **{Keys.LAST_TASK_OUTCOME.value: _last_outcome(shared)},
    )


BENCHMARK = render_template(
    "adversary_benchmark.md.j2",
    input_file_contract=read_doc("INPUT_FILES.md"),
    generator_source={"path": "(unknown)", "source": "(generator source unavailable)"},
    adversary_num_configs=5,
    adversary_batch_size=1,
    adversary_max_unverifiable_tasks=5,
    adversary_max_seed_attempts=50,
    adversary_task_seed_cursor=0,
    generator_accepts_seed=True,
    configuration_history="(none yet)",
    **{Keys.LAST_TASK_OUTCOME.value: "(none yet)"},
)
