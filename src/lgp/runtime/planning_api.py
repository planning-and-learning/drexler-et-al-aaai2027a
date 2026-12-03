"""Typed adapters for planning/task-generation helper APIs."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
import inspect
import json
from pathlib import Path
from typing import Any, cast

from pyrunir_mcp import describe_generator, generate_tasks
from pyrunir_mcp.keys import Keys as RunirKeys
from pyrunir_mcp.json_types import JsonObject as RunirJsonObject
from pyrunir_mcp.json_types import JsonValue as RunirJsonValue
from pyrunir_mcp.task_generation import (
    load_make_problem,
    task_generation_json,
    write_task_generation_markdown,
)
from pytyr_mcp.keys import Keys as TyrKeys
from pytyr_mcp.json_types import JsonObject as TyrJsonObject
from pytyr_mcp import (
    DumpFormat,
    SearchBudget,
    create_domain_context,
    create_task_context,
    find_satisficing_plan,
)

from lgp.keys import Keys
from lgp.runtime.config import RunConfig


def _write_json(path: Path, data: RunirJsonValue) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8") as fh:
        fh.write(json.dumps(data, indent=2, default=str, sort_keys=True) + "\n")


def generator_accepts_keyword(domain_name: str, keyword: str) -> bool:
    parameters = inspect.signature(load_make_problem(domain_name)).parameters
    parameter = parameters.get(keyword)
    if parameter is not None and parameter.kind in {
        inspect.Parameter.POSITIONAL_OR_KEYWORD,
        inspect.Parameter.KEYWORD_ONLY,
    }:
        return True
    return any(
        item.kind is inspect.Parameter.VAR_KEYWORD for item in parameters.values()
    )


def describe_problem_generator(domain_name: str) -> dict[str, Any]:
    generator_path, signature = describe_generator(domain_name)
    return {
        RunirKeys.PRIMARY: {
            RunirKeys.DOMAIN_NAME: domain_name,
            RunirKeys.GENERATOR_PATH: generator_path.resolve().as_posix(),
            RunirKeys.SIGNATURE: signature,
            Keys.GENERATOR_ACCEPTS_SEED: generator_accepts_keyword(domain_name, "seed"),
        },
        Keys.ITEMS: [],
    }


def generate_benchmark_tasks(
    config: RunConfig,
    *,
    output_dir: Path,
    batch_name: str,
    configs: Sequence[Mapping[str, object]],
) -> dict[str, Any]:
    typed_configs = cast(Sequence[Mapping[str, RunirJsonValue]], configs)
    result = generate_tasks(
        config.domain_name,
        output_dir,
        batch_name,
        typed_configs,
        allow_invalid=True,
    )
    payload = task_generation_json(result)
    generated: list[RunirJsonValue] = [
        {
            RunirKeys.INDEX: item.index,
            TyrKeys.NAME: item.path.name,
            Keys.PATH: item.path.resolve().as_posix(),
            RunirKeys.CONFIG: dict(item.config),
        }
        for item in result.generated
    ]
    invalid: list[RunirJsonValue] = [
        {
            RunirKeys.INDEX: item.index,
            RunirKeys.CONFIG: dict(item.config),
            RunirKeys.REASON: item.reason,
            RunirKeys.ERROR_TYPE: item.error_type,
            RunirKeys.ERROR_CATEGORY: item.error_category,
        }
        for item in result.invalid
    ]
    result_dir = result.domain_path.parent
    result_json = result_dir / "result.json"
    summary_md = result_dir / "summary.md"
    _write_json(result_json, payload)
    write_task_generation_markdown(summary_md, result)
    primary: RunirJsonObject = {
        RunirKeys.DOMAIN_PATH: result.domain_path.as_posix(),
        Keys.PROBLEM_DIR: result.problem_dir.as_posix(),
        RunirKeys.GENERATOR_PATH: result.generator_path.as_posix(),
        RunirKeys.SIGNATURE: result.signature,
        RunirKeys.COUNTS: {Keys.GENERATED: len(generated), Keys.INVALID: len(invalid)},
        Keys.INVALID: invalid,
    }
    artifacts: RunirJsonObject = {
        RunirKeys.OUTPUT_DIR: result_dir.as_posix(),
        Keys.RESULT_JSON: result_json.as_posix(),
        Keys.SUMMARY_MD: summary_md.as_posix(),
    }
    return {
        RunirKeys.PRIMARY: primary,
        Keys.ITEMS: generated,
        RunirKeys.STATUS: result.status,
        RunirKeys.OUTPUT_DIR: result_dir.as_posix(),
        RunirKeys.ARTIFACTS: artifacts,
    }


def find_satisficing_plan_result(
    *,
    domain_file: str | Path,
    problem_file: str | Path,
    output_dir: str | Path,
    max_num_states: int,
    max_time_seconds: float,
    include_plan_text: bool = False,
) -> dict[str, Any]:
    domain = create_domain_context(domain_file)
    task = create_task_context(domain, problem_file)
    result = find_satisficing_plan(
        task,
        search_budget=SearchBudget(
            max_num_states=max_num_states,
            max_time_seconds=max_time_seconds,
        ),
    )
    dumped = result.dump(
        output_dir,
        formats=(DumpFormat.JSON, DumpFormat.MD),
        include_plan_text=include_plan_text,
    )
    artifacts: TyrJsonObject = {RunirKeys.OUTPUT_DIR: dumped.output_dir.as_posix()}
    for file in dumped.files:
        if file.name == "result.json":
            artifacts[Keys.RESULT_JSON] = file.as_posix()
        elif file.name == "task.json":
            artifacts[Keys.TASK_JSON] = file.as_posix()
        elif file.name == "summary.md":
            artifacts[Keys.SUMMARY_MD] = file.as_posix()
        elif file.name == "plan.txt":
            artifacts[Keys.PLAN_TXT] = file.as_posix()
    return {
        RunirKeys.PRIMARY: {
            RunirKeys.SUCCESSFUL: result.solved,
            TyrKeys.STATUS: result.search_status.name,
            TyrKeys.SOLVED: result.solved,
            TyrKeys.PLAN_LENGTH: result.plan_length,
            TyrKeys.PLAN_COST: result.plan_cost,
        },
        Keys.ITEMS: [],
        TyrKeys.STATUS: str(result.status),
        TyrKeys.SOLVED: result.solved,
        Keys.TASK_NAME: result.context.problem_file.name,
        Keys.TASK_STATUS: result.search_status.name,
        TyrKeys.PLAN_LENGTH: result.plan_length,
        TyrKeys.PLAN_COST: result.plan_cost,
        RunirKeys.OUTPUT_DIR: dumped.output_dir.as_posix(),
        RunirKeys.ARTIFACTS: artifacts,
    }
