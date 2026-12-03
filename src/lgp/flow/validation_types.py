"""Typed compatibility payloads for flow validation."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, TypedDict


class ToolPrimary(TypedDict, total=False):
    successful: bool
    category: str | None
    status: str | None
    failure_category: str | None
    failing_task: str | None
    failing_tasks: list[str]
    failure_count: int
    task_statuses: list[dict[str, Any]]


class ToolResult(TypedDict, total=False):
    primary: ToolPrimary
    items: list[dict[str, Any]]
    successes: list[dict[str, Any]]
    failures: list[dict[str, Any]]
    artifacts: dict[str, Any]
    output_dir: str | None
    observation: dict[str, Any]
    repeat_failure: dict[str, Any]


@dataclass
class Verdict:
    solved: bool
    counterexample: bool
    stage: str
    category: str | None = None
    traces: str = ""
    result: ToolResult | None = None
    detail: str = ""
    extras: dict[str, object] = field(default_factory=lambda: {})
    verified: bool = False


class ValidationContext(TypedDict, total=False):
    rec: dict[str, Any]
    program_path: str
    domain: str
    problem_dir: str
    original_denominator: int
    execute_resource: int
    prove_resource: int
    index: int
    proof_tasks: list[str]
