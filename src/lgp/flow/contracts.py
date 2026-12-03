"""Typed shared-state contracts for flow agent phases."""

from __future__ import annotations

from pathlib import Path
from typing import Any, NotRequired, TypedDict

from lgp.runtime.config import RunConfig
from lgp.runtime.harness.agent import AgentResult
from lgp.runtime.paths import Paths


class GeneratorScratch(TypedDict):
    """State stored under ``shared["generator"]`` while generator nodes run."""

    ws: Path
    preamble: NotRequired[str]
    seeded: NotRequired[bool]
    session_id: NotRequired[str | None]
    last_result: NotRequired[AgentResult]
    last_ce_traces: NotRequired[str]
    last_ce_result: NotRequired[dict[str, Any] | None]
    counterexample_note: NotRequired[str]
    policy_note: NotRequired[str]
    redesign_note: NotRequired[str]


class AdversaryScratch(TypedDict):
    """State stored under ``shared["adversary"]`` while adversary nodes run."""

    ws: Path
    preamble: NotRequired[str]
    seeded: NotRequired[bool]
    session_id: NotRequired[str | None]
    last_result: NotRequired[AgentResult]
    signal: NotRequired[str]


class AdversaryNodeShared(TypedDict):
    """Shared-store subset required by adversary benchmark nodes."""

    config: RunConfig
    paths: Paths
    adversary: AdversaryScratch
    current_batch: NotRequired[dict[str, Any]]
    train_batches: NotRequired[list[dict[str, Any]]]
    current_sketch_text: NotRequired[str | None]
    current_sketch_path: NotRequired[str | Path | None]
    empty_sketch_text: NotRequired[str]
    generator_signature: NotRequired[str]
    generator_source_path: NotRequired[str]
    generator_source: NotRequired[str]
    benchmark_proposal_history: NotRequired[list[dict[str, Any]]]
    benchmark_rejection: NotRequired[str]
    last_task_outcome: NotRequired[dict[str, Any]]
    proved_frontier: NotRequired[dict[str, Any]]
    adversary_round: NotRequired[int]
    current_node_output_dir: NotRequired[str | None]


class GeneratorNodeShared(TypedDict):
    """Shared-store subset required by flow propose/benchmark nodes.

    PocketFlow still passes one mutable shared store between all nodes. This type
    documents the keys this generator slice reads or writes without forcing every
    adversary/finalize/runtime key into the propose/benchmark contract.
    """

    config: RunConfig
    paths: Paths
    generator: GeneratorScratch
    sketch_index: int
    current_sketch_text: NotRequired[str | None]
    current_sketch_path: NotRequired[str | Path | None]
    patched: NotRequired[bool]
    gan_round: NotRequired[int]
    generator_iters: NotRequired[int]
    current_node_output_dir: NotRequired[str | None]
