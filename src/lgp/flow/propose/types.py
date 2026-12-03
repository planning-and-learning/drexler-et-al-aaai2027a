"""Typed phase payloads for the generator propose node."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Literal

from lgp.flow.contracts import GeneratorNodeShared
from lgp.runtime.harness.agent import AgentResult

ProposeRoute = Literal["default", "failed"]


@dataclass(frozen=True)
class ProposePrep:
    shared: GeneratorNodeShared
    output_dir: Path
    prompt: str
    allowed: bool


@dataclass(frozen=True)
class ProposeResult:
    agent_result: AgentResult | None
    sketch_text: str
