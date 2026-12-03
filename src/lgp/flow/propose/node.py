"""Propose (generator): ask the agent for a complete candidate sketch.

The proposal prompt names the current sketch and artifact paths directly. The
agent must read enough context and return the next sketch.
"""

from __future__ import annotations

from typing import Any, cast

from pocketflow import Node

from lgp.flow.contracts import GeneratorNodeShared
from lgp.flow.propose.runtime import PROPOSE_PHASE_LABEL, exec_propose, post_propose, prepare_propose
from lgp.flow.propose.types import ProposePrep, ProposeResult, ProposeRoute
from lgp.runtime.shared import enter_phase


class GeneratorProposeNode(Node):
    def prep(self, shared: GeneratorNodeShared) -> ProposePrep:
        enter_phase(cast(dict[str, Any], shared), PROPOSE_PHASE_LABEL)
        return prepare_propose(shared)

    def exec(self, prep: ProposePrep) -> ProposeResult | None:
        return exec_propose(prep)

    def post(self, shared: GeneratorNodeShared, prep_res: ProposePrep, exec_res: ProposeResult | None) -> ProposeRoute:
        return post_propose(shared, prep_res, exec_res)
