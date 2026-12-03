"""Execute nodes for generator and adversary graph roles."""

from __future__ import annotations

from pocketflow import Node

from lgp.flow.execute.types import AdversaryExecuteRoute, GeneratorExecuteRoute
from lgp.flow.validation import Verdict
from lgp.flow.execute.runtime import (
    exec_generator_execute,
    exec_adversary_execute,
    post_generator_execute,
    post_adversary_execute,
)
from lgp.runtime.shared import enter_phase


class GeneratorExecuteNode(Node):
    def prep(self, shared: dict[str, object]) -> dict[str, object]:
        enter_phase(shared, "generator:execute")
        return shared

    def exec(self, shared: dict[str, object]) -> Verdict | None:
        return exec_generator_execute(shared)

    def post(self, shared: dict[str, object], prep_res: dict[str, object], verdict: Verdict | None) -> GeneratorExecuteRoute:
        return post_generator_execute(shared, verdict)


class AdversaryExecuteNode(Node):
    def prep(self, shared: dict[str, object]) -> dict[str, object]:
        enter_phase(shared, "adversary:execute")
        return shared

    def exec(self, shared: dict[str, object]) -> Verdict | None:
        return exec_adversary_execute(shared)

    def post(self, shared: dict[str, object], prep_res: dict[str, object], verdict: Verdict | None) -> AdversaryExecuteRoute:
        return post_adversary_execute(shared, verdict)
