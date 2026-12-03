"""Exit nodes for generator and adversary graph roles."""

from __future__ import annotations

from pocketflow import Node

from lgp.flow.exit.types import AdversaryExitRoute, GeneratorExitRoute
from lgp.flow.exit.runtime import post_generator_exit, post_adversary_exit
from lgp.runtime.shared import enter_phase


class GeneratorExitNode(Node):
    def prep(self, shared: dict[str, object]) -> dict[str, object]:
        enter_phase(shared, "generator:exit")
        return shared

    def exec(self, shared: dict[str, object]) -> None:
        return None

    def post(self, shared: dict[str, object], shared_: dict[str, object], exec_res: None) -> GeneratorExitRoute:
        return post_generator_exit(shared)


class AdversaryExitNode(Node):
    def prep(self, shared: dict[str, object]) -> dict[str, object]:
        enter_phase(shared, "adversary:exit")
        return shared

    def exec(self, shared: dict[str, object]) -> None:
        return None

    def post(self, shared: dict[str, object], shared_: dict[str, object], exec_res: None) -> AdversaryExitRoute:
        return post_adversary_exit(shared)
