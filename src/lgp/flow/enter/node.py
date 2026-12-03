"""Enter nodes for generator and adversary graph roles."""

from __future__ import annotations

from pocketflow import Node

from lgp.flow.enter.types import EnterResult, EnterRoute
from lgp.flow.enter.runtime import (
    exec_generator_enter,
    exec_adversary_enter,
    post_generator_enter,
    post_adversary_enter,
)
from lgp.runtime.shared import enter_phase


class GeneratorEnterNode(Node):
    def prep(self, shared: dict[str, object]) -> dict[str, object]:
        enter_phase(shared, "generator:enter")
        return shared

    def exec(self, shared: dict[str, object]) -> EnterResult:
        return exec_generator_enter(shared)

    def post(self, shared: dict[str, object], shared_: dict[str, object], ws: EnterResult) -> EnterRoute:
        return post_generator_enter(shared, ws)


class AdversaryEnterNode(Node):
    def prep(self, shared: dict[str, object]) -> dict[str, object]:
        enter_phase(shared, "adversary:enter")
        return shared

    def exec(self, shared: dict[str, object]) -> EnterResult:
        return exec_adversary_enter(shared)

    def post(self, shared: dict[str, object], shared_: dict[str, object], ws: EnterResult) -> EnterRoute:
        return post_adversary_enter(shared, ws)
