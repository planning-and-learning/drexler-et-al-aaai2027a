"""Reformat nodes for generator and adversary graph roles."""

from __future__ import annotations

from pocketflow import Node

from lgp.flow.reformat.types import ReformatResult, ReformatRoute
from lgp.flow.reformat.runtime import exec_reformat, post_generator_reformat, post_adversary_reformat
from lgp.runtime.shared import enter_phase


class GeneratorReformatNode(Node):
    def prep(self, shared: dict[str, object]) -> dict[str, object]:
        enter_phase(shared, "generator:reformat")
        return shared

    def exec(self, shared: dict[str, object]) -> ReformatResult:
        return exec_reformat(shared)

    def post(self, shared: dict[str, object], prep_res: dict[str, object], res: ReformatResult) -> ReformatRoute:
        return post_generator_reformat(shared, res)


class AdversaryReformatNode(Node):
    def prep(self, shared: dict[str, object]) -> dict[str, object]:
        enter_phase(shared, "adversary:reformat")
        return shared

    def exec(self, shared: dict[str, object]) -> ReformatResult:
        return exec_reformat(shared)

    def post(self, shared: dict[str, object], prep_res: dict[str, object], res: ReformatResult) -> ReformatRoute:
        return post_adversary_reformat(shared, res)
