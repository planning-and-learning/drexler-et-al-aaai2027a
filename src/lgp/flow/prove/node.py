"""Prove nodes for generator and adversary graph roles."""

from __future__ import annotations

from pocketflow import Node

from lgp.flow.prove.types import AdversaryProveRoute, GeneratorProveRoute
from lgp.flow.validation import Verdict
from lgp.flow.prove.runtime import (
    exec_generator_prove,
    exec_adversary_prove,
    post_generator_prove,
    post_adversary_prove,
)
from lgp.runtime.shared import enter_phase


class GeneratorProveNode(Node):
    def prep(self, shared: dict[str, object]) -> dict[str, object]:
        enter_phase(shared, "generator:prove")
        return shared

    def exec(self, shared: dict[str, object]) -> Verdict:
        return exec_generator_prove(shared)

    def post(self, shared: dict[str, object], shared_: dict[str, object], verdict: Verdict) -> GeneratorProveRoute:
        return post_generator_prove(shared, verdict)


class AdversaryProveNode(Node):
    def prep(self, shared: dict[str, object]) -> dict[str, object]:
        enter_phase(shared, "adversary:prove")
        return shared

    def exec(self, shared: dict[str, object]) -> Verdict:
        return exec_adversary_prove(shared)

    def post(self, shared: dict[str, object], shared_: dict[str, object], verdict: Verdict) -> AdversaryProveRoute:
        return post_adversary_prove(shared, verdict)
