"""Adversary benchmark proposal and creation nodes."""

from __future__ import annotations

from pocketflow import Node

from lgp.flow.benchmark_refinement.runtime import (
    exec_benchmark_propose,
    post_benchmark_create,
    post_benchmark_propose,
)
from lgp.flow.benchmark_refinement.types import BenchmarkCreateRoute, BenchmarkProposeRoute
from lgp.runtime.config import RunConfig
from lgp.runtime.run_result import DoneReason
from lgp.runtime.shared import append_event, enter_phase


class AdversaryBenchmarkProposeNode(Node):
    def prep(self, shared: dict[str, object]) -> tuple[dict[str, object], bool]:
        enter_phase(shared, "adversary:benchmark_propose")
        config = shared["config"]
        adversary_iters = shared.get("adversary_iters", 0)
        assert isinstance(config, RunConfig)
        assert isinstance(adversary_iters, int)
        allowed = adversary_iters < config.adversary_max_iters
        if allowed:
            shared["adversary_iters"] = adversary_iters + 1
        else:
            shared["done_reason"] = shared.get("done_reason") or DoneReason.BENCHMARK_CAP
            append_event(
                shared,
                "Adversary Benchmark Propose",
                "Stopped",
                (
                    f"Limits: {config.adversary_max_iters} adversary proposals.\n"
                    "Outcome: The cumulative proposal limit was reached.\n"
                    "Next: Finalize without launching another agent call."
                ),
            )
        return shared, allowed

    def exec(self, prep: tuple[dict[str, object], bool]) -> None:
        shared, allowed = prep
        if allowed:
            exec_benchmark_propose(shared)
        return None

    def post(
        self,
        shared: dict[str, object],
        prep_res: tuple[dict[str, object], bool],
        exec_res: None,
    ) -> BenchmarkProposeRoute:
        if not prep_res[1]:
            return "failed"
        return post_benchmark_propose(shared)


class AdversaryBenchmarkCreateNode(Node):
    def prep(self, shared: dict[str, object]) -> dict[str, object]:
        enter_phase(shared, "adversary:benchmark_create")
        return shared

    def exec(self, shared: dict[str, object]) -> dict[str, object]:
        return shared

    def post(self, shared: dict[str, object], prep_res: dict[str, object], exec_res: dict[str, object] | None) -> BenchmarkCreateRoute:
        return post_benchmark_create(shared)
