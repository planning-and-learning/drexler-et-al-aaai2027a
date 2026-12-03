"""Assemble the prompt-prove-patch GAN finite state machine as a PocketFlow Flow.

A GAN-style adversarial loop between two INDEPENDENT agents (generator +
adversary), each a nested PocketFlow sub-Flow, with Initialize / Finalize
bookends (see ``docs/state_machine.tex``):

    Initialize --empty policy--> adversary_subflow
    adversary_subflow --counterexample--> generator_subflow
    generator_subflow      --policy----------> adversary_subflow
    generator_subflow      --failed----------> Finalize
    adversary_subflow  --generalize------> Finalize
    adversary_subflow  --failed----------> Finalize

Each sub-flow is a plain ``Flow`` (so its terminal action propagates to this parent
GuardedFlow). Nodes are stateless; all run state lives in the shared store.
"""

from __future__ import annotations

from typing import override

from pocketflow import BaseNode, Flow

from lgp.runtime.config import RunConfig
from .finalize import FinalizeNode
from .graph import build_generator_subflow, build_adversary_subflow
from .initialize import InitializeNode


class DeadEndError(RuntimeError):
    """A node returned an action with no wired successor (a wiring/setup bug)."""


class GuardedFlow(Flow):
    """Flow that raises on an unrouted action instead of ending silently."""

    @override
    def get_next_node(self, curr: BaseNode, action: object) -> BaseNode | None:
        assert action is None or isinstance(action, str)
        nxt = curr.successors.get(action or "default")
        if not nxt and curr.successors:
            raise DeadEndError(
                f"action {action!r} from {type(curr).__name__} has no successor; "
                f"available: {list(curr.successors)}"
            )
        return nxt


def build_flow(config: RunConfig) -> Flow:
    retries = config.agent_max_retries
    wait = config.agent_retry_wait_s

    initialize = InitializeNode()
    adversary = build_adversary_subflow(retries=retries, wait=wait)
    generator = build_generator_subflow(retries=retries, wait=wait)
    finalize = FinalizeNode()

    # Initialize seeds the empty policy into the adversary.
    _ = initialize >> adversary                       # default

    # GAN loop between the two sub-flows.
    _ = adversary - "counterexample" >> generator
    _ = adversary - "generalize" >> finalize
    _ = adversary - "inconclusive" >> finalize
    _ = adversary - "failed" >> finalize
    _ = generator - "policy" >> adversary
    _ = generator - "failed" >> finalize

    # finalize returns "done" with no successor -> Flow ends.
    return GuardedFlow(start=initialize)
