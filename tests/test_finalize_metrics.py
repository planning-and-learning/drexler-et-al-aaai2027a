"""Tests for typed final policy metrics and promotion."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from lgp.flow.finalize.node import FinalizeNode
from lgp.keys import Keys
from lgp.runtime.run_result import DoneReason
from lgp.runtime.runir_api import validation_state

EMPTY_POLICY = "(:sketch (:features) (:rules))\n"
POLICY = """(:sketch
  (:features
    (:boolean
      (:symbol b_any)
      (:expression (b_nonempty (c_top))))
    (:numerical
      (:symbol n_balls)
      (:expression (n_count (c_and (c_atomic_state "ball") (c_top)))))
    (:numerical
      (:symbol n_held)
      (:expression (n_count (r_atomic_state "carry")))))
  (:rules
    ; (:rule fake)
    (:rule
      (:symbol hold)
      (:expression
        (:conditions (greater_zero n_balls))
        (:effects (increases n_held))))))
"""


def test_finalize_uses_runir_policy_metrics(shared: dict[str, Any]) -> None:
    policy = shared["paths"].output_dir / "policy.txt"
    policy.write_text(POLICY, encoding="utf-8")
    shared["current_sketch_path"] = policy
    state = validation_state(shared)
    state.current_candidate = state.policy(shared["paths"].domain_pddl, policy)

    FinalizeNode().post(shared, shared, None)

    assert shared[Keys.FINAL_METRICS] == {
        Keys.N_FEATURES: 3,
        Keys.N_BOOLEAN_FEATURES: 1,
        Keys.N_NUMERICAL_FEATURES: 2,
        Keys.FEATURE_COMPLEXITY_MAX: 4,
        Keys.FEATURE_COMPLEXITY_SUM: 8,
        Keys.N_RULES: 1,
    }


def test_generator_cap_promotes_only_the_last_committed_policy(
    shared: dict[str, Any],
) -> None:
    failed = shared["paths"].output_dir / "failed_policy.txt"
    committed = shared["paths"].output_dir / "committed_policy.txt"
    failed.write_text(EMPTY_POLICY, encoding="utf-8")
    committed.write_text(POLICY, encoding="utf-8")
    shared["current_sketch_path"] = failed
    shared["committed_policy_path"] = committed
    state = validation_state(shared)
    state.committed_candidate = state.policy(
        shared["paths"].domain_pddl, committed
    )
    shared["done_reason"] = DoneReason.GENERATOR_CAP

    FinalizeNode().post(shared, shared, None)

    winner = Path(str(shared["winner_sketch"]))
    assert winner.read_text(encoding="utf-8") == POLICY


def test_generator_cap_without_a_commit_does_not_promote_the_failed_candidate(
    shared: dict[str, Any],
) -> None:
    failed = shared["paths"].output_dir / "failed_policy.txt"
    failed.write_text(EMPTY_POLICY, encoding="utf-8")
    shared["current_sketch_path"] = failed
    shared["committed_policy_path"] = None
    shared["done_reason"] = DoneReason.GENERATOR_CAP

    FinalizeNode().post(shared, shared, None)

    assert not shared.get("winner_sketch")
