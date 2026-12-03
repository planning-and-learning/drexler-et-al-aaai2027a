"""Promote the terminal policy and record its structural metrics."""

from __future__ import annotations

from pathlib import Path

from pocketflow import Node

from lgp.keys import Keys
from lgp.flow.validation import sync_probe_outcome_metrics
from lgp.runtime.runir_api import (
    feature_category_counts,
    feature_metrics,
    rule_count,
    validation_state,
    winner_candidate,
)
from lgp.runtime.run_result import DoneReason
from lgp.runtime.shared import enter_phase, write_final_sketch


class FinalizeNode(Node):
    def prep(self, shared: dict[str, object]) -> dict[str, object]:
        enter_phase(shared, "finalize")
        return shared

    def exec(self, shared: dict[str, object]) -> None:
        return None

    def post(
        self, shared: dict[str, object], prep_res: dict[str, object], exec_res: None
    ) -> str:
        current = shared.get("current_sketch_path")
        generator_cap = shared.get("done_reason") in {
            DoneReason.GENERATOR_CAP,
            DoneReason.NO_PROGRESS,
        }
        use_committed = (
            generator_cap or validation_state(shared).current_candidate is None
        )
        if use_committed:
            current = shared.get("committed_policy_path")
        winner_index_value = (
            shared.get("committed_sketch_index", 0)
            if use_committed
            else shared.get(Keys.SKETCH_INDEX, 0)
        )
        assert isinstance(winner_index_value, int)
        winner_index = winner_index_value
        shared["winner_sketch_index"] = winner_index
        sync_probe_outcome_metrics(shared, winner_index)
        winner_text = ""
        n_features = feature_complexity_max = feature_complexity_sum = n_rules = 0
        n_boolean_features = n_numerical_features = 0
        if isinstance(current, (str, Path)) and Path(current).exists():
            winner_text = Path(current).read_text(encoding="utf-8")
            candidate = winner_candidate(shared, committed=use_committed)
            n_boolean_features, n_numerical_features = feature_category_counts(
                candidate
            )
            n_features, feature_complexity_max, feature_complexity_sum = (
                feature_metrics(candidate)
            )
            n_rules = rule_count(candidate)
            shared[Keys.WINNER_SKETCH] = str(write_final_sketch(shared, winner_text))

        shared[Keys.FINAL_METRICS] = {
            Keys.N_FEATURES: n_features,
            Keys.N_BOOLEAN_FEATURES: n_boolean_features,
            Keys.N_NUMERICAL_FEATURES: n_numerical_features,
            Keys.FEATURE_COMPLEXITY_MAX: feature_complexity_max,
            Keys.FEATURE_COMPLEXITY_SUM: feature_complexity_sum,
            Keys.N_RULES: n_rules,
        }
        if not shared.get("done_reason"):
            shared["done_reason"] = (
                DoneReason.SUCCESS if winner_text else DoneReason.NO_SKETCH
            )
        return "done"
