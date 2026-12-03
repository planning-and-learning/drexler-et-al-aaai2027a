"""Classify a run's outcome as a clean termination or a pipeline failure.

The user's target is liveness: the pipeline must always make clean progress to a
terminal state. A run is a FAILURE only if it got stuck, crashed, hung, or ended
in an inconsistent way. Legitimate successful learning outcomes are clean;
generator safety-net stops are reported as stuck because no adversary-ready
candidate was produced.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, cast

from lgp.keys import Keys
from lgp.enums import DoneReason, RunCategory


DONE_REASON_CATEGORIES: dict[DoneReason, RunCategory] = {
    # Clean, intended terminal states.
    DoneReason.SUCCESS: RunCategory.CLEAN,
    DoneReason.GAN_CAP: RunCategory.CLEAN,
    DoneReason.NO_SKETCH: RunCategory.CLEAN,
    DoneReason.INCONCLUSIVE: RunCategory.CLEAN,
    # Terminal states where the pipeline failed to make clean progress.
    DoneReason.WATCHDOG: RunCategory.STUCK,
    DoneReason.DEAD_END: RunCategory.STUCK,
    DoneReason.GENERATOR_CAP: RunCategory.STUCK,
    DoneReason.NO_PROGRESS: RunCategory.STUCK,
    DoneReason.BENCHMARK_CAP: RunCategory.STUCK,
}


def parse_done_reason(value: object) -> DoneReason | str | None:
    if value is None or isinstance(value, DoneReason):
        return value
    if isinstance(value, str):
        try:
            return DoneReason(value)
        except ValueError:
            return value
    return str(value)


def category_for_done_reason(value: object) -> RunCategory | None:
    reason = parse_done_reason(value)
    if isinstance(reason, DoneReason):
        return DONE_REASON_CATEGORIES.get(reason)
    return None


def is_stuck_done_reason(value: object) -> bool:
    return category_for_done_reason(value) == RunCategory.STUCK


@dataclass
class RunResult:
    ok: bool                 # True => clean termination (not a failure)
    done_reason: DoneReason | str | None
    failure: dict[str, Any] | None   # {phase, type, message, traceback} when crashed
    category: RunCategory
    phase_at_end: str | None
    elapsed_s: float | None
    metrics: dict[str, Any]

    @property
    def is_failure(self) -> bool:
        return not self.ok


def classify(result: dict[str, Any]) -> RunResult:
    """Classify a ``result.json`` dict (see shared.write_result)."""
    failure_value = result.get(Keys.FAILURE)
    failure = cast(dict[str, Any], failure_value) if isinstance(failure_value, dict) else None
    metrics_value = result.get(Keys.METRICS)
    metrics = cast(dict[str, Any], metrics_value) if isinstance(metrics_value, dict) else {}
    done_reason = parse_done_reason(metrics.get(Keys.DONE_REASON) if metrics else result.get(Keys.DONE_REASON))
    phase = result.get(Keys.PHASE_AT_END)
    elapsed = result.get(Keys.ELAPSED_S)

    if failure is not None:
        category = RunCategory.ERROR
    else:
        category = category_for_done_reason(done_reason) or RunCategory.UNKNOWN

    return RunResult(
        ok=category == RunCategory.CLEAN,
        done_reason=done_reason,
        failure=failure,
        category=category,
        phase_at_end=phase,
        elapsed_s=elapsed,
        metrics=metrics,
    )
