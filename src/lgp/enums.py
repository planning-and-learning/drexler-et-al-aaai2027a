"""Categorical values owned by LGP rather than its MCP providers."""

from enum import StrEnum


class RunCategory(StrEnum):
    CLEAN = "clean"
    STUCK = "stuck"
    ERROR = "error"
    UNKNOWN = "unknown"


class DoneReason(StrEnum):
    SUCCESS = "success"
    GAN_CAP = "gan_cap"
    NO_SKETCH = "no_sketch"
    WATCHDOG = "watchdog"
    DEAD_END = "dead_end"
    GENERATOR_CAP = "generator_cap"
    NO_PROGRESS = "no_progress"
    BENCHMARK_CAP = "benchmark_cap"
    INCONCLUSIVE = "inconclusive"
    HARNESS_TIMEOUT = "harness_timeout"


class ToolCategory(StrEnum):
    """Compatibility categories not represented by provider schemas."""

    RESOURCE_LIMIT = "resource_limit"
    TIMEOUT = "timeout"
    TOOL_ERROR = "tool_error"
    EXEC_FAILED = "exec_failed"
    PROOF_FAILED = "proof_failed"
    MULTIPLE_EXECUTE_FAILURES = "multiple_execute_failures"
    MULTIPLE_PROOF_FAILURES = "multiple_proof_failures"


class BatchStatus(StrEnum):
    PENDING = "pending"
    STAGED = "staged"
    SOLVABLE = "solvable"
    DISCARDED = "discarded"
    REJECTED = "rejected"


class BenchmarkVerdictStatus(StrEnum):
    PROBE = "PROBE"
    LIKELY = "LIKELY"


class ExitVerdictStatus(StrEnum):
    GENERALIZE = "generalize"
    INCONCLUSIVE = "inconclusive"
    COUNTEREXAMPLE = "counterexample"


class TestDataStatus(StrEnum):
    COMPLETE = "complete"
    INCOMPLETE = "incomplete"
    ERROR = "error"
