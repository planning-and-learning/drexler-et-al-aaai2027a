from __future__ import annotations

import json

from pyrunir_mcp.keys import Keys as RunirKeys
from pytyr_mcp.keys import Keys as TyrKeys

from lgp.enums import (
    BatchStatus,
    BenchmarkVerdictStatus,
    DoneReason,
    ExitVerdictStatus,
    RunCategory,
    ToolCategory,
    TestDataStatus as DataStatus,
)
from lgp.keys import Keys
from lgp.runtime.run_result import DoneReason as LegacyDoneReason


def test_schema_enums_preserve_wire_strings_and_legacy_imports() -> None:
    payload: dict[str, object] = {
        RunirKeys.PRIMARY: {RunirKeys.SUCCESSFUL: True},
        Keys.ITEMS: [],
        TyrKeys.SOLVED: True,
        RunirKeys.CATEGORY: ToolCategory.TIMEOUT,
    }

    assert json.loads(json.dumps(payload)) == {
        "primary": {"successful": True},
        "items": [],
        "solved": True,
        "category": "timeout",
    }
    assert LegacyDoneReason is DoneReason


def test_provider_keys_are_not_duplicated_locally() -> None:
    provider_values = set(RunirKeys) | set(TyrKeys)
    assert set(Keys) & provider_values == {
        Keys.MODULE,
        Keys.OUTPUT_DIR,
        Keys.REASON,
        Keys.STATUS,
    }
    assert Keys.MODULE == RunirKeys.MODULE == "module"
    assert Keys.OUTPUT_DIR == RunirKeys.OUTPUT_DIR == "output_dir"
    assert Keys.REASON == RunirKeys.REASON == "reason"
    assert Keys.STATUS == RunirKeys.STATUS == "status"


def test_agent_transcript_keys_have_stable_order() -> None:
    keys = list(Keys)
    start = keys.index(Keys.TS)
    assert keys[start : start + 9] == [
        Keys.TS,
        Keys.WORKSPACE,
        Keys.MODEL,
        Keys.DURATION_S,
        Keys.PROMPT,
        Keys.ANSWER,
        Keys.REASONING,
        Keys.RAW,
        Keys.STDERR,
    ]


def test_shared_schema_enums_have_stable_order_and_wires() -> None:
    assert list(RunCategory) == [
        RunCategory.CLEAN,
        RunCategory.STUCK,
        RunCategory.ERROR,
        RunCategory.UNKNOWN,
    ]
    assert list(DoneReason) == [
        DoneReason.SUCCESS,
        DoneReason.GAN_CAP,
        DoneReason.NO_SKETCH,
        DoneReason.WATCHDOG,
        DoneReason.DEAD_END,
        DoneReason.GENERATOR_CAP,
        DoneReason.NO_PROGRESS,
        DoneReason.BENCHMARK_CAP,
        DoneReason.INCONCLUSIVE,
        DoneReason.HARNESS_TIMEOUT,
    ]
    assert list(ToolCategory) == [
        ToolCategory.RESOURCE_LIMIT,
        ToolCategory.TIMEOUT,
        ToolCategory.TOOL_ERROR,
        ToolCategory.EXEC_FAILED,
        ToolCategory.PROOF_FAILED,
        ToolCategory.MULTIPLE_EXECUTE_FAILURES,
        ToolCategory.MULTIPLE_PROOF_FAILURES,
    ]
    assert list(BatchStatus) == [
        BatchStatus.PENDING,
        BatchStatus.STAGED,
        BatchStatus.SOLVABLE,
        BatchStatus.DISCARDED,
        BatchStatus.REJECTED,
    ]
    assert list(BenchmarkVerdictStatus) == [
        BenchmarkVerdictStatus.PROBE,
        BenchmarkVerdictStatus.LIKELY,
    ]
    assert list(ExitVerdictStatus) == [
        ExitVerdictStatus.GENERALIZE,
        ExitVerdictStatus.INCONCLUSIVE,
        ExitVerdictStatus.COUNTEREXAMPLE,
    ]
    assert list(DataStatus) == [
        DataStatus.COMPLETE,
        DataStatus.INCOMPLETE,
        DataStatus.ERROR,
    ]
    assert "EXECUTION_FAILED" not in ToolCategory.__members__


def test_test_data_keys_have_stable_order() -> None:
    keys = list(Keys)
    start = keys.index(Keys.TEST_DATA)
    assert keys[start : start + 9] == [
        Keys.TEST_DATA, Keys.TARGET_COUNT,
        Keys.TEST_DATA_BATCH_SIZE, Keys.MAX_TEST_DATA_ITERS,
        Keys.ACCEPTED_COUNT, Keys.DIFFICULTY_RANK, Keys.PROPOSAL_ROUND,
        Keys.CONFIG_FINGERPRINT, Keys.PDDL_FINGERPRINT,
    ]
