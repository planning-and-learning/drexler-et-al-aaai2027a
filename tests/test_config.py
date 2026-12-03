"""Tests for RunConfig.validate() branches and resolved_model()."""

from __future__ import annotations

from pathlib import Path

import pytest

from lgp.model_profiles import (
    CODEX_REASONING_EFFORTS as PROFILE_CODEX_REASONING_EFFORTS,
    DEFAULT_CLAUDE_MODEL as PROFILE_DEFAULT_CLAUDE_MODEL,
    DEFAULT_CODEX_MODEL as PROFILE_DEFAULT_CODEX_MODEL,
    DEFAULT_CODEX_REASONING_EFFORT as PROFILE_DEFAULT_CODEX_REASONING_EFFORT,
)
from lgp.runtime import config as config_mod
from lgp.runtime.config import (
    CODEX_REASONING_EFFORTS,
    DEFAULT_CLAUDE_MODEL,
    DEFAULT_CODEX_MODEL,
    DEFAULT_CODEX_REASONING_EFFORT,
    RunConfig,
)


class TestResolvedModel:
    def test_config_preserves_model_profile_exports(self) -> None:
        assert CODEX_REASONING_EFFORTS is PROFILE_CODEX_REASONING_EFFORTS
        assert DEFAULT_CLAUDE_MODEL is PROFILE_DEFAULT_CLAUDE_MODEL
        assert DEFAULT_CODEX_MODEL is PROFILE_DEFAULT_CODEX_MODEL
        assert DEFAULT_CODEX_REASONING_EFFORT is PROFILE_DEFAULT_CODEX_REASONING_EFFORT

    def test_explicit_model_wins(self) -> None:
        assert RunConfig("d", model="my-model").resolved_model() == "my-model"

    def test_claude_default(self) -> None:
        assert RunConfig("d", backend="claude").resolved_model() == DEFAULT_CLAUDE_MODEL

    def test_codex_default(self) -> None:
        config = RunConfig("d")

        assert config.backend == "codex"
        assert config.resolved_model() == DEFAULT_CODEX_MODEL
        assert config.resolved_reasoning_effort() == DEFAULT_CODEX_REASONING_EFFORT
        assert DEFAULT_CODEX_MODEL == "gpt-5.6-sol"

    def test_codex_reasoning_efforts(self) -> None:
        default = RunConfig("d", backend="codex")
        assert default.resolved_reasoning_effort() == DEFAULT_CODEX_REASONING_EFFORT
        for effort in CODEX_REASONING_EFFORTS:
            config = RunConfig("d", backend="codex", reasoning_effort=effort)
            assert config.resolved_reasoning_effort() == effort
        custom_model = RunConfig("d", backend="codex", model="custom")
        assert custom_model.resolved_reasoning_effort() is None

    def test_ablation_evidence_defaults_disabled(self) -> None:
        config = RunConfig("d")

        assert config.agent_workspace_timeout_s == 1800.0
        assert config.agent_timeout_s == 1800.0
        assert config.solution_witness is False
        assert config.plan_trace is False
        assert config.witness_trace is False
        assert config.successors is False
        assert config.adversary_num_configs == 3
        assert config.adversary_task_seed_start == 0
        assert config.adversary_max_seed_attempts == 30


class TestValidate:
    def test_unknown_backend(self) -> None:
        with pytest.raises(ValueError):
            RunConfig("d", backend="banana").validate()

    def test_missing_backend_executable(self, monkeypatch: pytest.MonkeyPatch) -> None:
        def missing_executable(_name: str) -> None:
            return None

        monkeypatch.setattr(config_mod.shutil, "which", missing_executable)
        with pytest.raises(FileNotFoundError):
            RunConfig("d", backend="claude").validate()

    def test_missing_dry_run_dir(self) -> None:
        with pytest.raises(FileNotFoundError):
            RunConfig("d", agent_dry_run_dir="/no/such/dir").validate()

    def test_batch_size_out_of_range(self, tmp_path: Path) -> None:
        with pytest.raises(ValueError):
            RunConfig("d", agent_dry_run_dir=str(tmp_path), adversary_batch_size=0).validate()
        with pytest.raises(ValueError):
            RunConfig("d", agent_dry_run_dir=str(tmp_path), adversary_batch_size=51).validate()

    @pytest.mark.parametrize(
        ("field", "value"),
        (
            ("adversary_num_configs", 0),
            ("adversary_num_configs", 51),
            ("adversary_task_seed_start", -1),
            ("adversary_max_seed_attempts", 0),
            ("adversary_max_unverifiable_tasks", 0),
        ),
    )
    def test_adversary_probe_limits(
        self,
        tmp_path: Path,
        field: str,
        value: int,
    ) -> None:
        config = RunConfig("d", agent_dry_run_dir=str(tmp_path))
        setattr(config, field, value)
        with pytest.raises(ValueError, match="adversary"):
            config.validate()

    def test_nonpositive_budgets(self, tmp_path: Path) -> None:
        with pytest.raises(ValueError):
            RunConfig("d", agent_dry_run_dir=str(tmp_path), validation_max_num_states=0).validate()

    def test_negative_timeout_sentinels_are_rejected(self, tmp_path: Path) -> None:
        with pytest.raises(ValueError, match="timeouts"):
            RunConfig(
                "d", agent_dry_run_dir=str(tmp_path), run_watchdog_s=-1.0
            ).validate()
        with pytest.raises(ValueError, match="timeouts"):
            RunConfig(
                "d",
                agent_dry_run_dir=str(tmp_path),
                agent_workspace_timeout_s=-1.0,
            ).validate()

    def test_zero_timeout_sentinels_remain_unbounded(self, tmp_path: Path) -> None:
        RunConfig(
            "gripper",
            agent_dry_run_dir=str(tmp_path),
            run_watchdog_s=0.0,
            agent_workspace_timeout_s=0.0,
        ).validate()

    def test_held_out_limits_must_be_positive(self, tmp_path: Path) -> None:
        with pytest.raises(ValueError, match="test_data_batch_size"):
            RunConfig(
                "d", agent_dry_run_dir=str(tmp_path), test_data_batch_size=0
            ).validate()
        with pytest.raises(ValueError, match="held-out"):
            RunConfig(
                "d", agent_dry_run_dir=str(tmp_path), test_data_max_iters=0
            ).validate()

    def test_learning_proposal_limits_must_be_positive(self, tmp_path: Path) -> None:
        with pytest.raises(ValueError, match="learning loop limits"):
            RunConfig(
                "d", agent_dry_run_dir=str(tmp_path), generator_max_iters=0
            ).validate()
        with pytest.raises(ValueError, match="learning loop limits"):
            RunConfig(
                "d", agent_dry_run_dir=str(tmp_path), adversary_max_iters=0
            ).validate()

    def test_output_format_uses_runir_formats(self, tmp_path: Path) -> None:
        with pytest.raises(ValueError, match="output_format"):
            RunConfig(
                "d", agent_dry_run_dir=str(tmp_path), output_format="yaml"
            ).validate()

    def test_missing_domain_files(self, tmp_path: Path) -> None:
        # a real but non-existent domain trips the domain.pddl file check last
        with pytest.raises(FileNotFoundError):
            RunConfig("definitely_not_a_domain", agent_dry_run_dir=str(tmp_path)).validate()
