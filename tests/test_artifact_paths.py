from __future__ import annotations

from pathlib import Path

from lgp.runtime.artifact_paths import (
    dictionary_files,
    relative_artifact,
    run_dir_for,
    safe_artifact_path,
    with_format,
)


def test_artifact_paths_normalize_runir_renderings(tmp_path: Path) -> None:
    run_dir = tmp_path / "task"
    dicts = run_dir / "dicts"
    dicts.mkdir(parents=True)
    (dicts / "features.md").write_text("features\n", encoding="utf-8")
    relative = "failures/open_state-001/witness.psv"

    absolute = safe_artifact_path(relative, run_dir.as_posix())

    assert absolute == (run_dir / relative).resolve().as_posix()
    assert safe_artifact_path("../secret.psv", run_dir.as_posix()) is None
    assert with_format(absolute, "md") == (run_dir / relative).with_suffix(".md").as_posix()
    assert run_dir_for(absolute) == run_dir.as_posix()
    assert dictionary_files(run_dir.as_posix(), "md") == ["dicts/features.md"]
    assert relative_artifact(relative, run_dir.as_posix(), run_dir.as_posix(), "md") == (
        "failures/open_state-001/witness.md"
    )
