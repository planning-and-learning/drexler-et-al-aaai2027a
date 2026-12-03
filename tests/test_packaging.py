from __future__ import annotations

import tomllib
from pathlib import Path
from typing import Any, cast


def _pyproject() -> dict[str, Any]:
    return tomllib.loads((Path(__file__).resolve().parents[1] / "pyproject.toml").read_text())


def test_console_scripts_are_declared() -> None:
    project = cast(dict[str, Any], _pyproject()["project"])
    scripts = project["scripts"]
    assert scripts == {
        "prompt-prove-patch": "lgp.runtime.main:main",
        "prompt-prove-patch-test-data": "lgp.runtime.test_data:main",
        "prompt-prove-patch-stability": "lgp.runtime.stability:main",
    }


def test_wheel_includes_runtime_package() -> None:
    assert _pyproject()["tool"]["hatch"]["build"]["targets"]["wheel"]["packages"] == [
        "src/lgp"
    ]
