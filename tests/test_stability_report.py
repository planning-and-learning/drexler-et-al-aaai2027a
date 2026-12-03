from __future__ import annotations

from pathlib import Path

import json

import pytest

from lgp.runtime.stability import write_report


def testwrite_report_rejects_existing_file(tmp_path: Path) -> None:
    report = tmp_path / "reports" / "report.json"

    write_report(report, {"runs": 1})

    with pytest.raises(FileExistsError):
        write_report(report, {"runs": 2})

    assert json.loads(report.read_text(encoding="utf-8")) == {"runs": 1}
