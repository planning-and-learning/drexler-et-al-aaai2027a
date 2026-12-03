"""Live, line-buffered run log written to ``<output_dir>/run.log``.

Each run is a single process, so a module-level logfile path is sufficient and
avoids threading a logger through every call site. Lines are timestamped and
flushed immediately so the file can be ``tail -f``'d while a run is in progress.
"""

from __future__ import annotations

import time
from pathlib import Path

_logfile: Path | None = None
_t0: float = time.monotonic()


def set_console_logfile(path: Path) -> None:
    global _logfile, _t0
    _logfile = Path(path)
    _t0 = time.monotonic()
    try:
        _logfile.parent.mkdir(parents=True, exist_ok=True)
        with _logfile.open("x", encoding="utf-8"):
            pass
    except FileExistsError:
        pass
    except OSError:
        pass


def console(msg: str) -> None:
    if _logfile is None:
        return
    elapsed = time.monotonic() - _t0
    line = f"[{time.strftime('%H:%M:%S')} +{elapsed:6.1f}s] {msg}\n"
    try:
        with _logfile.open("a", encoding="utf-8") as fh:
            fh.write(line)
            fh.flush()
    except OSError:
        pass
