"""A progress bar for long runs, with no dependency beyond the standard library.

On a terminal the bar redraws in place. Anywhere else (a log file, a pipe) it
prints a plain line every ``log_every`` steps, so logs stay readable.
"""

from __future__ import annotations

import shutil
import sys
import threading
import time
from typing import TextIO

_WIDTH = 24


def duration(seconds: float) -> str:
    minutes = int(seconds) // 60
    if minutes < 1:
        return f"{int(seconds)}s"
    return f"{minutes // 60}h{minutes % 60:02d}m" if minutes >= 60 else f"{minutes}m"


def compact(number: int) -> str:
    for size, suffix in ((1_000_000, "M"), (1_000, "k")):
        if number >= size:
            return f"{number / size:.1f}{suffix}"
    return str(number)


class Bar:
    """Progress through ``total`` steps, ``initial`` of which were done before this run."""

    def __init__(
        self, label: str, total: int, *, initial: int = 0, stream: TextIO | None = None, log_every: int = 25,
    ) -> None:
        self._label, self._total, self._initial, self._done = label, total, initial, initial
        self._stream = stream if stream is not None else sys.stderr
        self._live = bool(getattr(self._stream, "isatty", lambda: False)())
        self._log_every, self._detail, self._drawn = log_every, "", False
        self._started, self._lock = time.monotonic(), threading.Lock()
        if self._live:
            self._draw()

    def _line(self) -> str:
        elapsed = time.monotonic() - self._started
        share = self._done / self._total if self._total else 1.0
        line = f"{self._label} {self._done}/{self._total} {share:4.0%}  {duration(elapsed)} elapsed"
        fresh = self._done - self._initial
        if fresh and self._done < self._total:
            line += f", ~{duration(elapsed / fresh * (self._total - self._done))} left"
        return f"{line}  {self._detail}".rstrip()

    def _draw(self) -> None:
        filled = int(_WIDTH * self._done / self._total) if self._total else _WIDTH
        label, _, rest = self._line().partition(" ")
        line = f"{label} {'█' * filled}{'░' * (_WIDTH - filled)} {rest}"
        # A line that wraps cannot be redrawn in place.
        self._stream.write("\r\033[K" + line[: shutil.get_terminal_size().columns - 1])
        self._stream.flush()
        self._drawn = True

    def advance(self, detail: str = "") -> None:
        """Record one finished step; ``detail`` is shown after the timing."""
        with self._lock:
            self._done += 1
            self._detail = detail
            if self._live:
                self._draw()
            elif self._done == self._total or (self._done - self._initial) % self._log_every == 0:
                print(f"[{self._line()}]", file=self._stream, flush=True)

    def write(self, line: str) -> None:
        """Print a message without breaking the bar."""
        with self._lock:
            if self._drawn:
                self._stream.write("\r\033[K")
            print(line, file=self._stream, flush=True)
            if self._live:
                self._draw()

    def close(self) -> None:
        with self._lock:
            if self._drawn:
                self._stream.write("\n")
                self._stream.flush()
                self._drawn = False
            self._live = False

    def __enter__(self) -> Bar:
        return self

    def __exit__(self, *_: object) -> None:
        self.close()


class Silent(Bar):
    """A bar that shows nothing, for callers that asked for no progress output."""

    def __init__(self, label: str = "", total: int = 0, **_: object) -> None:
        pass

    def advance(self, detail: str = "") -> None:
        pass

    def write(self, line: str) -> None:
        pass

    def close(self) -> None:
        pass
