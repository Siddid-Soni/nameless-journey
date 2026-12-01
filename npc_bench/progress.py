"""Dependency-free, thread-safe progress bars for the long data-generation runs.

On a terminal a bar redraws in place (``\\r``) at most every ``min_interval`` seconds; when stdout is not a TTY
(``| tee``, nohup, CI) it falls back to one plain line every 30 s.  Rate and ETA count only progress made in
THIS process, so a ``--resume`` run that starts at 1200/5000 reports an honest ETA.  :func:`log` prints a message
above the active bar (warnings never get glued onto the bar line).
"""

from __future__ import annotations

import sys
import threading
import time
from typing import Optional, TextIO

_LOCK = threading.RLock()
_ACTIVE: Optional["Bar"] = None


def _fmt(seconds: Optional[float]) -> str:
    if seconds is None or seconds != seconds or seconds == float("inf"):
        return "--:--"
    s = int(max(0, seconds))
    h, rem = divmod(s, 3600)
    m, s = divmod(rem, 60)
    return f"{h}:{m:02d}:{s:02d}" if h else f"{m:02d}:{s:02d}"


class Bar:
    def __init__(self, label: str, total: Optional[int], start: int = 0, unit: str = "",
                 stream: Optional[TextIO] = None, min_interval: float = 0.25, enabled: bool = True) -> None:
        global _ACTIVE
        self.label = label
        self.total = total
        self.n = self.n0 = int(start)
        self.unit = unit
        self.extra = ""
        self.stream = stream or sys.stdout
        self.enabled = enabled
        try:
            self.tty = self.stream.isatty()
        except (AttributeError, ValueError):
            self.tty = False
        self.min_interval = min_interval if self.tty else 30.0
        self.t0 = time.perf_counter()
        self._last = 0.0
        self._closed = False
        if enabled:
            with _LOCK:
                _ACTIVE = self
                self._draw(force=True)

    def render(self) -> str:
        el = time.perf_counter() - self.t0
        done = self.n - self.n0
        rate = done / el if el > 0 else 0.0
        if self.total:
            frac = min(1.0, self.n / self.total)
            width = 24
            filled = int(frac * width)
            bar = "█" * filled + "░" * (width - filled)
            eta = (self.total - self.n) / rate if rate > 0 else None
            head = f"{self.label} |{bar}| {self.n}/{self.total} {frac:4.0%}"
            tail = f"{rate:.2f}{self.unit}/s ETA {_fmt(eta)} elapsed {_fmt(el)}"
        else:
            head = f"{self.label} {self.n}"
            tail = f"{rate:.2f}{self.unit}/s elapsed {_fmt(el)}"
        return f"{head} | {tail}" + (f" | {self.extra}" if self.extra else "")

    def _draw(self, force: bool = False) -> None:
        now = time.perf_counter()
        if not self.enabled or self._closed or (not force and now - self._last < self.min_interval):
            return
        self._last = now
        if self.tty:
            self.stream.write("\r\033[K" + self.render())
        else:
            self.stream.write(self.render() + "\n")
        self.stream.flush()

    def update(self, n: Optional[int] = None, inc: int = 0, extra: Optional[str] = None,
               force: bool = False) -> None:
        with _LOCK:
            self.n = int(n) if n is not None else self.n + inc
            if extra is not None:
                self.extra = extra
            self._draw(force=force)

    def close(self, extra: Optional[str] = None) -> None:
        global _ACTIVE
        with _LOCK:
            if self._closed:
                return
            if extra is not None:
                self.extra = extra
            if self.enabled:
                if self.tty:
                    self.stream.write("\r\033[K" + self.render() + "\n")
                else:
                    self.stream.write(self.render() + "\n")
                self.stream.flush()
            self._closed = True
            if _ACTIVE is self:
                _ACTIVE = None

    def __enter__(self) -> "Bar":
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()


def log(msg: str) -> None:
    """Print ``msg`` on its own line above the active bar, then redraw the bar."""
    with _LOCK:
        bar = _ACTIVE
        if bar is not None and bar.tty and not bar._closed:
            bar.stream.write("\r\033[K")
        print(msg, flush=True)
        if bar is not None and bar.tty and not bar._closed:
            bar._draw(force=True)
