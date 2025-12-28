from __future__ import annotations

import time
from dataclasses import dataclass
from datetime import datetime
from typing import List, Optional, Tuple


@dataclass(frozen=True)
class StepEvent:
    name: str
    duration_ms: float


class StepTimer:
    """Lightweight step timer for per-request instrumentation."""

    def __init__(self, request_id: Optional[str] = None):
        self.request_id = request_id or datetime.now().strftime("%Y%m%d_%H%M%S_%f")
        self._t0 = time.perf_counter()
        self._events: List[Tuple[str, float]] = []  # (name, ms)

    class _Ctx:
        def __init__(self, timer: "StepTimer", name: str):
            self.timer = timer
            self.name = name
            self.start: Optional[float] = None

        def __enter__(self):
            self.start = time.perf_counter()
            return self

        def __exit__(self, exc_type, exc, tb):
            end = time.perf_counter()
            if self.timer is not None and self.start is not None:
                self.timer._events.append((self.name, (end - self.start) * 1000.0))
            return False

    def step(self, name: str):
        return StepTimer._Ctx(self, name)

    def add_duration_ms(self, name: str, duration_ms: float):
        self._events.append((name, float(duration_ms)))

    def total_ms(self) -> float:
        return (time.perf_counter() - self._t0) * 1000.0

    def get_events(self) -> List[StepEvent]:
        return [StepEvent(name=n, duration_ms=ms) for n, ms in self._events]

    def print_summary(self, prefix: Optional[str] = None):
        total_ms = self.total_ms()
        header = prefix or "⏱️ TIMING"
        print(f"{header} [req:{self.request_id}] total={total_ms:.1f} ms")
        for name, ms in self._events:
            print(f"  - {name}: {ms:.1f} ms")

    def get_summary_lines(self) -> List[str]:
        total_ms = self.total_ms()
        lines = [f"total={total_ms:.1f} ms"]
        for name, ms in self._events:
            lines.append(f"{name}: {ms:.1f} ms")
        return lines


