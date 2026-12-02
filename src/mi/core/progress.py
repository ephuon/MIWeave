from __future__ import annotations

import math
import os
import sys
import threading
import time
from collections.abc import Iterable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from typing import Any, TextIO, TypeVar

T = TypeVar("T")


def _duration(seconds: float) -> str:
    value = max(0, round(seconds))
    hours, remainder = divmod(value, 3600)
    minutes, seconds = divmod(remainder, 60)
    if hours:
        return f"{hours:d}:{minutes:02d}:{seconds:02d}"
    return f"{minutes:02d}:{seconds:02d}"


@dataclass
class StepProgress:
    status: str = "completed"


class ProgressReporter:
    """Newline-based progress reporting that remains readable after ``tee``."""

    def __init__(
        self,
        *,
        stream: TextIO | None = None,
        enabled: bool | None = None,
        update_interval: float | None = None,
        heartbeat_interval: float | None = None,
        width: int = 24,
    ) -> None:
        self.stream = stream or sys.stderr
        self.enabled = (
            os.getenv("MI_PROGRESS", "1").lower() not in {"0", "false", "no"}
            if enabled is None
            else enabled
        )
        self.update_interval = (
            float(os.getenv("MI_PROGRESS_UPDATE_SECONDS", "5"))
            if update_interval is None
            else update_interval
        )
        self.heartbeat_interval = (
            float(os.getenv("MI_PROGRESS_HEARTBEAT_SECONDS", "30"))
            if heartbeat_interval is None
            else heartbeat_interval
        )
        self.width = width
        self._lock = threading.Lock()
        self._stop = threading.Event()
        self._heartbeat: threading.Thread | None = None
        self._step: tuple[str, int, int, float] | None = None

    def _bar(self, completed: int, total: int | None) -> str:
        if total is None or total <= 0:
            return f"[{'?' * self.width}]"
        filled = min(self.width, math.floor(self.width * completed / total))
        return f"[{'#' * filled}{'-' * (self.width - filled)}]"

    def _write(self, message: str) -> None:
        if not self.enabled:
            return
        with self._lock:
            print(f"[MI-PROGRESS] {message}", file=self.stream, flush=True)

    def _step_line(self, *, status: str, completed: int) -> str:
        assert self._step is not None
        step_id, index, total, started = self._step
        percentage = 100 * completed / total
        return (
            f"overall {self._bar(completed, total)} {completed}/{total} "
            f"({percentage:5.1f}%) step={index}/{total}:{step_id} status={status} "
            f"elapsed={_duration(time.monotonic() - started)}"
        )

    def _heartbeat_loop(self) -> None:
        while not self._stop.wait(self.heartbeat_interval):
            if self._step is None:
                return
            self._write(self._step_line(status="running", completed=self._step[1] - 1))

    def begin_step(self, step_id: str, index: int, total: int) -> None:
        self._stop.clear()
        self._step = (step_id, index, total, time.monotonic())
        self._write(self._step_line(status="starting", completed=index - 1))
        if self.enabled and self.heartbeat_interval > 0:
            self._heartbeat = threading.Thread(
                target=self._heartbeat_loop,
                name=f"mi-progress-{step_id}",
                daemon=True,
            )
            self._heartbeat.start()

    def end_step(self, status: str) -> None:
        if self._step is None:
            return
        self._stop.set()
        if self._heartbeat is not None:
            self._heartbeat.join(timeout=1)
        completed = self._step[1] if status in {"completed", "cached"} else self._step[1] - 1
        self._write(self._step_line(status=status, completed=completed))
        self._heartbeat = None
        self._step = None

    @contextmanager
    def step(self, step_id: str, index: int, total: int) -> Iterator[StepProgress]:
        handle = StepProgress()
        self.begin_step(step_id, index, total)
        try:
            yield handle
        except BaseException:
            self.end_step("failed")
            raise
        else:
            self.end_step(handle.status)

    def track(
        self,
        iterable: Iterable[T],
        *,
        label: str,
        total: int | None = None,
        unit: str = "items",
    ) -> Iterator[T]:
        if total is None:
            try:
                total = len(iterable)  # type: ignore[arg-type]
            except TypeError:
                total = None
        completed = 0
        started = time.monotonic()
        last_update = started

        def emit(status: str) -> None:
            elapsed = max(time.monotonic() - started, 1e-9)
            rate = completed / elapsed
            percentage = f" ({100 * completed / total:5.1f}%)" if total else ""
            eta = (
                f" eta={_duration((total - completed) / rate)}"
                if total and completed and rate > 0 and completed < total
                else ""
            )
            step = self._step[0] if self._step else "unknown"
            denominator: Any = total if total is not None else "?"
            self._write(
                f"step={step} task={label} {self._bar(completed, total)} "
                f"{completed}/{denominator} {unit}{percentage} status={status} "
                f"elapsed={_duration(elapsed)} rate={rate:.2f}/{unit}{eta}"
            )

        emit("running")
        try:
            for item in iterable:
                yield item
                completed += 1
                now = time.monotonic()
                if now - last_update >= self.update_interval:
                    emit("running")
                    last_update = now
        except BaseException:
            emit("failed")
            raise
        else:
            emit("completed")
