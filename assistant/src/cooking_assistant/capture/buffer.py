from __future__ import annotations

import threading
from collections.abc import Callable

from .frame import Frame


class LatestFrameBuffer:
    """Holds only the most recent frame.

    For realtime it is better to drop frames than to queue them, so a slow consumer
    (e.g. a model running at 3 fps) always sees the newest frame and never builds a backlog.

    Thread-safe. Blocking consumers use `wait_next`; async code registers a listener with
    `add_listener` (called from the producer thread on every publish).
    """

    def __init__(self) -> None:
        self._cond = threading.Condition()
        self._latest: Frame | None = None
        self._listeners: list[Callable[[Frame], None]] = []

    @property
    def latest(self) -> Frame | None:
        return self._latest

    def publish(self, frame: Frame) -> None:
        with self._cond:
            self._latest = frame
            self._cond.notify_all()
        for listener in list(self._listeners):
            listener(frame)

    def wait_next(self, after_id: int = -1, timeout: float | None = None) -> Frame | None:
        """Block until a frame newer than `after_id` is available. None on timeout."""
        with self._cond:
            ok = self._cond.wait_for(
                lambda: self._latest is not None and self._latest.id > after_id, timeout
            )
            return self._latest if ok else None

    def add_listener(self, fn: Callable[[Frame], None]) -> None:
        self._listeners.append(fn)

    def remove_listener(self, fn: Callable[[Frame], None]) -> None:
        self._listeners.remove(fn)
