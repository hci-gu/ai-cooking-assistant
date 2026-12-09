"""Kitchen timers on the session clock, and the event queue that wakes Claude up.

Timers run on *session* time, so in a replay at 4x a 2-minute timer rings after 30 wall
seconds, the same moment in the recording it would have rung live.

Events (a timer ringing, the replay ending) wait in `EventQueue` until a waiter takes them:
`cooking-assistant wait` long-polls GET /events/wait, which returns as soon as there is an
event or when its timeout (session seconds) runs out. Claude keeps one such wait running in
the background; when it exits, Claude is re-invoked with its output.
"""

from __future__ import annotations

import itertools
import re
import threading
from collections.abc import Callable
from dataclasses import asdict, dataclass

Clock = Callable[[], float]

_NUM = r"(\d+(?:\.\d+)?)"
_HMS = re.compile(rf"(?:{_NUM}h)?(?:{_NUM}m(?:in)?)?(?:{_NUM}s(?:ec)?)?")


def parse_duration(text: str | float | int) -> float:
    """ "2:30", "150", "90s", "2m", "1m30s", "1.5 min" → seconds."""
    if isinstance(text, int | float):
        seconds = float(text)
    else:
        s = text.strip().lower().replace(" ", "")
        if ":" in s:
            parts = [float(p) for p in s.split(":")]
            seconds = 0.0
            for p in parts:
                seconds = seconds * 60 + p
        elif m := _HMS.fullmatch(s):
            if not any(m.groups()):
                raise ValueError(text)
            h, mins, secs = (float(g) if g else 0.0 for g in m.groups())
            seconds = h * 3600 + mins * 60 + secs
        else:
            seconds = float(s)
    if seconds <= 0:
        raise ValueError(f"duration must be positive: {text!r}")
    return seconds


@dataclass
class Timer:
    id: int
    label: str
    duration_s: float
    started_t: float
    due_t: float
    #: What Claude should do/check when it rings (shown to Claude in the wake-up event).
    reminder: str = ""
    fired: bool = False
    cancelled: bool = False

    def remaining(self, now: float) -> float:
        return max(0.0, self.due_t - now)

    @property
    def active(self) -> bool:
        return not self.fired and not self.cancelled


class EventQueue:
    """Events not yet delivered to a waiter. Single consumer (Claude's background wait)."""

    def __init__(self) -> None:
        self._pending: list[dict] = []
        self._lock = threading.Lock()
        self._ids = itertools.count(1)

    def push(self, kind: str, **data) -> dict:
        event = {"id": next(self._ids), "kind": kind, **data}
        with self._lock:
            self._pending.append(event)
        return event

    def push_merged(self, kind: str, keep: tuple[str, ...] = (), **data) -> dict:
        """Like push, but merges into an undelivered event of the same kind: its fields
        become `data` except those named in `keep`, and `count` goes up. So changes that
        pile up while Claude is busy wake it once."""
        with self._lock:
            old = next((e for e in self._pending if e["kind"] == kind), None)
            if old is None:
                event = {"id": next(self._ids), "kind": kind, "count": 1, **data}
                self._pending.append(event)
                return event
            old.update({k: v for k, v in data.items() if k not in keep})
            old["count"] += 1
            return old

    def take(self) -> list[dict]:
        with self._lock:
            events, self._pending = self._pending, []
        return events

    def __len__(self) -> int:
        return len(self._pending)


class TimerBoard:
    def __init__(self, clock: Clock, on_fire: Callable[[Timer], None]) -> None:
        self.clock = clock
        self.on_fire = on_fire
        self.timers: list[Timer] = []
        self._ids = itertools.count(1)
        self._lock = threading.Lock()

    def set(
        self,
        label: str,
        duration_s: float,
        reminder: str = "",
        started_t: float | None = None,
    ) -> tuple[Timer, Timer | None]:
        """Start a timer. An active timer with the same label is replaced (returned second),
        so re-setting "pasta" extends or shortens it. `started_t` (session time, not in the
        future) backdates it: food that went in before we noticed counts from then."""
        now = self.clock()
        start = now if started_t is None else min(started_t, now)
        label = label.strip() or "timer"
        with self._lock:
            replaced = self._find_active(label)
            if replaced:
                replaced.cancelled = True
            timer = Timer(next(self._ids), label, duration_s, start, start + duration_s, reminder)
            self.timers.append(timer)
        return timer, replaced

    def cancel(self, key: str | int) -> Timer | None:
        with self._lock:
            timer = self._find_active(key)
            if timer:
                timer.cancelled = True
            return timer

    def active(self) -> list[Timer]:
        return sorted((t for t in self.timers if t.active), key=lambda t: t.due_t)

    def check(self) -> list[Timer]:
        """Fire every timer that is due; call this often (a ticker thread does)."""
        now = self.clock()
        with self._lock:
            due = [t for t in self.timers if t.active and t.due_t <= now]
            for t in due:
                t.fired = True
        for t in due:
            self.on_fire(t)
        return due

    def as_dicts(self, now: float) -> list[dict]:
        return [
            {**asdict(t), "remaining_s": round(t.remaining(now), 1)}
            for t in self.timers
            if t.active
        ]

    def _find_active(self, key: str | int) -> Timer | None:
        for t in self.timers:
            if t.active and (
                (isinstance(key, int) and t.id == key)
                or str(key).strip().lower() in (str(t.id), t.label.lower())
            ):
                return t
        return None
