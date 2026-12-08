"""Event protocol between the assistant and the visualizer (mirrored in visualizer/src/types.ts).

Every WebSocket message is an `Event`: {"id", "ts", "type", "data"}.
"""

from __future__ import annotations

import asyncio
import contextlib
import itertools
import logging
import time
from collections import deque
from typing import Any

from pydantic import BaseModel, Field

log = logging.getLogger(__name__)


class EventType:
    HELLO = "hello"  # first message on connect: {recipe, history, status}
    STATUS = "status"  # 1 Hz heartbeat: {source, pipeline}
    SOURCE_CONNECTED = "source.connected"
    SOURCE_DISCONNECTED = "source.disconnected"  # {error}
    RECIPE_LOADED = "recipe.loaded"  # {recipe}
    LOG = "log"  # {level, message}
    # {frame_id, frame_ts, width, height, perceiver, inference_ms, latency_ms,
    #  objects: [Detection]}  (see perception/worker.py)
    DETECTIONS = "detections"
    PERCEPTION_CONFIG = "perception.config"  # PerceptionConfig, after a live change
    # Which recipe items are in which zone (smoothed), after every perception result.
    SCENE = "scene"  # SceneState.as_dict()
    # Every reasoner answer: {assessment fields, reasoner, model, latency_ms, trigger, ...}
    REASONING = "reasoning"
    # Only when the current step changes: {current_step, previous_step, completed, confidence,
    # reasoning}. Kept in history, so it shows in the event log.
    RECIPE_PROGRESS = "recipe.progress"
    # {kind, message, step_id, speak, source: "llm" | "template", latency_ms}
    FEEDBACK = "feedback"
    REASONING_CONFIG = "reasoning.config"  # ReasoningConfig, after a live change
    # The cooking session (coach.py), whenever it changes: {state, started_at, plan, timers,
    # deviations, ...}. Spoken feedback comes as FEEDBACK: {kind, message, step_id, speak}.
    SESSION = "session"
    COACH_CONFIG = "coach.config"  # NarratorConfig, after a live change


#: Event types that are not kept in history (high-frequency or only useful live).
EPHEMERAL = {
    EventType.STATUS,
    EventType.DETECTIONS,
    EventType.SCENE,
    EventType.REASONING,
    EventType.SESSION,
}

_ids = itertools.count(1)


class Event(BaseModel):
    id: int = Field(default_factory=lambda: next(_ids))
    ts: float = Field(default_factory=time.time)
    type: str
    data: dict[str, Any] = Field(default_factory=dict)


class EventBus:
    """In-process async pub/sub with a short history for late joiners (e.g. a UI reload).

    `publish` must be called on the event loop; use `publish_threadsafe` from other threads
    (capture threads, model workers).
    """

    def __init__(self, history: int = 200, queue_size: int = 500) -> None:
        self._history: deque[Event] = deque(maxlen=history)
        self._subscribers: set[asyncio.Queue[Event]] = set()
        self._queue_size = queue_size
        self._loop: asyncio.AbstractEventLoop | None = None

    def bind_loop(self, loop: asyncio.AbstractEventLoop) -> None:
        self._loop = loop

    @property
    def history(self) -> list[Event]:
        return list(self._history)

    def publish(self, type: str, data: dict[str, Any] | None = None) -> Event:
        event = Event(type=type, data=data or {})
        if type not in EPHEMERAL:
            self._history.append(event)
            log.info("event %s %s", type, data or "")
        for q in self._subscribers:
            # Slow consumer: drop rather than block the pipeline.
            with contextlib.suppress(asyncio.QueueFull):
                q.put_nowait(event)
        return event

    def publish_threadsafe(self, type: str, data: dict[str, Any] | None = None) -> None:
        if self._loop is None or self._loop.is_closed():
            log.debug("dropping %s event: no event loop bound", type)
            return
        self._loop.call_soon_threadsafe(self.publish, type, data)

    def subscribe(self) -> asyncio.Queue[Event]:
        q: asyncio.Queue[Event] = asyncio.Queue(maxsize=self._queue_size)
        self._subscribers.add(q)
        return q

    def unsubscribe(self, q: asyncio.Queue[Event]) -> None:
        self._subscribers.discard(q)
