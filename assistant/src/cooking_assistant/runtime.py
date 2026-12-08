"""Wires the pieces together: frame source → buffer → (perception → reasoning) → event bus."""

from __future__ import annotations

import asyncio
import contextlib
import logging
from pathlib import Path

from .capture import Frame, FrameSource, LatestFrameBuffer, open_source
from .events import EventBus, EventType
from .perception import Perceiver, default_vocabulary
from .perception.worker import PerceptionConfig, PerceptionWorker
from .reasoning import Reasoner
from .reasoning.worker import ReasoningConfig, ReasoningWorker
from .recipes import Recipe

log = logging.getLogger(__name__)


class Runtime:
    def __init__(
        self,
        source_spec: str,
        recipe: Recipe | None = None,
        perceiver: Perceiver | None = None,
        perception_config: PerceptionConfig | None = None,
        reasoner: Reasoner | None = None,
        reasoning_config: ReasoningConfig | None = None,
        zones_file: Path | None = None,
        narrator: dict | None = None,
    ) -> None:
        """`narrator`: ReasoningWorker narrator_* options (config, url, model)."""
        self.source_spec = source_spec
        self.recipe = recipe
        self.buffer = LatestFrameBuffer()
        self.bus = EventBus()
        self.source: FrameSource = open_source(source_spec, self.buffer, self._on_source_state)

        self.perception: PerceptionWorker | None = None
        if perceiver is not None:
            config = perception_config or PerceptionConfig()
            if not config.vocabulary:
                recipe_vocab = recipe.detection_vocabulary() if recipe else None
                config = config.model_copy(update={"vocabulary": default_vocabulary(recipe_vocab)})
            self.perception = PerceptionWorker(
                perceiver,
                self.buffer,
                self.bus.publish_threadsafe,
                config,
                detect_markers=bool(recipe and any(z.marker for z in recipe.zones)),
                marker_items=recipe.marker_items() if recipe else None,
            )

        self.reasoning: ReasoningWorker | None = None
        if reasoner is not None:
            if self.perception is None or recipe is None:
                raise ValueError("reasoning needs a perceiver and a recipe")
            self.reasoning = ReasoningWorker(
                reasoner,
                recipe,
                self.perception,
                self.bus.publish_threadsafe,
                reasoning_config,
                zones_file=zones_file,
                **{f"narrator_{k}": v for k, v in (narrator or {}).items()},
            )

        self._loop: asyncio.AbstractEventLoop | None = None
        self._frame_event: asyncio.Event | None = None
        self._tasks: list[asyncio.Task] = []
        #: Set when the server begins shutting down; long-lived streams end themselves.
        self.closing = False

    # -- lifecycle ----------------------------------------------------------------------

    async def start(self) -> None:
        self._loop = asyncio.get_running_loop()
        self._frame_event = asyncio.Event()
        self.bus.bind_loop(self._loop)
        self.buffer.add_listener(self._on_frame_threadsafe)
        self.source.start()
        if self.perception:
            self.perception.start()
        if self.reasoning:
            self.reasoning.start()
        self._tasks.append(asyncio.create_task(self._status_loop(), name="status"))
        if self.recipe:
            self.bus.publish(EventType.RECIPE_LOADED, {"recipe": self.recipe.model_dump()})
        message = f"source: {self.source.description}"
        self.bus.publish(EventType.LOG, {"level": "info", "message": message})

    async def stop(self) -> None:
        for t in self._tasks:
            t.cancel()
        for t in self._tasks:
            with contextlib.suppress(asyncio.CancelledError):
                await t
        self._tasks.clear()
        self.buffer.remove_listener(self._on_frame_threadsafe)
        if self.reasoning:
            await asyncio.to_thread(self.reasoning.stop)
        if self.perception:
            await asyncio.to_thread(self.perception.stop)
        await asyncio.to_thread(self.source.stop)

    # -- frames for async consumers -----------------------------------------------------

    def request_shutdown(self) -> None:
        """Thread/signal-safe: make `next_frame` return None so streams finish."""
        self.closing = True
        if self._loop is not None and not self._loop.is_closed():
            self._loop.call_soon_threadsafe(self._wake_frame_waiters)

    async def next_frame(self, after_id: int) -> Frame | None:
        """Wait for a frame newer than `after_id` (always the newest one).

        Returns None once shutdown has been requested.
        """
        assert self._frame_event is not None, "runtime not started"
        while not self.closing:
            frame = self.buffer.latest
            if frame is not None and frame.id > after_id:
                return frame
            event = self._frame_event
            await event.wait()
        return None

    def _on_frame_threadsafe(self, frame: Frame) -> None:
        # Called from the capture thread.
        if self._loop is not None and not self._loop.is_closed():
            self._loop.call_soon_threadsafe(self._wake_frame_waiters)

    def _wake_frame_waiters(self) -> None:
        assert self._frame_event is not None
        # Swap in a fresh Event so waiters that loop around block until the *next* frame.
        event, self._frame_event = self._frame_event, asyncio.Event()
        event.set()

    # -- status ---------------------------------------------------------------------------

    def status(self) -> dict:
        return {
            "source": {"spec": self.source_spec, **self.source.stats.as_dict()},
            "recipe": self.recipe.title if self.recipe else None,
            "pipeline": {
                "perception": self.perception.stats() if self.perception else None,
                "reasoning": self.reasoning.stats() if self.reasoning else None,
            },
        }

    async def _status_loop(self) -> None:
        while True:
            self.bus.publish(EventType.STATUS, self.status())
            await asyncio.sleep(1.0)

    def _on_source_state(self, connected: bool, error: str | None) -> None:
        # Called from the capture thread.
        if connected:
            self.bus.publish_threadsafe(EventType.SOURCE_CONNECTED, {"source": self.source_spec})
        else:
            self.bus.publish_threadsafe(
                EventType.SOURCE_DISCONNECTED, {"source": self.source_spec, "error": error}
            )
