"""Runs a Perceiver on the newest frame at a fixed interval (default 1 Hz)."""

from __future__ import annotations

import logging
import threading
import time
from collections import OrderedDict
from collections.abc import Callable
from typing import Any

from pydantic import BaseModel, Field

from ..capture import Frame, LatestFrameBuffer
from ..events import EventType
from . import Detection, Perceiver
from .markers import detect_markers

log = logging.getLogger(__name__)

Publish = Callable[[str, dict[str, Any]], None]


class PerceptionConfig(BaseModel):
    enabled: bool = True
    #: Seconds between analyses. Cooking is slow; ~1 Hz is plenty.
    interval_s: float = Field(1.0, ge=0.05, le=60)
    confidence: float = Field(0.25, ge=0.0, le=1.0)
    vocabulary: list[str] = Field(default_factory=list)


class PerceptionConfigPatch(BaseModel):
    enabled: bool | None = None
    interval_s: float | None = Field(None, ge=0.05, le=60)
    confidence: float | None = Field(None, ge=0.0, le=1.0)
    vocabulary: list[str] | None = None


def _marker_detection(label: str, corners: list[list[float]]) -> Detection:
    """An ingredient card's marker as a detection: certain, outlined by the marker."""
    xs, ys = [c[0] for c in corners], [c[1] for c in corners]
    return Detection(
        label=label,
        score=1.0,
        bbox=(min(xs), min(ys), max(xs), max(ys)),
        polygon=[(x, y) for x, y in corners],
    )


class PerceptionWorker:
    #: How many analysed frames to keep (served at /frames/{id}.jpg for the synced view).
    keep_frames = 30

    def __init__(
        self,
        perceiver: Perceiver,
        buffer: LatestFrameBuffer,
        publish: Publish,
        config: PerceptionConfig | None = None,
        detect_markers: bool = False,
        marker_items: dict[int, str] | None = None,
    ) -> None:
        self.perceiver = perceiver
        #: Marker id → item label: markers on ingredient cards, reported as detections.
        self.marker_items = marker_items or {}
        #: Also look for ArUco markers (zone pages, ingredient cards) in each analysed frame.
        self.detect_markers = detect_markers or bool(self.marker_items)
        self.buffer = buffer
        self._publish = publish
        self._config = config or PerceptionConfig()
        self._lock = threading.Lock()
        self._vocab_dirty = True
        self._wake = threading.Event()
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._frames: OrderedDict[int, Frame] = OrderedDict()
        self._listeners: list[Callable[[dict[str, Any]], None]] = []

        self.state = "idle"  # idle | loading | running | disabled | error
        self.processed = 0
        self.errors = 0
        self.last_error: str | None = None
        self.last_inference_ms: float | None = None
        self.avg_inference_ms: float | None = None
        self.load_ms: float | None = None
        self.latest: dict[str, Any] | None = None

    # -- control --------------------------------------------------------------------------

    @property
    def config(self) -> PerceptionConfig:
        with self._lock:
            return self._config.model_copy(deep=True)

    def update_config(self, patch: PerceptionConfigPatch) -> PerceptionConfig:
        changes = patch.model_dump(exclude_none=True)
        if "vocabulary" in changes:
            changes["vocabulary"] = list(
                dict.fromkeys(v.strip() for v in changes["vocabulary"] if v.strip())
            )
        with self._lock:
            self._config = self._config.model_copy(update=changes)
            if "vocabulary" in changes:
                self._vocab_dirty = True
        self._wake.set()  # apply immediately instead of after the current interval
        return self.config

    def start(self) -> None:
        if self._thread is None:
            self._thread = threading.Thread(target=self._run, name="perception", daemon=True)
            self._thread.start()

    def stop(self, timeout: float = 5.0) -> None:
        self._stop.set()
        self._wake.set()
        if self._thread is not None:
            self._thread.join(timeout)
            self._thread = None

    def add_listener(self, fn: Callable[[dict[str, Any]], None]) -> None:
        """Called (on the perception thread) with every detections result."""
        self._listeners.append(fn)

    def analysed_frame(self, frame_id: int) -> Frame | None:
        with self._lock:
            return self._frames.get(frame_id)

    def stats(self) -> dict[str, Any]:
        def r(v: float | None) -> float | None:
            return None if v is None else round(v, 1)

        return {
            "perceiver": self.perceiver.name,
            "state": self.state,
            "processed": self.processed,
            "errors": self.errors,
            "last_error": self.last_error,
            "last_inference_ms": r(self.last_inference_ms),
            "avg_inference_ms": r(self.avg_inference_ms),
            "load_ms": r(self.load_ms),
            "last_frame_id": self.latest["frame_id"] if self.latest else None,
        }

    # -- loop -----------------------------------------------------------------------------

    def _run(self) -> None:
        self.state = "loading"
        t0 = time.perf_counter()
        try:
            self.perceiver.load()
        except Exception as e:
            self._fail(f"load failed: {type(e).__name__}: {e}")
            log.exception("perceiver load failed")
            return
        self.load_ms = (time.perf_counter() - t0) * 1000
        log.info("perceiver %s loaded in %.0f ms", self.perceiver.name, self.load_ms)

        last_id = -1
        while not self._stop.is_set():
            cfg = self.config
            tick = time.monotonic()
            if not cfg.enabled:
                self.state = "disabled"
            else:
                self.state = "running"
                frame = self.buffer.wait_next(last_id, timeout=1.0)
                if frame is not None:
                    last_id = frame.id
                    self._analyse(frame, cfg)
            # Sleep out the rest of the interval; config changes wake us early.
            self._wake.wait(max(0.0, cfg.interval_s - (time.monotonic() - tick)))
            self._wake.clear()

    def _analyse(self, frame: Frame, cfg: PerceptionConfig) -> None:
        try:
            with self._lock:
                vocab_dirty, self._vocab_dirty = self._vocab_dirty, False
            if vocab_dirty:
                self.perceiver.set_vocabulary(cfg.vocabulary)
            t0 = time.perf_counter()
            detections = self.perceiver.process(frame, cfg.confidence)
            ms = (time.perf_counter() - t0) * 1000
        except Exception as e:
            self.errors += 1
            message = f"{type(e).__name__}: {e}"
            if message != self.last_error:  # don't flood the event log with repeats
                log.exception("perception failed")
                self._publish(
                    EventType.LOG, {"level": "error", "message": f"perception: {message}"}
                )
            self.last_error = message
            return

        self.processed += 1
        self.last_inference_ms = ms
        self.avg_inference_ms = (
            ms if self.avg_inference_ms is None else (0.8 * self.avg_inference_ms + 0.2 * ms)
        )
        width, height = frame.size
        result = {
            "frame_id": frame.id,
            "frame_ts": frame.ts,
            "width": width,
            "height": height,
            "perceiver": self.perceiver.name,
            "inference_ms": round(ms, 1),
            # Frame capture → result ready. What the overlay lags behind the live feed.
            "latency_ms": round(frame.age * 1000, 1),
            "objects": [d.model_dump() for d in detections],
        }
        if self.detect_markers:
            markers = detect_markers(frame.image)
            result["markers"] = markers
            result["objects"] += [
                _marker_detection(self.marker_items[m["id"]], m["corners"]).model_dump()
                for m in markers
                if m["id"] in self.marker_items
            ]
        with self._lock:
            self._frames[frame.id] = frame
            while len(self._frames) > self.keep_frames:
                self._frames.popitem(last=False)
            self.latest = result
        self._publish(EventType.DETECTIONS, result)
        for fn in self._listeners:
            try:
                fn(result)
            except Exception:
                log.exception("perception listener failed")

    def _fail(self, message: str) -> None:
        self.state = "error"
        self.last_error = message
        self.errors += 1
        self._publish(EventType.LOG, {"level": "error", "message": f"perception: {message}"})
