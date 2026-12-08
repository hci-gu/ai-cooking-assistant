"""The session's clock and frame history, behind one interface for the MCP tools.

Session time `t` is seconds since the recording started; both implementations use it:

- `LiveTimeline`: reads the camera, records the session to video.mp4 (the same format as
  `cooking-assistant record`, so it can be replayed later) and keeps 1 fps of JPEGs on disk
  for looking back.
- `ReplayTimeline`: plays an existing recording on a virtual clock (optionally from an
  offset and/or sped up). Frames are read straight from the file, so looking back is exact.
  Session time == video time, so "12:34" means the same in the session and in the video.

Neither ever returns a frame from the future: `frame_at` clamps to `now()`.
"""

from __future__ import annotations

import bisect
import json
import logging
import threading
import time
from abc import ABC, abstractmethod
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from ..capture import LatestFrameBuffer, Recorder, open_source

log = logging.getLogger(__name__)


@dataclass
class SessionFrame:
    t: float  # session seconds
    wall: float  # unix time
    image: np.ndarray  # BGR


class Timeline(ABC):
    #: "live" or "replay"
    mode: str
    #: unix time of session t=0
    started_at: float

    @abstractmethod
    def now(self) -> float:
        """Current session time in seconds."""

    @abstractmethod
    def frame_at(self, t: float) -> SessionFrame:
        """The frame closest to session time `t` (clamped to [0, now])."""

    @abstractmethod
    def status(self) -> dict: ...

    def start(self) -> None:  # noqa: B027 - optional hook
        pass

    def stop(self) -> None:  # noqa: B027 - optional hook
        pass

    def wall(self, t: float) -> float:
        return self.started_at + t


class ReplayTimeline(Timeline):
    mode = "replay"

    def __init__(self, path: str | Path, start_s: float = 0.0, speed: float = 1.0) -> None:
        self.path = Path(path)
        self._cap = cv2.VideoCapture(str(self.path))
        if not self._cap.isOpened():
            raise OSError(f"could not open {self.path}")
        self.fps = self._cap.get(cv2.CAP_PROP_FPS) or 15.0
        self.frames = int(self._cap.get(cv2.CAP_PROP_FRAME_COUNT))
        self.duration = self.frames / self.fps
        self.start_s = max(0.0, min(start_s, self.duration))
        self.speed = speed
        self._lock = threading.Lock()
        self._t0 = time.monotonic()
        # Wall clock of video t=0: from the recorder's sidecar if there is one, so replayed
        # times read like the real evening; otherwise "now", minus the start offset.
        meta = self.path.with_suffix(".json")
        started = None
        if meta.exists():
            try:
                started = json.loads(meta.read_text()).get("started_at_unix")
            except (OSError, ValueError):
                log.warning("could not read %s", meta)
        self.started_at = started if started else time.time() - self.start_s

    def start(self) -> None:
        self._t0 = time.monotonic()

    def now(self) -> float:
        return min(self.duration, self.start_s + (time.monotonic() - self._t0) * self.speed)

    @property
    def ended(self) -> bool:
        return self.now() >= self.duration

    def frame_at(self, t: float) -> SessionFrame:
        t = max(0.0, min(t, self.now()))
        index = min(self.frames - 1, int(round(t * self.fps)))
        with self._lock:
            self._cap.set(cv2.CAP_PROP_POS_FRAMES, index)
            ok, image = self._cap.read()
        if not ok:
            raise RuntimeError(f"could not read frame {index} of {self.path}")
        t = index / self.fps
        return SessionFrame(t=t, wall=self.wall(t), image=image)

    def status(self) -> dict:
        return {
            "mode": self.mode,
            "source": str(self.path),
            "now_s": round(self.now(), 1),
            "duration_s": round(self.duration, 1),
            "start_s": self.start_s,
            "speed": self.speed,
            "ended": self.ended,
        }

    def stop(self) -> None:
        with self._lock:
            self._cap.release()


class LiveTimeline(Timeline):
    mode = "live"

    def __init__(
        self,
        spec: str,
        session_dir: Path,
        record: bool = True,
        record_fps: float = 15.0,
        history_fps: float = 1.0,
    ) -> None:
        self.spec = spec
        self.session_dir = Path(session_dir)
        self.frames_dir = self.session_dir / "frames"
        self.buffer = LatestFrameBuffer()
        self.source = open_source(spec, self.buffer)
        self.recorder = (
            Recorder(self.buffer, self.source, self.session_dir / "video.mp4", fps=record_fps)
            if record
            else None
        )
        self.history_interval = 1.0 / history_fps
        # Sorted (t, path) of the JPEGs kept for looking back.
        self._history_t: list[float] = []
        self._history_path: list[Path] = []
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._t0 = time.monotonic()
        self.started_at = time.time()

    def start(self) -> None:
        self.frames_dir.mkdir(parents=True, exist_ok=True)
        self.source.start()
        first = self.buffer.wait_next(timeout=10)
        if first is None:
            self.source.stop()
            raise ConnectionError(
                f"no frames from {self.source.description}: {self.source.stats.last_error}"
            )
        self._t0 = time.monotonic()
        self.started_at = time.time()
        if self.recorder:
            self.recorder.start(first)
            # Use the recorder's start so session t == video time in video.mp4.
            self.started_at = self.recorder.started_at or self.started_at
        self._thread = threading.Thread(target=self._keep_history, name="History", daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()
        if self._thread:
            self._thread.join(3.0)
        if self.recorder:
            self.recorder.stop()
        self.source.stop()

    def now(self) -> float:
        return time.monotonic() - self._t0

    def _keep_history(self) -> None:
        last_id = -1
        while not self._stop.wait(self.history_interval):
            frame = self.buffer.latest
            if frame is None or frame.id == last_id:
                continue
            last_id = frame.id
            t = frame.mono - self._t0
            path = self.frames_dir / f"{t:08.1f}.jpg"
            path.write_bytes(frame.jpeg)
            self._history_t.append(t)
            self._history_path.append(path)
            if self.recorder and int(t) % 30 == 0:
                self.recorder.write_meta()

    def frame_at(self, t: float) -> SessionFrame:
        now = self.now()
        t = max(0.0, min(t, now))
        latest = self.buffer.latest
        if latest is not None and t >= latest.mono - self._t0 - 0.5:
            ft = latest.mono - self._t0
            return SessionFrame(t=ft, wall=self.wall(ft), image=latest.image)
        if not self._history_t:
            raise LookupError("no frame history yet")
        i = bisect.bisect_left(self._history_t, t)
        candidates = [j for j in (i - 1, i) if 0 <= j < len(self._history_t)]
        j = min(candidates, key=lambda k: abs(self._history_t[k] - t))
        image = cv2.imread(str(self._history_path[j]))
        if image is None:
            raise RuntimeError(f"could not read {self._history_path[j]}")
        ft = self._history_t[j]
        return SessionFrame(t=ft, wall=self.wall(ft), image=image)

    def status(self) -> dict:
        s = self.source.stats
        status = {
            "mode": self.mode,
            "source": self.source.description,
            "now_s": round(self.now(), 1),
            "connected": s.connected,
            "source_fps": round(s.fps, 1),
            "reconnects": s.reconnects,
            "last_frame_age_s": None if s.last_frame_age is None else round(s.last_frame_age, 1),
            "history_frames": len(self._history_t),
        }
        if self.recorder:
            status["recording"] = self.recorder.status()
        return status
