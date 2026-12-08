"""Frame sources. Each one runs in its own thread and publishes into a LatestFrameBuffer.

http(s)://...   MJPEG stream (the Pi / ustreamer, or `cooking-assistant fake-camera`)
0, 1, ...       local webcam index (via OpenCV)
path/to/clip    video file, replayed in real time (looped by default)
"""

from __future__ import annotations

import logging
import threading
import time
from abc import ABC, abstractmethod
from collections import deque
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import httpx

from .buffer import LatestFrameBuffer
from .frame import Frame
from .mjpeg import MultipartJpegParser, boundary_from_content_type

log = logging.getLogger(__name__)

StateCallback = Callable[[bool, str | None], None]
"""Called with (connected, error_message) whenever the connection state changes."""


@dataclass
class SourceStats:
    #: Window over which fps is measured.
    FPS_WINDOW_S = 2.0

    connected: bool = False
    frames: int = 0
    width: int | None = None
    height: int | None = None
    reconnects: int = 0
    #: Frames dropped because the JPEG was truncated/corrupt (USB or camera glitches).
    bad_frames: int = 0
    last_error: str | None = None
    last_frame_mono: float | None = None
    _recent: deque[float] = field(default_factory=deque, repr=False)

    def record_frame(self, mono: float) -> None:
        self.frames += 1
        self.last_frame_mono = mono
        self._recent.append(mono)
        while self._recent and mono - self._recent[0] > self.FPS_WINDOW_S:
            self._recent.popleft()

    def reset_rate(self) -> None:
        self._recent.clear()

    @property
    def fps(self) -> float:
        """Frames/second over the last FPS_WINDOW_S (0 if stalled)."""
        if len(self._recent) < 2 or (self.last_frame_age or 0) > self.FPS_WINDOW_S:
            return 0.0
        span = self._recent[-1] - self._recent[0]
        return (len(self._recent) - 1) / span if span > 0 else 0.0

    @property
    def last_frame_age(self) -> float | None:
        if self.last_frame_mono is None:
            return None
        return time.monotonic() - self.last_frame_mono

    def as_dict(self) -> dict:
        age = self.last_frame_age
        return {
            "connected": self.connected,
            "frames": self.frames,
            "fps": round(self.fps, 1),
            "width": self.width,
            "height": self.height,
            "reconnects": self.reconnects,
            "bad_frames": self.bad_frames,
            "last_error": self.last_error,
            "last_frame_age": None if age is None else round(age, 3),
        }


class FrameSource(ABC):
    """Base class: owns the capture thread, reconnect loop, frame ids and stats."""

    #: Max seconds between reconnect attempts.
    max_backoff = 5.0

    def __init__(self, buffer: LatestFrameBuffer, on_state: StateCallback | None = None) -> None:
        self.buffer = buffer
        self.stats = SourceStats()
        self._on_state = on_state
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._next_id = 0

    # -- public -------------------------------------------------------------------------

    @property
    @abstractmethod
    def description(self) -> str: ...

    def start(self) -> None:
        if self._thread is not None:
            return
        self._thread = threading.Thread(target=self._run, name=type(self).__name__, daemon=True)
        self._thread.start()

    def stop(self, timeout: float = 3.0) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout)
            self._thread = None

    @property
    def stopped(self) -> bool:
        return self._stop.is_set()

    # -- for subclasses -----------------------------------------------------------------

    @abstractmethod
    def _capture(self) -> None:
        """Connect and call `_emit_jpeg`/`_emit_image` until stopped or an error occurs.

        Raise on connection errors; returning normally also triggers a reconnect.
        """

    def _emit_jpeg(self, jpeg: bytes) -> None:
        # Webcams occasionally send a truncated/corrupt MJPEG frame. Check the start/end
        # markers (cheap, no decode) and drop broken ones so no consumer crashes on them.
        complete = jpeg.rstrip(b"\x00\r\n").endswith(b"\xff\xd9")
        if not (jpeg.startswith(b"\xff\xd8") and complete):
            self.stats.bad_frames += 1
            log.debug("dropped corrupt JPEG (%d bytes)", len(jpeg))
            return
        self._emit(Frame(id=self._take_id(), jpeg=jpeg))

    def _emit_image(self, image, quality: int = 85) -> None:
        self._emit(Frame.from_image(self._take_id(), image, quality))

    # -- internals ----------------------------------------------------------------------

    def _take_id(self) -> int:
        self._next_id += 1
        return self._next_id

    def _emit(self, frame: Frame) -> None:
        s = self.stats
        if not s.connected:
            self._set_connected(True, None)
        if s.width is None:
            s.width, s.height = frame.size  # decodes the first frame once
        s.record_frame(frame.mono)
        self.buffer.publish(frame)

    def _set_connected(self, connected: bool, error: str | None) -> None:
        self.stats.connected = connected
        self.stats.last_error = error
        if not connected:
            # Resolution may differ after a reconnect (camera reconfigured).
            self.stats.reset_rate()
            self.stats.width = self.stats.height = None
        if self._on_state:
            try:
                self._on_state(connected, error)
            except Exception:
                log.exception("source state callback failed")

    def _run(self) -> None:
        backoff = 0.5
        while not self._stop.is_set():
            error: str | None = None
            frames_before = self.stats.frames
            try:
                log.info("connecting to %s", self.description)
                self._capture()
                error = "stream ended"
            except Exception as e:
                error = f"{type(e).__name__}: {e}"
            if self._stop.is_set():
                break
            log.warning("source %s: %s", self.description, error)
            if self.stats.connected:
                self._set_connected(False, error)
            else:
                self.stats.last_error = error
            self.stats.reconnects += 1
            # Reset backoff if we got frames this time around, otherwise back off further.
            got_frames = self.stats.frames > frames_before
            backoff = 0.5 if got_frames else min(backoff * 2, self.max_backoff)
            self._stop.wait(backoff)
        if self.stats.connected:
            self._set_connected(False, "stopped")


class MjpegHttpSource(FrameSource):
    """Reads an MJPEG stream over HTTP, e.g. http://cookcam.local:8080/stream."""

    def __init__(self, url: str, buffer: LatestFrameBuffer, on_state: StateCallback | None = None):
        super().__init__(buffer, on_state)
        self.url = url

    @property
    def description(self) -> str:
        return self.url

    def _capture(self) -> None:
        # Fail fast on connect, but tolerate short stalls on read (Wi-Fi hiccups).
        timeout = httpx.Timeout(connect=3.0, read=5.0, write=5.0, pool=5.0)
        with httpx.stream("GET", self.url, timeout=timeout) as resp:
            resp.raise_for_status()
            content_type = resp.headers.get("content-type", "")
            boundary = boundary_from_content_type(content_type)
            if boundary is None:
                raise ValueError(f"not a multipart MJPEG stream (content-type: {content_type!r})")
            parser = MultipartJpegParser(boundary)
            # No chunk_size: get bytes as they arrive. A fixed size makes httpx collect that
            # many bytes first, which delays and batches frames.
            for chunk in resp.iter_raw():
                if self._stop.is_set():
                    return
                for jpeg in parser.feed(chunk):
                    self._emit_jpeg(jpeg)


class OpenCVSource(FrameSource):
    """Local webcam (int index) or video file (path) via OpenCV.

    Files are replayed at their native frame rate so downstream timing matches reality.
    """

    def __init__(
        self,
        target: int | str,
        buffer: LatestFrameBuffer,
        on_state: StateCallback | None = None,
        loop: bool = True,
        width: int | None = None,
        height: int | None = None,
    ):
        super().__init__(buffer, on_state)
        self.target = target
        self.loop = loop
        self.width = width
        self.height = height
        self.is_file = isinstance(target, str)

    @property
    def description(self) -> str:
        return f"file:{self.target}" if self.is_file else f"webcam:{self.target}"

    def _capture(self) -> None:
        cap = cv2.VideoCapture(self.target)
        try:
            if not cap.isOpened():
                raise OSError(f"could not open {self.description}")
            if not self.is_file:
                if self.width and self.height:
                    cap.set(cv2.CAP_PROP_FRAME_WIDTH, self.width)
                    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.height)
                cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
            file_fps = cap.get(cv2.CAP_PROP_FPS) if self.is_file else 0
            frame_interval = 1.0 / file_fps if file_fps and file_fps > 0 else 0.0
            next_due = time.monotonic()

            while not self._stop.is_set():
                ok, image = cap.read()
                if not ok:
                    if self.is_file and self.loop:
                        cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                        continue
                    return
                if frame_interval:
                    next_due += frame_interval
                    delay = next_due - time.monotonic()
                    if delay > 0:
                        self._stop.wait(delay)
                    elif delay < -1.0:
                        next_due = time.monotonic()  # fell far behind; don't try to catch up
                self._emit_image(image)
        finally:
            cap.release()


def open_source(
    spec: str, buffer: LatestFrameBuffer, on_state: StateCallback | None = None
) -> FrameSource:
    """Create the right source for a --source string (URL, webcam index or file path)."""
    if spec.startswith(("http://", "https://")):
        return MjpegHttpSource(spec, buffer, on_state)
    if spec.isdigit():
        return OpenCVSource(int(spec), buffer, on_state)
    path = Path(spec).expanduser()
    if not path.exists():
        raise FileNotFoundError(f"source {spec!r} is not a URL, webcam index or existing file")
    return OpenCVSource(str(path), buffer, on_state)
