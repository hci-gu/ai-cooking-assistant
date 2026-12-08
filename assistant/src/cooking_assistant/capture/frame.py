from __future__ import annotations

import threading
import time
from dataclasses import dataclass, field

import cv2
import numpy as np


@dataclass
class Frame:
    """One camera frame.

    Frames arrive JPEG-encoded (MJPEG), and most consumers (stream passthrough, recording)
    only need the bytes, so decoding happens lazily and is cached.
    """

    id: int
    jpeg: bytes
    #: Wall-clock time the frame was received (unix seconds). Used in events / UI.
    ts: float = field(default_factory=time.time)
    #: Monotonic receive time. Used for latency / fps maths.
    mono: float = field(default_factory=time.monotonic)

    _image: np.ndarray | None = field(default=None, init=False, repr=False)
    _lock: threading.Lock = field(default_factory=threading.Lock, init=False, repr=False)

    @property
    def image(self) -> np.ndarray:
        """Decoded BGR image (HxWx3, uint8). Decoded once on first access."""
        with self._lock:
            if self._image is None:
                img = cv2.imdecode(np.frombuffer(self.jpeg, np.uint8), cv2.IMREAD_COLOR)
                if img is None:
                    raise ValueError(f"frame {self.id}: could not decode JPEG")
                self._image = img
            return self._image

    @property
    def size(self) -> tuple[int, int]:
        """(width, height)."""
        h, w = self.image.shape[:2]
        return w, h

    @property
    def age(self) -> float:
        """Seconds since this frame was received."""
        return time.monotonic() - self.mono

    @classmethod
    def from_image(cls, id: int, image: np.ndarray, quality: int = 85) -> Frame:
        ok, buf = cv2.imencode(".jpg", image, [cv2.IMWRITE_JPEG_QUALITY, quality])
        if not ok:
            raise ValueError("could not encode JPEG")
        frame = cls(id=id, jpeg=buf.tobytes())
        frame._image = image
        return frame
