"""Records a source to .mp4 in real time, on its own thread.

Frames are repeated or dropped to keep timing: video time == wall time since start, so
"12:34 into the video" is "12:34 into the session". Next to the video, `<name>.json` holds
the wall-clock start, the source, reconnects and *stalls* (video-time spans where the feed
froze and the last frame was repeated). It is rewritten on every `write_meta`, so a crash
still leaves it behind.
"""

from __future__ import annotations

import json
import logging
import threading
import time
from collections.abc import Callable
from pathlib import Path

import cv2

from .buffer import LatestFrameBuffer
from .frame import Frame
from .sources import FrameSource

log = logging.getLogger(__name__)

#: A recorded frame older than this counts as a stall (the feed froze; frames are repeated).
STALL_S = 1.0


class Recorder:
    def __init__(
        self,
        buffer: LatestFrameBuffer,
        source: FrameSource,
        out: Path,
        fps: float = 15.0,
        on_message: Callable[[str], None] | None = None,
    ) -> None:
        self.buffer = buffer
        self.source = source
        self.out = Path(out)
        self.meta_path = self.out.with_suffix(".json")
        self.fps = fps
        self._say = on_message or log.info
        self.started_at: float | None = None  # unix time of video t=0
        self.written = 0
        self.undecodable = 0
        self.stalls: list[dict] = []  # {"start_s", "end_s"} in video time
        self._size: tuple[int, int] | None = None
        self._writer: cv2.VideoWriter | None = None
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._last_img = None

    @property
    def video_s(self) -> float:
        return round(self.written / self.fps, 2)

    @property
    def bad_frames(self) -> int:
        return self.source.stats.bad_frames + self.undecodable

    def start(self, first: Frame) -> None:
        """Start recording; `first` (a decodable frame) sets the video size."""
        self.out.parent.mkdir(parents=True, exist_ok=True)
        self._size = first.size
        self._last_img = first.image
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        self._writer = cv2.VideoWriter(str(self.out), fourcc, self.fps, self._size)
        self.started_at = time.time()
        self._thread = threading.Thread(target=self._run, name="Recorder", daemon=True)
        self._thread.start()

    def stop(self) -> None:
        """Stop and finalize the file (an mp4 that is never released won't play)."""
        self._stop.set()
        if self._thread is not None:
            self._thread.join(5.0)
            self._thread = None
        if self._writer is not None:
            self._writer.release()
            self._writer = None
            if self.stalls and self.stalls[-1]["end_s"] is None:
                self.stalls[-1]["end_s"] = self.video_s
            self.write_meta(finished=True)

    def status(self) -> dict:
        return {
            "video": str(self.out),
            "video_s": self.video_s,
            "stalls": len(self.stalls),
            "bad_frames": self.bad_frames,
            "size_mb": round(self.out.stat().st_size / 1e6, 1) if self.out.exists() else 0,
        }

    def write_meta(self, finished: bool = False) -> None:
        if self.started_at is None or self._size is None:
            return
        w, h = self._size
        stalled_s = sum(
            (s["end_s"] if s["end_s"] is not None else self.video_s) - s["start_s"]
            for s in self.stalls
        )
        meta = {
            "video": self.out.name,
            "source": self.source.description,
            "started_at": time.strftime("%Y-%m-%dT%H:%M:%S%z", time.localtime(self.started_at)),
            "started_at_unix": round(self.started_at, 3),
            "fps": self.fps,
            "width": w,
            "height": h,
            "frames": self.written,
            "duration_s": self.video_s,
            "finished": finished,
            "reconnects": self.source.stats.reconnects,
            # Corrupt camera frames: dropped by the source / repeated here when undecodable.
            "bad_frames": self.bad_frames,
            "stalls": self.stalls,
            "stalled_s": round(stalled_s, 2),
        }
        tmp = self.meta_path.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(meta, indent=2) + "\n")
        tmp.replace(self.meta_path)

    def _run(self) -> None:
        assert self._writer is not None and self._size is not None
        w, h = self._size
        interval = 1.0 / self.fps
        next_due = time.monotonic()
        while not self._stop.is_set():
            frame = self.buffer.latest
            stalled = frame.age > STALL_S
            open_stall = bool(self.stalls) and self.stalls[-1]["end_s"] is None
            if stalled and not open_stall:
                self.stalls.append({"start_s": self.video_s, "end_s": None})
                why = self.source.stats.last_error or "no frames"
                self._say(f"! feed stalled at {self.video_s:.0f}s ({why})")
            elif not stalled and open_stall:
                self.stalls[-1]["end_s"] = self.video_s
                self._say(f"feed back at {self.video_s:.0f}s")

            try:
                img = frame.image
            except ValueError:  # corrupt JPEG that got past the source's check
                self.undecodable += 1
                img = self._last_img
            if img.shape[1] != w or img.shape[0] != h:
                img = cv2.resize(img, (w, h))
            self._last_img = img
            self._writer.write(img)
            self.written += 1

            next_due += interval
            self._stop.wait(max(0.0, next_due - time.monotonic()))
