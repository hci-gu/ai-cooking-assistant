"""A stand-in for the Pi: serves MJPEG at /stream (same endpoints as ustreamer).

Serves the laptop webcam, a video file, or a synthetic test pattern, so the whole
pipeline (including the HTTP ingest path) can run without hardware.
"""

from __future__ import annotations

import json
import logging
import math
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import cv2
import numpy as np

from ..capture import FrameSource, LatestFrameBuffer, open_source

log = logging.getLogger(__name__)

BOUNDARY = "boundarydonotcross"  # same as ustreamer


class PatternSource(FrameSource):
    """A fake 'counter top' with a few moving objects, a clock and a frame counter."""

    def __init__(self, buffer: LatestFrameBuffer, width=1280, height=720, fps=15.0):
        super().__init__(buffer)
        self.width, self.height, self.fps = width, height, fps

    @property
    def description(self) -> str:
        return f"test-pattern {self.width}x{self.height}@{self.fps:g}"

    def _capture(self) -> None:
        w, h = self.width, self.height
        background = np.full((h, w, 3), (180, 200, 215), np.uint8)  # wooden-ish counter
        cv2.rectangle(
            background,
            (int(w * 0.1), int(h * 0.2)),
            (int(w * 0.45), int(h * 0.8)),
            (90, 140, 190),
            -1,
        )  # cutting board
        # pan
        cv2.circle(background, (int(w * 0.72), int(h * 0.5)), int(h * 0.25), (60, 60, 60), -1)
        # Saturated colours on a low-saturation background, so the `blobs` perceiver can find
        # them exactly: (BGR colour, radius, speed, phase) for red onion, tomato, basil.
        objects = [
            ((140, 40, 130), 40, 0.6, 0.0),
            ((40, 40, 220), 45, 0.4, 2.0),
            ((60, 160, 60), 25, 0.9, 4.0),
        ]
        start = time.monotonic()
        interval = 1.0 / self.fps
        next_due = start
        while not self._stop.is_set():
            t = time.monotonic() - start
            img = background.copy()
            for color, r, speed, phase in objects:
                x = int(w * (0.5 + 0.35 * math.sin(t * speed + phase)))
                y = int(h * (0.5 + 0.3 * math.cos(t * speed * 1.3 + phase)))
                cv2.circle(img, (x, y), r, color, -1)
            label = f"{time.strftime('%H:%M:%S')}  frame {self._next_id + 1}"
            cv2.putText(img, label, (20, h - 20), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 0), 2)
            self._emit_image(img)
            next_due += interval
            self._stop.wait(max(0.0, next_due - time.monotonic()))


def make_server(
    source: FrameSource, host: str = "0.0.0.0", port: int = 8080
) -> ThreadingHTTPServer:
    """HTTP server streaming whatever `source` publishes. Port 0 picks a free port."""
    buffer = source.buffer

    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.0"

        def log_message(self, fmt, *args):  # quieter than the default stderr spam
            log.debug("%s " + fmt, self.address_string(), *args)

        def do_GET(self):
            path = self.path.split("?")[0]
            if path in ("/stream", "/stream.mjpg"):
                self._stream()
            elif path == "/snapshot":
                frame = buffer.wait_next(timeout=5)
                if frame is None:
                    return self.send_error(503, "no frame")
                self._send(200, "image/jpeg", frame.jpeg)
            elif path == "/state":
                self._send(
                    200,
                    "application/json",
                    json.dumps(
                        {
                            "ok": True,
                            "source": source.description,
                            **source.stats.as_dict(),
                        }
                    ).encode(),
                )
            elif path == "/":
                self._send(200, "text/html", b'<img src="/stream" style="max-width:100%">')
            else:
                self.send_error(404)

        def _send(self, code: int, ctype: str, body: bytes) -> None:
            self.send_response(code)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def _stream(self) -> None:
            self.send_response(200)
            self.send_header("Content-Type", f"multipart/x-mixed-replace;boundary={BOUNDARY}")
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            last_id = -1
            try:
                while not server.closing.is_set():
                    frame = buffer.wait_next(last_id, timeout=0.5)
                    if frame is None:
                        continue
                    last_id = frame.id
                    self.wfile.write(
                        f"--{BOUNDARY}\r\nContent-Type: image/jpeg\r\n"
                        f"Content-Length: {len(frame.jpeg)}\r\n"
                        f"X-Timestamp: {frame.ts:.6f}\r\n\r\n".encode()
                        + frame.jpeg
                        + b"\r\n"
                    )
            except (BrokenPipeError, ConnectionResetError):
                pass

    server = ThreadingHTTPServer((host, port), Handler)
    server.daemon_threads = True
    #: Set to end all active streams (simulates the camera going away).
    server.closing = threading.Event()
    return server


def serve_fake_camera(
    source_spec: str | None,
    host: str = "0.0.0.0",
    port: int = 8080,
    width: int = 1280,
    height: int = 720,
    fps: float = 15.0,
) -> None:
    buffer = LatestFrameBuffer()
    source: FrameSource = (
        open_source(source_spec, buffer)
        if source_spec
        else PatternSource(buffer, width, height, fps)
    )
    source.start()
    server = make_server(source, host, port)
    print(f"fake camera ({source.description}) at http://localhost:{port}/stream  (Ctrl-C to stop)")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.closing.set()
        server.server_close()
        source.stop()
