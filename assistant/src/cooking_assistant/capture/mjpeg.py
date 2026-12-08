"""MJPEG-over-HTTP (multipart/x-mixed-replace) parsing.

Hand-rolled instead of cv2.VideoCapture(url) because OpenCV's FFmpeg backend buffers
internally (adding latency) and hides connection errors. Parsing multipart ourselves is
simple and lets us forward the raw JPEG bytes without decoding them.
"""

from __future__ import annotations

import re

_SOI = b"\xff\xd8"  # JPEG start-of-image marker
_HEADER_END = b"\r\n\r\n"
_CONTENT_LENGTH = re.compile(rb"content-length:\s*(\d+)", re.IGNORECASE)
_MAX_BUFFER = 16 * 1024 * 1024


def boundary_from_content_type(content_type: str) -> bytes | None:
    """Extract the multipart boundary from a Content-Type header value."""
    m = re.search(r'boundary="?([^";]+)"?', content_type, re.IGNORECASE)
    if not m:
        return None
    b = m.group(1).strip()
    # Some servers put the leading dashes in the header value, most don't.
    return (b if b.startswith("--") else "--" + b).encode()


class MultipartJpegParser:
    """Incremental parser: `feed()` raw bytes, get back complete JPEG payloads.

    Uses each part's Content-Length when present (ustreamer, most cameras), and falls back to
    searching for the next boundary otherwise.
    """

    def __init__(self, boundary: bytes) -> None:
        self._boundary = boundary
        self._buf = bytearray()

    def feed(self, data: bytes) -> list[bytes]:
        self._buf += data
        frames: list[bytes] = []
        while True:
            frame = self._next_frame()
            if frame is None:
                break
            frames.append(frame)
        if len(self._buf) > _MAX_BUFFER:
            # Corrupt or unparseable stream: drop everything and resync at the next boundary.
            self._buf.clear()
        return frames

    def _next_frame(self) -> bytes | None:
        start = self._buf.find(self._boundary)
        if start < 0:
            return None
        header_end = self._buf.find(_HEADER_END, start)
        if header_end < 0:
            return None
        headers = bytes(self._buf[start:header_end])
        body_start = header_end + len(_HEADER_END)

        m = _CONTENT_LENGTH.search(headers)
        if m:
            body_end = body_start + int(m.group(1))
            if len(self._buf) < body_end:
                return None
            body = bytes(self._buf[body_start:body_end])
            del self._buf[:body_end]
        else:
            next_boundary = self._buf.find(self._boundary, body_start)
            if next_boundary < 0:
                return None
            body = bytes(self._buf[body_start:next_boundary]).rstrip(b"\r\n")
            del self._buf[:next_boundary]

        if not body.startswith(_SOI):
            # Not a JPEG part (or garbage); skip it.
            return self._next_frame()
        return body
