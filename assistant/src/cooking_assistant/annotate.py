"""Server-side drawing. Used for the /annotated.mjpg debug stream, and later to make the
set-of-marks keyframes sent to the VLM. The visualizer draws its own overlay client-side."""

from __future__ import annotations

import time
import zlib

import cv2
import numpy as np

from .perception import Detection

_FONT = cv2.FONT_HERSHEY_SIMPLEX


def _color_for(key: str | int) -> tuple[int, int, int]:
    # Deterministic (across runs), reasonably distinct BGR colour per label/track.
    h = zlib.crc32(str(key).encode()) % 180
    hsv = np.uint8([[[h, 200, 255]]])
    b, g, r = cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)[0, 0]
    return int(b), int(g), int(r)


def draw_detections(image: np.ndarray, detections: list[Detection], numbered: bool = False) -> None:
    """Draw boxes in place. `numbered=True` draws [1], [2], ... marks for VLM prompting."""
    for i, d in enumerate(detections, start=1):
        color = _color_for(d.track_id if d.track_id is not None else d.label)
        x1, y1, x2, y2 = (int(v) for v in d.bbox)
        if d.polygon:
            pts = np.array(d.polygon, dtype=np.int32).reshape(-1, 1, 2)
            cv2.polylines(image, [pts], True, color, 2)
        cv2.rectangle(image, (x1, y1), (x2, y2), color, 2)
        text = f"[{i}]" if numbered else f"{d.label} {d.score:.2f}"
        (tw, th), _ = cv2.getTextSize(text, _FONT, 0.5, 1)
        cv2.rectangle(image, (x1, y1 - th - 6), (x1 + tw + 4, y1), color, -1)
        cv2.putText(image, text, (x1 + 2, y1 - 4), _FONT, 0.5, (0, 0, 0), 1, cv2.LINE_AA)


def draw_zones(image: np.ndarray, zones: list[tuple[str, list[list[float]]]]) -> None:
    """Zone outlines (polygons) with their names, e.g. [("PREP", [[x, y], ...]), ...]."""
    for name, poly in zones:
        pts = np.array(poly, dtype=np.int32).reshape(-1, 1, 2)
        cv2.polylines(image, [pts], True, (255, 255, 255), 4, cv2.LINE_AA)
        cv2.polylines(image, [pts], True, (0, 0, 0), 1, cv2.LINE_AA)
        x1 = int(min(pt[0] for pt in poly))
        y2 = int(max(pt[1] for pt in poly))
        (tw, th), _ = cv2.getTextSize(name, _FONT, 1.0, 2)
        cv2.rectangle(image, (x1, y2 - th - 12), (x1 + tw + 12, y2), (255, 255, 255), -1)
        cv2.putText(image, name, (x1 + 6, y2 - 6), _FONT, 1.0, (0, 0, 0), 2, cv2.LINE_AA)


def draw_hud(image: np.ndarray, lines: list[str]) -> None:
    """Small status text block in the top-left corner."""
    y = 22
    for line in [time.strftime("%H:%M:%S"), *lines]:
        cv2.putText(image, line, (10, y), _FONT, 0.55, (0, 0, 0), 3, cv2.LINE_AA)
        cv2.putText(image, line, (10, y), _FONT, 0.55, (255, 255, 255), 1, cv2.LINE_AA)
        y += 22
