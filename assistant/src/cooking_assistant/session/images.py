"""Image shaping for the model: crop to the work area, shrink, label, tile, encode.

Image tokens scale with pixel count (~w*h/750), so every image sent is as small as it can be
while staying readable: a cropped work area at ~640 px is ~400-550 tokens, a full frame at
1024x576 ~790.
"""

from __future__ import annotations

import math

import cv2
import numpy as np

Box = tuple[float, float, float, float]  # normalized x0, y0, x1, y1


def parse_box(text: str) -> Box:
    parts = [float(p) for p in text.split(",")]
    if len(parts) != 4:
        raise ValueError(f"expected x0,y0,x1,y1, got {text!r}")
    x0, y0, x1, y1 = parts
    if not (0 <= x0 < x1 <= 1 and 0 <= y0 < y1 <= 1):
        raise ValueError(f"crop must be normalized 0-1 with x0<x1, y0<y1, got {text!r}")
    return x0, y0, x1, y1


def crop(image: np.ndarray, box: Box | None) -> np.ndarray:
    if box is None:
        return image
    h, w = image.shape[:2]
    x0, y0, x1, y1 = box
    return image[int(y0 * h) : int(y1 * h), int(x0 * w) : int(x1 * w)]


def fit(image: np.ndarray, max_side: int) -> np.ndarray:
    """Shrink so the longer side is at most `max_side` (never enlarges)."""
    h, w = image.shape[:2]
    scale = max_side / max(h, w)
    if scale >= 1:
        return image
    return cv2.resize(image, (round(w * scale), round(h * scale)), interpolation=cv2.INTER_AREA)


def label(image: np.ndarray, text: str) -> np.ndarray:
    """Draw `text` in the top-left corner (white with a dark outline; readable anywhere)."""
    out = image.copy()
    scale = max(0.45, min(out.shape[1] / 700, 1.0))
    org = (6, int(22 * scale) + 4)
    cv2.putText(out, text, org, cv2.FONT_HERSHEY_SIMPLEX, scale, (0, 0, 0), 4, cv2.LINE_AA)
    cv2.putText(out, text, org, cv2.FONT_HERSHEY_SIMPLEX, scale, (255, 255, 255), 1, cv2.LINE_AA)
    return out


def grid(image: np.ndarray, step: float = 0.1) -> np.ndarray:
    """Normalized-coordinate grid lines labelled .1 .2 ... (for reading off a box)."""
    out = image.copy()
    h, w = out.shape[:2]
    for i in range(1, round(1 / step)):
        f = i * step
        x, y = round(f * w), round(f * h)
        cv2.line(out, (x, 0), (x, h), (0, 230, 255), 1)
        cv2.line(out, (0, y), (w, y), (0, 230, 255), 1)
        for text, org in ((f"{f:.1f}"[1:], (x + 3, h - 6)), (f"{f:.1f}"[1:], (3, y - 4))):
            cv2.putText(out, text, org, cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 0, 0), 3, cv2.LINE_AA)
            cv2.putText(
                out, text, org, cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 230, 255), 1, cv2.LINE_AA
            )
    return out


def outline(image: np.ndarray, box: Box, color: tuple[int, int, int], text: str = "") -> np.ndarray:
    """Draw `box` (normalized) on `image` in place, with an optional label; returns it."""
    h, w = image.shape[:2]
    x0, y0, x1, y1 = box
    p0, p1 = (int(x0 * w), int(y0 * h)), (int(x1 * w) - 1, int(y1 * h) - 1)
    cv2.rectangle(image, p0, p1, color, 2)
    if text:
        org = (p0[0] + 4, p1[1] - 6)
        cv2.putText(image, text, org, cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 3, cv2.LINE_AA)
        cv2.putText(image, text, org, cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1, cv2.LINE_AA)
    return image


def contact_sheet(tiles: list[np.ndarray], cols: int | None = None, gap: int = 4) -> np.ndarray:
    """Tiles (any sizes; resized to the first one's) in a grid, left to right, top to bottom."""
    if not tiles:
        raise ValueError("no tiles")
    h, w = tiles[0].shape[:2]
    cols = cols or min(len(tiles), 3)
    rows = math.ceil(len(tiles) / cols)
    sheet = np.full((rows * h + (rows - 1) * gap, cols * w + (cols - 1) * gap, 3), 32, np.uint8)
    for i, tile in enumerate(tiles):
        if tile.shape[:2] != (h, w):
            tile = cv2.resize(tile, (w, h), interpolation=cv2.INTER_AREA)
        r, c = divmod(i, cols)
        sheet[r * (h + gap) : r * (h + gap) + h, c * (w + gap) : c * (w + gap) + w] = tile
    return sheet


def to_jpeg(image: np.ndarray, quality: int = 80) -> bytes:
    ok, buf = cv2.imencode(".jpg", image, [cv2.IMWRITE_JPEG_QUALITY, quality])
    if not ok:
        raise ValueError("could not encode JPEG")
    return buf.tobytes()
