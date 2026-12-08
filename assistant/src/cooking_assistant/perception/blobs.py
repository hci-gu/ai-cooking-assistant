"""Colour-blob detector for the fake camera's test pattern.

No ML: finds saturated purple/red/green discs and calls them onion/tomato/basil. Because the
ground truth is known, it tests the whole pipeline (worker → events → overlay alignment →
synced view) without a model in the loop.
"""

from __future__ import annotations

import cv2
import numpy as np

from ..capture import Frame
from . import Detection

# label → list of (hue_lo, hue_hi) in OpenCV's 0..179 hue range; saturation/value must be high.
_COLOURS: dict[str, list[tuple[int, int]]] = {
    "onion": [(135, 165)],  # purple (red onion)
    "tomato": [(0, 8), (172, 179)],  # red wraps around 0
    "basil": [(45, 75)],  # green
}
_MIN_AREA_FRACTION = 0.0005


def _matches(label: str, vocabulary: list[str]) -> bool:
    label = label.lower()
    return any(label in v.lower() or v.lower() in label for v in vocabulary)


class BlobPerceiver:
    name = "blobs"

    def __init__(self) -> None:
        self._vocabulary = list(_COLOURS)

    def load(self) -> None:
        pass

    def set_vocabulary(self, labels: list[str]) -> None:
        self._vocabulary = labels

    def process(self, frame: Frame, confidence: float) -> list[Detection]:
        img = frame.image
        h, w = img.shape[:2]
        hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
        saturated = (hsv[..., 1] > 120) & (hsv[..., 2] > 60)
        min_area = _MIN_AREA_FRACTION * w * h

        detections: list[Detection] = []
        for label, ranges in _COLOURS.items():
            if not _matches(label, self._vocabulary):
                continue
            hue = hsv[..., 0]
            mask = np.zeros(hue.shape, bool)
            for lo, hi in ranges:
                mask |= (hue >= lo) & (hue <= hi)
            mask = (mask & saturated).astype(np.uint8) * 255
            contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            for c in contours:
                area = cv2.contourArea(c)
                if area < min_area:
                    continue
                x, y, bw, bh = cv2.boundingRect(c)
                # "Confidence" = how disc-like the blob is (area vs. its enclosing circle).
                (_, _), r = cv2.minEnclosingCircle(c)
                score = float(min(1.0, area / (np.pi * r * r + 1e-6)))
                if score < confidence:
                    continue
                poly = cv2.approxPolyDP(c, 2.0, True).reshape(-1, 2)
                detections.append(
                    Detection(
                        label=label,
                        score=round(score, 3),
                        bbox=(float(x), float(y), float(x + bw), float(y + bh)),
                        polygon=[(float(px), float(py)) for px, py in poly],
                    )
                )
        return detections
