"""ArUco fiducial markers: a robust way to locate fixed zones (e.g. printed zone pages).

Open-vocabulary detection can't reliably find a *printed* frying pan (measured: never above
0.12 confidence), and zones don't move anyway. A marker is found in a few ms at any angle,
and its four corners tell exactly where the page around it is (see scene.py).
"""

from __future__ import annotations

from typing import Any

import cv2
import numpy as np

#: 4x4 bit markers, ids 0-49: big cells, easy to detect from far away.
DICTIONARY = cv2.aruco.DICT_4X4_50

_detector: cv2.aruco.ArucoDetector | None = None


def _get_detector() -> cv2.aruco.ArucoDetector:
    global _detector
    if _detector is None:
        _detector = cv2.aruco.ArucoDetector(
            cv2.aruco.getPredefinedDictionary(DICTIONARY), cv2.aruco.DetectorParameters()
        )
    return _detector


def detect_markers(image: np.ndarray) -> list[dict[str, Any]]:
    """[{id, corners: [[x, y] × 4]}] with corners clockwise from the marker's top-left."""
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) if image.ndim == 3 else image
    corners, ids, _ = _get_detector().detectMarkers(gray)
    if ids is None:
        return []
    return [
        {
            "id": int(i),
            "corners": [[round(float(x), 1), round(float(y), 1)] for x, y in c.reshape(-1, 2)],
        }
        for i, c in zip(ids.ravel(), corners, strict=True)
    ]


def marker_image(marker_id: int, pixels: int) -> np.ndarray:
    """Printable marker (grayscale, black on white), `pixels` wide."""
    return cv2.aruco.generateImageMarker(
        cv2.aruco.getPredefinedDictionary(DICTIONARY), marker_id, pixels
    )


def page_quad(
    corners: list[list[float]],
    size_cm: float,
    position_cm: tuple[float, float],
    page_cm: tuple[float, float],
) -> list[list[float]]:
    """Image corners of the page a marker is printed on (perspective-correct).

    `position_cm` is the marker's top-left corner on the page, `page_cm` the page size.
    """
    px, py = position_cm
    src = np.float32(
        [[px, py], [px + size_cm, py], [px + size_cm, py + size_cm], [px, py + size_cm]]
    )
    h = cv2.getPerspectiveTransform(src, np.float32(corners))
    w, hh = page_cm
    page = np.float32([[[0, 0]], [[w, 0]], [[w, hh]], [[0, hh]]])
    return [
        [round(float(x), 1), round(float(y), 1)]
        for x, y in cv2.perspectiveTransform(page, h).reshape(-1, 2)
    ]
