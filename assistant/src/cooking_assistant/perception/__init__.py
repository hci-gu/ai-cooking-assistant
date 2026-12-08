"""Perception: find and track ingredients/tools in frames.

A `Perceiver` takes a frame plus the vocabulary to look for (from the recipe) and returns
detections. `PerceptionWorker` (worker.py) runs one on a timer (default once a second) on the
newest frame, so it never queues behind the camera.

Backends (pick with `--perceiver`):
    blobs   colour-blob detector for the fake camera's test pattern: known ground truth,
            no ML, used to test the pipeline and overlay alignment
    yoloe   Ultralytics YOLOE (open-vocabulary, text-prompted instance segmentation)
"""

from __future__ import annotations

from typing import Protocol

from pydantic import BaseModel

from ..capture import Frame

#: Always looked for, on top of what the recipe mentions.
BASE_VOCABULARY = [
    "hand",
    "knife",
    "cutting board",
    "frying pan",
    "pot",
    "bowl",
    "spoon",
    "plate",
]


class Detection(BaseModel):
    label: str
    score: float
    #: Pixel coordinates in the source frame: [x1, y1, x2, y2].
    bbox: tuple[float, float, float, float]
    #: Stable id across frames, if the backend tracks.
    track_id: int | None = None
    #: Optional outline [[x, y], ...] in source pixels, for drawing masks.
    polygon: list[tuple[float, float]] | None = None


class Perceiver(Protocol):
    name: str

    def load(self) -> None:
        """Heavy setup (weights, device). Called once, on the worker thread."""

    def set_vocabulary(self, labels: list[str]) -> None: ...

    def process(self, frame: Frame, confidence: float) -> list[Detection]: ...


class NullPerceiver:
    name = "none"

    def load(self) -> None:
        pass

    def set_vocabulary(self, labels: list[str]) -> None:
        pass

    def process(self, frame: Frame, confidence: float) -> list[Detection]:
        return []


PERCEIVERS = ["none", "blobs", "yoloe"]


def create_perceiver(name: str, **options) -> Perceiver:
    """Build a backend by name. Imports lazily so heavy deps load only when used."""
    if name == "none":
        return NullPerceiver()
    if name == "blobs":
        from .blobs import BlobPerceiver

        return BlobPerceiver()
    if name == "yoloe":
        from .yoloe import YoloePerceiver

        return YoloePerceiver(**options)
    raise ValueError(f"unknown perceiver {name!r} (choose from {', '.join(PERCEIVERS)})")


def default_vocabulary(recipe_vocabulary: list[str] | None) -> list[str]:
    return list(dict.fromkeys([*(recipe_vocabulary or []), *BASE_VOCABULARY]))
