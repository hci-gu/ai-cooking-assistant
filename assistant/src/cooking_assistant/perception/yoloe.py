"""Ultralytics YOLOE: open-vocabulary, text-prompted instance segmentation.

The vocabulary (from the recipe + base kitchen items) becomes the model's class list via a
text encoder (MobileCLIP), so it can be changed at runtime without retraining. Weights live in
`assistant/models/` (git-ignored) and download on first use.

Measured on an M1 Max (yoloe-26s-seg, 1280x720 input → imgsz 640): ~20 ms/frame on MPS.

Note: Ultralytics is AGPL-3.0.
"""

from __future__ import annotations

import logging
import time
from pathlib import Path

import cv2
import numpy as np

from ..capture import Frame
from . import Detection

log = logging.getLogger(__name__)

MODELS_DIR = Path(__file__).resolve().parents[3] / "models"
#: ByteTrack config tuned for ~1 Hz open-vocabulary detections (see the file for why).
TRACKER_CONFIG = Path(__file__).with_name("tracker.yaml")
DEFAULT_MODEL = "yoloe-26s-seg.pt"
#: Text encoder used by YOLOE-26 for text prompts.
TEXT_ENCODER = "mobileclip2_b.ts"


def pick_device(requested: str | None = None) -> str:
    if requested:
        return requested
    import torch

    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


class YoloePerceiver:
    name = "yoloe"

    def __init__(
        self,
        model: str = DEFAULT_MODEL,
        device: str | None = None,
        imgsz: int = 640,
        track: bool = True,
        agnostic_nms: bool = True,
        models_dir: Path = MODELS_DIR,
    ) -> None:
        self.model_name = model
        self.requested_device = device
        self.imgsz = imgsz
        self.track = track
        # Overlapping prompts ("chair" / "office chair", "onion" / "chopped onion") otherwise
        # produce two boxes for one object: NMS is per-class by default.
        self.agnostic_nms = agnostic_nms
        self.models_dir = Path(models_dir)
        self.device = "?"
        self.labels: list[str] = []
        self._model = None
        # set_classes() resets Ultralytics' tracker, which restarts ids at 1. Offset new ids
        # past every id handed out so far, so an id never refers to two different objects.
        self._id_offset = 0
        self._max_id = 0

    def load(self) -> None:
        from ultralytics import YOLOE
        from ultralytics.utils import SETTINGS
        from ultralytics.utils.downloads import attempt_download_asset

        self.models_dir.mkdir(parents=True, exist_ok=True)
        # Ultralytics looks for the text encoder in the current directory, then in its global
        # `weights_dir` setting, and otherwise downloads it into the current directory. Point
        # weights_dir at models/ for this process only (dict.__setitem__ skips writing
        # the user's global settings file), and pre-download the encoder there.
        dict.__setitem__(SETTINGS, "weights_dir", str(self.models_dir))
        attempt_download_asset(str(self.models_dir / TEXT_ENCODER))

        path = Path(self.model_name)
        if not path.exists():
            path = self.models_dir / self.model_name  # downloads here if missing
        self.device = pick_device(self.requested_device)
        self._model = YOLOE(str(path))
        log.info("YOLOE %s on %s", path.name, self.device)

    def set_vocabulary(self, labels: list[str]) -> None:
        assert self._model is not None, "load() first"
        labels = [label.strip() for label in labels if label.strip()] or ["object"]
        t0 = time.perf_counter()
        self._model.set_classes(labels)  # encodes the prompts with the text encoder
        self.labels = labels
        self._id_offset = self._max_id
        log.info(
            "YOLOE vocabulary (%d) set in %.0f ms", len(labels), (time.perf_counter() - t0) * 1e3
        )

    def process(self, frame: Frame, confidence: float) -> list[Detection]:
        assert self._model is not None, "load() first"
        if not self.labels:
            raise RuntimeError("no vocabulary set")
        kwargs = dict(
            conf=confidence,
            device=self.device,
            imgsz=self.imgsz,
            agnostic_nms=self.agnostic_nms,
            verbose=False,
        )
        if self.track:
            # persist=True keeps tracker state between calls → stable track ids.
            result = self._model.track(
                frame.image, persist=True, tracker=str(TRACKER_CONFIG), **kwargs
            )[0]
        else:
            result = self._model.predict(frame.image, **kwargs)[0]

        boxes = result.boxes
        if boxes is None or len(boxes) == 0:
            return []
        xyxy = boxes.xyxy.cpu().numpy()
        scores = boxes.conf.cpu().numpy()
        classes = boxes.cls.cpu().numpy().astype(int)
        ids = boxes.id.cpu().numpy().astype(int) + self._id_offset if boxes.id is not None else None
        if ids is not None and len(ids):
            self._max_id = max(self._max_id, int(ids.max()))
        polygons = result.masks.xy if result.masks is not None else None

        detections = []
        for i in range(len(xyxy)):
            detections.append(
                Detection(
                    label=result.names[classes[i]],
                    score=round(float(scores[i]), 3),
                    bbox=tuple(round(float(v), 1) for v in xyxy[i]),
                    track_id=int(ids[i]) if ids is not None else None,
                    polygon=_simplify(polygons[i]) if polygons is not None else None,
                )
            )
        return detections


def _simplify(poly: np.ndarray, epsilon: float = 2.0) -> list[tuple[float, float]] | None:
    """Reduce a mask outline to a few dozen points (keeps events small)."""
    if poly is None or len(poly) < 3:
        return None
    approx = cv2.approxPolyDP(poly.astype(np.float32).reshape(-1, 1, 2), epsilon, True)
    return [(round(float(x), 1), round(float(y), 1)) for x, y in approx.reshape(-1, 2)]
