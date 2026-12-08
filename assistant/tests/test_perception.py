import threading
import time

import cv2
import numpy as np
import pytest

from cooking_assistant.capture import Frame, LatestFrameBuffer
from cooking_assistant.devtools.fake_camera import PatternSource
from cooking_assistant.perception import create_perceiver, default_vocabulary
from cooking_assistant.perception.blobs import BlobPerceiver
from cooking_assistant.perception.worker import (
    PerceptionConfig,
    PerceptionConfigPatch,
    PerceptionWorker,
)
from cooking_assistant.perception.yoloe import MODELS_DIR


def scene() -> tuple[np.ndarray, dict[str, tuple[int, int, int]]]:
    """Counter-coloured image with discs at known places: label → (cx, cy, r)."""
    img = np.full((360, 640, 3), (180, 200, 215), np.uint8)
    truth = {"onion": (100, 100, 30), "tomato": (320, 200, 40), "basil": (520, 280, 20)}
    colours = {"onion": (140, 40, 130), "tomato": (40, 40, 220), "basil": (60, 160, 60)}
    for label, (x, y, r) in truth.items():
        cv2.circle(img, (x, y), r, colours[label], -1)
    return img, truth


def test_blobs_finds_discs_at_known_positions():
    img, truth = scene()
    p = BlobPerceiver()
    dets = p.process(Frame.from_image(1, img, quality=95), confidence=0.5)
    assert sorted(d.label for d in dets) == sorted(truth)
    for d in dets:
        x, y, r = truth[d.label]
        x1, y1, x2, y2 = d.bbox
        assert abs((x1 + x2) / 2 - x) < 3 and abs((y1 + y2) / 2 - y) < 3
        assert abs((x2 - x1) / 2 - r) < 3
        assert d.score > 0.8 and d.polygon


def test_blobs_respects_vocabulary():
    img, _ = scene()
    p = BlobPerceiver()
    p.set_vocabulary(["canned tomatoes", "knife"])  # "tomato" ⊂ "canned tomatoes"
    assert [d.label for d in p.process(Frame.from_image(1, img), 0.5)] == ["tomato"]


def test_default_vocabulary_merges_recipe_and_base():
    vocab = default_vocabulary(["onion", "knife"])
    assert vocab[:2] == ["onion", "knife"] and "cutting board" in vocab
    assert len(vocab) == len(set(vocab))


@pytest.fixture
def pattern_buffer():
    buf = LatestFrameBuffer()
    src = PatternSource(buf, width=640, height=360, fps=30)
    src.start()
    yield buf
    src.stop()


def collect(events: list, kind: str, n: int, timeout: float = 5.0) -> list[dict]:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        found = [d for t, d in events if t == kind]
        if len(found) >= n:
            return found
        time.sleep(0.02)
    raise AssertionError(f"wanted {n} {kind!r} events, got {[t for t, _ in events]}")


def test_worker_publishes_detections_at_interval(pattern_buffer):
    events: list[tuple[str, dict]] = []
    worker = PerceptionWorker(
        BlobPerceiver(),
        pattern_buffer,
        lambda t, d: events.append((t, d)),
        PerceptionConfig(interval_s=0.2, confidence=0.5, vocabulary=["onion", "tomato", "basil"]),
    )
    worker.start()
    try:
        results = collect(events, "detections", 3)
        r = results[-1]
        assert {o["label"] for o in r["objects"]} == {"onion", "tomato", "basil"}
        assert (r["width"], r["height"]) == (640, 360)
        assert r["inference_ms"] >= 0 and r["latency_ms"] >= r["inference_ms"]
        # Analysed frames are kept for the synced view, with increasing ids.
        ids = [x["frame_id"] for x in results]
        assert ids == sorted(set(ids))
        assert worker.analysed_frame(ids[-1]) is not None
        # ~0.2 s apart, not once per camera frame (30 fps).
        assert ids[-1] - ids[-2] >= 3

        # Live vocabulary change applies on the next analysis.
        worker.update_config(PerceptionConfigPatch(vocabulary=["basil", " ", "basil"]))
        assert worker.config.vocabulary == ["basil"]
        n = len([1 for t, _ in events if t == "detections"])
        latest = collect(events, "detections", n + 2)[-1]
        assert {o["label"] for o in latest["objects"]} == {"basil"}

        worker.update_config(PerceptionConfigPatch(enabled=False))
        deadline = time.monotonic() + 2
        while worker.state != "disabled" and time.monotonic() < deadline:
            time.sleep(0.02)
        assert worker.state == "disabled"
    finally:
        worker.stop()


def test_worker_reports_errors_without_dying(pattern_buffer):
    class Flaky(BlobPerceiver):
        calls = 0

        def process(self, frame, confidence):
            self.calls += 1
            if self.calls == 1:
                raise RuntimeError("boom")
            return super().process(frame, confidence)

    events: list[tuple[str, dict]] = []
    worker = PerceptionWorker(
        Flaky(),
        pattern_buffer,
        lambda t, d: events.append((t, d)),
        PerceptionConfig(interval_s=0.1),
    )
    worker.start()
    try:
        collect(events, "detections", 1)
        logs = [d for t, d in events if t == "log"]
        assert logs and "boom" in logs[0]["message"] and worker.errors == 1
    finally:
        worker.stop()


def test_create_perceiver_rejects_unknown():
    with pytest.raises(ValueError, match="unknown perceiver"):
        create_perceiver("nope")


@pytest.mark.skipif(
    not (MODELS_DIR / "yoloe-26s-seg.pt").exists()
    or not (MODELS_DIR / "mobileclip2_b.ts").exists(),
    reason="YOLOE weights not downloaded (run `cooking-assistant bench` once)",
)
def test_yoloe_smoke():
    """Real model: loads, takes a vocabulary, returns well-formed detections."""
    p = create_perceiver("yoloe", device="cpu")
    p.load()
    p.set_vocabulary(["tomato", "bowl"])
    img = np.full((480, 640, 3), 235, np.uint8)
    cv2.circle(img, (320, 240), 120, (30, 30, 210), -1)  # a big red "tomato"
    dets = p.process(Frame.from_image(1, img), confidence=0.05)
    assert isinstance(dets, list)
    for d in dets:
        assert d.label in {"tomato", "bowl"} and 0 <= d.score <= 1
        x1, y1, x2, y2 = d.bbox
        assert 0 <= x1 < x2 <= 640 and 0 <= y1 < y2 <= 480


# Keep threads from leaking between tests if an assertion fails mid-test.
@pytest.fixture(autouse=True)
def _no_thread_leak():
    before = threading.active_count()
    yield
    deadline = time.monotonic() + 3
    while threading.active_count() > before and time.monotonic() < deadline:
        time.sleep(0.05)


def test_yoloe_track_ids_never_reused_after_vocabulary_change():
    """Ultralytics restarts tracker ids at 1 after set_classes; we must not reuse them."""
    from types import SimpleNamespace

    from cooking_assistant.perception.yoloe import YoloePerceiver

    class T:  # minimal stand-in for a torch tensor
        def __init__(self, a):
            self.a = np.asarray(a, dtype=float)

        def cpu(self):
            return self

        def numpy(self):
            return self.a

        def __len__(self):
            return len(self.a)

    class FakeModel:
        def __init__(self):
            self.next_ids = []

        def set_classes(self, labels):
            self.names = dict(enumerate(labels))

        def track(self, image, **kwargs):
            ids = self.next_ids
            boxes = SimpleNamespace(
                xyxy=T([[0, 0, 10, 10]] * len(ids)),
                conf=T([0.5] * len(ids)),
                cls=T([0] * len(ids)),
                id=T(ids),
            )
            return [SimpleNamespace(boxes=_Boxes(boxes), masks=None, names=self.names)]

    class _Boxes(SimpleNamespace):
        def __init__(self, ns):
            super().__init__(**vars(ns))

        def __len__(self):
            return len(self.xyxy)

    p = YoloePerceiver()
    p._model = FakeModel()
    frame = Frame.from_image(1, np.zeros((10, 10, 3), np.uint8))

    p.set_vocabulary(["chair", "desk"])
    p._model.next_ids = [1, 2]
    assert [d.track_id for d in p.process(frame, 0.25)] == [1, 2]

    p.set_vocabulary(["office chair"])  # tracker restarts at 1 internally
    p._model.next_ids = [1]
    assert [d.track_id for d in p.process(frame, 0.25)] == [3]
    p._model.next_ids = [1, 2]
    assert [d.track_id for d in p.process(frame, 0.25)] == [3, 4]
