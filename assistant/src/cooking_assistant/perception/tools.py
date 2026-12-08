"""Offline perception tools: `analyze` a recorded clip and `bench` a backend's speed."""

from __future__ import annotations

import json
import statistics
import time
from collections import defaultdict
from pathlib import Path

import cv2

from ..annotate import draw_detections, draw_hud
from ..capture import Frame, LatestFrameBuffer, open_source
from . import Detection, Perceiver


def _load(perceiver: Perceiver, vocabulary: list[str]) -> tuple[float, float]:
    t0 = time.perf_counter()
    perceiver.load()
    t1 = time.perf_counter()
    perceiver.set_vocabulary(vocabulary)
    t2 = time.perf_counter()
    return (t1 - t0) * 1000, (t2 - t1) * 1000


def _percentile(values: list[float], p: float) -> float:
    values = sorted(values)
    return values[min(len(values) - 1, int(round(p / 100 * (len(values) - 1))))]


def analyze(
    clip: Path,
    perceiver: Perceiver,
    vocabulary: list[str],
    confidence: float,
    every_s: float,
    out_dir: Path,
) -> Path:
    """Run `perceiver` on one frame every `every_s` seconds of video.

    Writes out_dir/detections.jsonl (one line per analysed frame) and out_dir/annotated.mp4
    (the analysed frames with detections drawn, played back in real time).
    """
    cap = cv2.VideoCapture(str(clip))
    if not cap.isOpened():
        raise OSError(f"could not open {clip}")
    fps = cap.get(cv2.CAP_PROP_FPS) or 15.0
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    step = max(1, round(fps * every_s))
    out_dir.mkdir(parents=True, exist_ok=True)

    load_ms, vocab_ms = _load(perceiver, vocabulary)
    print(
        f"{perceiver.name}: loaded in {load_ms:.0f} ms, vocabulary ({len(vocabulary)}) in "
        f"{vocab_ms:.0f} ms. Analysing {clip.name}: {total} frames @ {fps:.1f} fps, "
        f"every {step} frames"
    )

    # Warm up on the first frame so the first timing isn't the cold start (~0.5 s on MPS).
    ok, first = cap.read()
    if ok:
        perceiver.process(Frame.from_image(0, first), confidence)
    cap.set(cv2.CAP_PROP_POS_FRAMES, 0)

    writer = None
    timings: list[float] = []
    per_label: dict[str, list[float]] = defaultdict(list)
    with open(out_dir / "detections.jsonl", "w") as jsonl:
        index = 0
        while True:
            ok, image = cap.read()
            if not ok:
                break
            if index % step == 0:
                frame = Frame.from_image(index, image)
                t0 = time.perf_counter()
                detections = perceiver.process(frame, confidence)
                ms = (time.perf_counter() - t0) * 1000
                timings.append(ms)
                for d in detections:
                    per_label[d.label].append(d.score)
                video_t = index / fps
                jsonl.write(
                    json.dumps(
                        {
                            "frame_index": index,
                            "video_time_s": round(video_t, 2),
                            "inference_ms": round(ms, 1),
                            "objects": [d.model_dump() for d in detections],
                        }
                    )
                    + "\n"
                )

                annotated = image.copy()
                draw_detections(annotated, detections)
                draw_hud(annotated, [f"t={video_t:6.1f}s  frame {index}", f"{ms:.0f} ms"])
                if writer is None:
                    h, w = annotated.shape[:2]
                    writer = cv2.VideoWriter(
                        str(out_dir / "annotated.mp4"),
                        cv2.VideoWriter_fourcc(*"mp4v"),
                        1.0 / (step / fps),
                        (w, h),
                    )
                writer.write(annotated)
                print(f"\r  {index}/{total}  {ms:5.0f} ms  {len(detections):2d} objects", end="")
            index += 1
    print()
    cap.release()
    if writer is not None:
        writer.release()

    if timings:
        print(
            f"analysed {len(timings)} frames: inference mean {statistics.mean(timings):.0f} ms, "
            f"p95 {_percentile(timings, 95):.0f} ms"
        )
    print("detections per label (frames seen, mean score):")
    for label, scores in sorted(per_label.items(), key=lambda kv: -len(kv[1])):
        print(f"  {label:24s} {len(scores):5d}  {statistics.mean(scores):.2f}")
    missing = [v for v in vocabulary if v not in per_label]
    if missing:
        print(f"never detected: {', '.join(missing)}")
    print(f"wrote {out_dir}/detections.jsonl and {out_dir}/annotated.mp4")
    return out_dir


def bench(
    source_spec: str,
    perceiver: Perceiver,
    vocabulary: list[str],
    confidence: float,
    runs: int,
    warmup: int = 3,
) -> dict:
    """Time `perceiver` on live frames from a source (camera, URL or file)."""
    buffer = LatestFrameBuffer()
    source = open_source(source_spec, buffer)
    source.start()
    try:
        frame = buffer.wait_next(timeout=10)
        if frame is None:
            raise RuntimeError(f"no frames from {source.description}: {source.stats.last_error}")
        load_ms, vocab_ms = _load(perceiver, vocabulary)
        w, h = frame.size
        print(
            f"{perceiver.name}: load {load_ms:.0f} ms, vocabulary ({len(vocabulary)}) "
            f"{vocab_ms:.0f} ms, input {w}x{h}"
        )

        timings: list[float] = []
        counts: list[int] = []
        last_id = -1
        for i in range(warmup + runs):
            frame = buffer.wait_next(last_id, timeout=5) or frame
            last_id = frame.id
            t0 = time.perf_counter()
            detections: list[Detection] = perceiver.process(frame, confidence)
            ms = (time.perf_counter() - t0) * 1000
            if i >= warmup:
                timings.append(ms)
                counts.append(len(detections))
        result = {
            "perceiver": perceiver.name,
            "runs": runs,
            "mean_ms": statistics.mean(timings),
            "p50_ms": _percentile(timings, 50),
            "p95_ms": _percentile(timings, 95),
            "mean_objects": statistics.mean(counts),
        }
        print(
            f"{runs} runs: mean {result['mean_ms']:.1f} ms, p50 {result['p50_ms']:.1f} ms, "
            f"p95 {result['p95_ms']:.1f} ms, {result['mean_objects']:.1f} objects/frame"
        )
        return result
    finally:
        source.stop()
