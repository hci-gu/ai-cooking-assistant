"""Scene state: which recipe items are in which zone, built from perception results.

Zones are polygons, located (in order of preference) by:
1. **manual**: drawn by the user in the visualizer and saved to a calibration file. Fixed
   until redrawn. This is the real-world path: "this burner", "this part of the counter".
2. **marker**: an ArUco marker on a printed zone page (see perception/markers.py).
3. **detection**: the zone's object detected by label (unreliable for printed objects).

An item is in a zone when the centre of its box is inside the zone's polygon (the smallest
one, if zones overlap: a burner inside a stove area).

A detection of an ingredient whose box holds two or more much smaller ingredients is a
group, not an item (the whole PREP sheet read as one big "tomato", a bowl labelled "tomato"), and
is ignored.

Raw detections flicker (an item missed for one frame, a hand covering the pan), so zone
positions are remembered, and item counts per zone are the median over the last few
analyses. The reasoners get this summary instead of raw boxes.
"""

from __future__ import annotations

import json
import logging
import statistics
import threading
import time
from collections import Counter, deque
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from .perception.markers import page_quad
from .recipes import Recipe

log = logging.getLogger(__name__)

Box = tuple[float, float, float, float]
Polygon = list[list[float]]  # [[x, y], ...]

#: Labels that say "someone is doing something" (not recipe items).
ACTIVITY_LABELS = {"hand"}

MANUAL = "manual"
MARKER = "marker"


def _box_polygon(b: Box) -> Polygon:
    return [[b[0], b[1]], [b[2], b[1]], [b[2], b[3]], [b[0], b[3]]]


def _bbox(poly: Polygon) -> Box:
    xs, ys = [p[0] for p in poly], [p[1] for p in poly]
    return (min(xs), min(ys), max(xs), max(ys))


def _inside(poly: Polygon, x: float, y: float) -> bool:
    return (
        cv2.pointPolygonTest(np.float32(poly).reshape(-1, 1, 2), (float(x), float(y)), False) >= 0
    )


def _area(poly: Polygon) -> float:
    return float(cv2.contourArea(np.float32(poly).reshape(-1, 1, 2)))


def _drop_groups(items: list[tuple[str, Box]]) -> list[tuple[str, Box]]:
    """Drop item boxes that are groups: they contain ≥ 2 other item boxes that are less than
    half their size (a sheet or bowl around items). Items merely close together, overlapping
    each other, are kept."""

    def area(b: Box) -> float:
        return max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])

    def holds(outer: Box, inner: Box) -> bool:
        ix = max(0.0, min(outer[2], inner[2]) - max(outer[0], inner[0]))
        iy = max(0.0, min(outer[3], inner[3]) - max(outer[1], inner[1]))
        return ix * iy >= 0.9 * area(inner) and area(inner) * 2 <= area(outer)

    return [
        (item, box)
        for i, (item, box) in enumerate(items)
        if sum(holds(box, b) for j, (_, b) in enumerate(items) if j != i) < 2
    ]


@dataclass
class SceneState:
    ts: float
    frame_id: int | None
    #: zone id → item name → count
    zones: dict[str, dict[str, int]]
    #: items seen but not in any zone
    elsewhere: dict[str, int]
    #: zone id → polygon in frame pixels (None = not located yet)
    zone_polygons: dict[str, Polygon | None]
    hands: int
    other: dict[str, int] = field(default_factory=dict)  # tools etc. not part of the recipe
    #: zone id → how it was located: "manual", "marker" or the detector label
    zone_sources: dict[str, str] = field(default_factory=dict)

    @property
    def zone_boxes(self) -> dict[str, Box | None]:
        return {z: _bbox(p) if p else None for z, p in self.zone_polygons.items()}

    def count(self, item: str, min_zone_rank: int, recipe: Recipe) -> int:
        """How many `item` are in a zone of at least this rank."""
        return sum(
            items.get(item, 0)
            for zone_id, items in self.zones.items()
            if recipe.zone_rank(zone_id) >= min_zone_rank
        )

    def signature(self) -> tuple:
        """Changes whenever the item layout changes (used to trigger reasoning early)."""
        return (
            tuple(sorted((z, tuple(sorted(i.items()))) for z, i in self.zones.items())),
            tuple(sorted(self.elsewhere.items())),
        )

    def as_dict(self) -> dict[str, Any]:
        return {
            "ts": self.ts,
            "frame_id": self.frame_id,
            "zones": self.zones,
            "elsewhere": self.elsewhere,
            "zone_polygons": self.zone_polygons,
            "zone_boxes": self.zone_boxes,
            "zone_sources": self.zone_sources,
            "hands": self.hands,
            "other": self.other,
        }

    def describe(self, recipe: Recipe) -> str:
        """Plain-text summary for a language model."""

        def fmt(items: dict[str, int]) -> str:
            return ", ".join(f"{n} × {k}" for k, n in sorted(items.items())) or "nothing"

        lines = []
        for z in recipe.zones:
            seen = "" if self.zone_polygons.get(z.id) else " (zone not located yet)"
            lines.append(
                f"- {z.name} ({z.description or ', '.join(z.detect) or z.name}){seen}: "
                f"{fmt(self.zones.get(z.id, {}))}"
            )
        lines.append(f"- Elsewhere on the table: {fmt(self.elsewhere)}")
        lines.append(f"- Hands visible: {self.hands}")
        return "\n".join(lines)


class SceneTracker:
    """Feed it perception results (`update`); read the smoothed `state`.

    Manual zones are kept in normalized image coordinates (0-1), so they survive a change of
    camera resolution, and saved to `calibration_file` if given.
    """

    def __init__(
        self, recipe: Recipe, window: int = 3, calibration_file: Path | None = None
    ) -> None:
        self.recipe = recipe
        self.window = window
        self.calibration_file = calibration_file
        self._lock = threading.Lock()
        self._zone_ids = [z.id for z in recipe.zones]
        self._auto_polys: dict[str, Polygon | None] = {z: None for z in self._zone_ids}
        self._auto_sources: dict[str, str] = {}
        self._manual: dict[str, Polygon] = {}  # normalized
        self._frame_size: tuple[int, int] | None = None
        # Per analysis: Counter of (zone id or None, item) → n
        self._history: deque[Counter] = deque(maxlen=window)
        self._hands: deque[int] = deque(maxlen=window)
        self._other: Counter = Counter()
        self._frame_id: int | None = None
        self._load_calibration()
        self.state = self._build()

    # -- manual zones ---------------------------------------------------------------------

    def manual_zones(self) -> dict[str, Polygon]:
        with self._lock:
            return {k: [list(p) for p in v] for k, v in self._manual.items()}

    def set_manual_zone(self, zone_id: str, polygon: Polygon) -> None:
        """`polygon`: ≥3 points in normalized coordinates (0-1)."""
        if zone_id not in self._zone_ids:
            raise KeyError(zone_id)
        if len(polygon) < 3 or not all(
            len(p) == 2 and 0 <= p[0] <= 1 and 0 <= p[1] <= 1 for p in polygon
        ):
            raise ValueError("polygon needs ≥ 3 points with coordinates between 0 and 1")
        with self._lock:
            self._manual[zone_id] = [[float(x), float(y)] for x, y in polygon]
            self._save_calibration()
            self.state = self._build()

    def clear_manual_zone(self, zone_id: str) -> None:
        if zone_id not in self._zone_ids:
            raise KeyError(zone_id)
        with self._lock:
            self._manual.pop(zone_id, None)
            self._save_calibration()
            self.state = self._build()

    # -- updates --------------------------------------------------------------------------

    def update(self, result: dict[str, Any]) -> SceneState:
        """`result` is a perception `detections` payload."""
        objects = result.get("objects", [])
        if result.get("width") and result.get("height"):
            self._frame_size = (int(result["width"]), int(result["height"]))

        # 1. Automatic zone locations. Markers win over detections. A zone ever located by
        # its marker keeps that location (a marker hidden under a hand shouldn't let a flaky
        # detection move the zone).
        markers = {m["id"]: m["corners"] for m in result.get("markers", [])}
        found: dict[str, tuple[float, Polygon, str]] = {}
        for z in self.recipe.zones:
            if z.marker and z.marker.id in markers:
                quad = page_quad(
                    markers[z.marker.id], z.marker.size_cm, z.marker.position_cm, z.marker.page_cm
                )
                found[z.id] = (2.0, quad, MARKER)
        for o in objects:
            zone = self.recipe.zone_for_label(o["label"])
            if (
                zone
                and self._auto_sources.get(zone.id) != MARKER
                and found.get(zone.id, (-1.0,))[0] < o["score"]
            ):
                found[zone.id] = (o["score"], _box_polygon(tuple(o["bbox"])), o["label"])

        with self._lock:
            for zone_id, (_, poly, source) in found.items():
                self._auto_polys[zone_id] = poly
                self._auto_sources[zone_id] = source
            polygons, _ = self._zone_polygons()
            # Smallest zone first: an item on a burner inside a "stove" zone is on the burner.
            order = sorted((z for z, p in polygons.items() if p), key=lambda z: _area(polygons[z]))

            # 2. Items: in the (smallest) zone that contains the centre of their box.
            counts: Counter = Counter()
            hands = 0
            other: Counter = Counter()
            items: list[tuple[str, Box]] = []
            for o in objects:
                label = o["label"]
                if self.recipe.zone_for_label(label):
                    continue
                item = self.recipe.canonical_item(label)
                if item is not None:
                    items.append((item, tuple(o["bbox"])))
                elif label in ACTIVITY_LABELS:
                    hands += 1
                else:
                    other[label] += 1
            for item, box in _drop_groups(items):
                cx, cy = (box[0] + box[2]) / 2, (box[1] + box[3]) / 2
                zone_id = next((z for z in order if _inside(polygons[z], cx, cy)), None)
                counts[(zone_id, item)] += 1
            self._history.append(counts)
            self._hands.append(hands)
            self._other = other
            self._frame_id = result.get("frame_id")
            self.state = self._build()
            return self.state

    # -- internals (call with the lock held) ----------------------------------------------

    def _zone_polygons(self) -> tuple[dict[str, Polygon | None], dict[str, str]]:
        polygons: dict[str, Polygon | None] = dict(self._auto_polys)
        sources = dict(self._auto_sources)
        for zone_id, norm in self._manual.items():
            if self._frame_size is None:
                continue  # can't place it until we know the frame size
            w, h = self._frame_size
            polygons[zone_id] = [[round(x * w, 1), round(y * h, 1)] for x, y in norm]
            sources[zone_id] = MANUAL
        return polygons, sources

    def _build(self) -> SceneState:
        keys = set().union(*self._history) if self._history else set()
        zones: dict[str, dict[str, int]] = {z: {} for z in self._zone_ids}
        elsewhere: dict[str, int] = {}
        for zone_id, item in keys:
            # Median over the window (missing = 0): one-frame glitches don't count.
            n = round(statistics.median(h.get((zone_id, item), 0) for h in self._history))
            if n <= 0:
                continue
            (zones[zone_id] if zone_id else elsewhere)[item] = n
        hands = round(statistics.median(self._hands)) if self._hands else 0
        polygons, sources = self._zone_polygons()
        return SceneState(
            ts=time.time(),
            frame_id=self._frame_id,
            zones=zones,
            elsewhere=elsewhere,
            zone_polygons=polygons,
            zone_sources=sources,
            hands=hands,
            other=dict(self._other),
        )

    def _load_calibration(self) -> None:
        if not self.calibration_file or not self.calibration_file.exists():
            return
        try:
            data = json.loads(self.calibration_file.read_text())
            self._manual = {
                z: p
                for z, p in data.get("zones", {}).items()
                if z in self._zone_ids and len(p) >= 3
            }
            log.info("loaded %d drawn zone(s) from %s", len(self._manual), self.calibration_file)
        except (OSError, ValueError) as e:
            log.warning("ignoring unreadable zone calibration %s: %s", self.calibration_file, e)

    def _save_calibration(self) -> None:
        if not self.calibration_file:
            return
        self.calibration_file.parent.mkdir(parents=True, exist_ok=True)
        data = {
            "recipe": self.recipe.title,
            "coordinates": "normalized (0-1) image coordinates, origin top-left",
            "zones": self._manual,
        }
        tmp = self.calibration_file.with_suffix(".tmp")
        tmp.write_text(json.dumps(data, indent=2))
        tmp.replace(self.calibration_file)
