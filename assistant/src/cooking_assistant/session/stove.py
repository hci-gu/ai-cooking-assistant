"""Notice when something changes on the hob, so Claude can look without polling.

Claude marks the stove area once per session (`set_stove_area`). From then on the session
samples that part of the frame a couple of times a (session) second and compares a short
median of it with a *reference*: the hob as it looked the last time we reported a change.
When enough of it has looked different for a few seconds, that's a `stove` event, which
wakes Claude's background `wait`, and the current view becomes the new reference.

This is plain pixel difference, no model: it can't tell onions from a hand, only that the
hob looks different from before. The median and the hold time ignore someone reaching
across; the cooldown keeps constant stirring and steam from waking Claude every few
seconds. Tuned on a real bolognese recording: it fired when the wok went on, when the
onions went in, when they were tipped out, mince in, tomatoes in, pasta pot on, combining,
about 13 times in 35 minutes.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass

import cv2
import numpy as np

from .images import Box, crop

#: Width the stove area is shrunk to before comparing (keeps it cheap and ignores noise).
SAMPLE_WIDTH = 96


@dataclass
class StoveChange:
    t: float  # session time the change was reported
    since_t: float  # session time of the reference it differs from
    change: float  # fraction of the stove area that differs (0-1)


class StoveWatcher:
    def __init__(
        self,
        box: Box,
        threshold: float = 0.2,
        hold_s: float = 3.0,
        cooldown_s: float = 30.0,
        window_s: float = 3.0,
        pixel_delta: int = 25,
    ) -> None:
        self.box = box
        #: fraction of the area that must differ from the reference
        self.threshold = threshold
        #: ...continuously for this long (session seconds)
        self.hold_s = hold_s
        #: at most one change per this many session seconds
        self.cooldown_s = cooldown_s
        #: median over this span of samples (drops a passing hand)
        self.window_s = window_s
        #: grey-level difference that counts a pixel as changed
        self.pixel_delta = pixel_delta
        self._recent: deque[tuple[float, np.ndarray]] = deque()
        self._ref: np.ndarray | None = None
        self._ref_t = 0.0
        self._above_since: float | None = None
        self._last_change_t = -1e9
        #: latest fraction-changed, for status/debugging
        self.last_change = 0.0

    def _prepare(self, image: np.ndarray) -> np.ndarray:
        area = crop(image, self.box)
        grey = cv2.cvtColor(area, cv2.COLOR_BGR2GRAY) if area.ndim == 3 else area
        h, w = grey.shape[:2]
        small = cv2.resize(
            grey, (SAMPLE_WIDTH, max(1, round(SAMPLE_WIDTH * h / w))), interpolation=cv2.INTER_AREA
        )
        return cv2.GaussianBlur(small, (5, 5), 0).astype(np.int16)

    def feed(self, t: float, image: np.ndarray) -> StoveChange | None:
        """Add the frame at session time `t`; returns a change when one is reported."""
        self._recent.append((t, self._prepare(image)))
        while self._recent and self._recent[0][0] < t - self.window_s:
            self._recent.popleft()
        current = np.median(np.stack([g for _, g in self._recent]), axis=0)
        if self._ref is None:
            self._ref, self._ref_t = current, t
            return None
        self.last_change = float((np.abs(current - self._ref) > self.pixel_delta).mean())
        if self.last_change <= self.threshold:
            self._above_since = None
            return None
        if self._above_since is None:
            self._above_since = t
        if t - self._above_since < self.hold_s or t - self._last_change_t < self.cooldown_s:
            return None
        change = StoveChange(t=t, since_t=self._ref_t, change=round(self.last_change, 2))
        self._ref, self._ref_t = current, t
        self._above_since = None
        self._last_change_t = t
        return change
