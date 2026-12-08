"""Render a fake overhead video of the paper kit being played through the debug recipe.

Uses the same zone pages and ingredient cards as the printables, composited onto a desk, one
scene after another. Run the assistant on it to test the whole pipeline (markers + YOLOE →
scene → reasoner) without a camera:

    assistant/.venv/bin/python debug-kit/simulate.py          # → assistant/recordings/sim-session.mp4
    cd assistant && uv run cooking-assistant serve --source recordings/sim-session.mp4 \\
        --recipe recipes/debug-zones.yaml --perceiver yoloe --reasoner kev
"""

from __future__ import annotations

import json
import random
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
import make_printables as mp  # noqa: E402

OUT = Path(__file__).parent.parent / "assistant" / "recordings" / "sim-session.mp4"
W, H, FPS = 1280, 720, 15
PX_PER_CM = 17.0  # the desk view is ~75 cm wide
SECONDS_PER_SCENE = 6

ZONE_X = {"prep": 40, "cook": 461, "done": 882}  # three A4 pages side by side
PAGE_Y = 15
PAGE_W, PAGE_H = round(21 * PX_PER_CM), round(29.7 * PX_PER_CM)

# The debug recipe played out: (caption, items per zone). There are two of every card;
# whatever isn't placed lies in the strip below the pages.
SESSION = [
    ("nothing placed", {}),
    ("1 carrot on board", {"prep": ["carrot"]}),
    ("roots on board", {"prep": ["carrot", "carrot", "red onion"]}),
    ("1 carrot in pan", {"prep": ["carrot", "red onion"], "cook": ["carrot"]}),
    ("roots in pan", {"cook": ["carrot", "carrot", "red onion"]}),
    ("greens on board", {"prep": ["broccoli", "green bell pepper"],
                         "cook": ["carrot", "carrot", "red onion"]}),
    ("all in pan", {"cook": ["carrot", "carrot", "red onion", "broccoli", "green bell pepper"]}),
    ("half plated", {"cook": ["broccoli", "green bell pepper"],
                     "done": ["carrot", "carrot", "red onion"]}),
    ("all plated", {"done": ["carrot", "carrot", "red onion", "broccoli", "green bell pepper"]}),
    ("finished", {"done": ["carrot", "carrot", "red onion", "broccoli", "green bell pepper",
                           "tomato", "lemon"]}),
]


def card_sprite(card, angle: float) -> np.ndarray:
    """A printed card at desk scale, slightly rotated, as BGRA."""
    img = cv2.cvtColor(np.asarray(card), cv2.COLOR_RGB2BGR)
    s = PX_PER_CM / mp.PX_PER_CM
    img = cv2.resize(img, (round(img.shape[1] * s), round(img.shape[0] * s)), interpolation=cv2.INTER_AREA)
    h, w = img.shape[:2]
    side = int(np.hypot(h, w)) + 2
    M = cv2.getRotationMatrix2D((w / 2, h / 2), angle, 1.0)
    M[:, 2] += [(side - w) / 2, (side - h) / 2]
    rgb = cv2.warpAffine(img, M, (side, side), flags=cv2.INTER_LINEAR)
    a = cv2.warpAffine(np.full((h, w), 255, np.uint8), M, (side, side), flags=cv2.INTER_LINEAR)
    return np.dstack([rgb, a])


def paste(canvas: np.ndarray, sprite: np.ndarray, x: int, y: int) -> None:
    h, w = sprite.shape[:2]
    x0, y0, x1, y1 = max(x, 0), max(y, 0), min(x + w, canvas.shape[1]), min(y + h, canvas.shape[0])
    if x0 >= x1 or y0 >= y1:
        return
    s = sprite[y0 - y:y1 - y, x0 - x:x1 - x]
    a = (s[..., 3:4].astype(np.float32) / 255)
    canvas[y0:y1, x0:x1] = (s[..., :3] * a + canvas[y0:y1, x0:x1] * (1 - a)).astype(np.uint8)


def main() -> None:
    sources = json.loads((mp.HERE / "sources.json").read_text())
    rng = random.Random(1)

    desk = np.full((H, W, 3), (150, 165, 175), np.uint8)  # grey-beige desk
    desk = cv2.add(desk, np.random.default_rng(0).integers(0, 12, (H, W, 3), dtype=np.uint8))
    for zone in sources["zones"]:  # the zone pages exactly as printed
        img, mask = mp.cutout(mp.IMAGES / f"{zone['id']}.jpg", zone["segment"])
        page = mp.zone_page({**zone, "subtitle": mp.SUBTITLES.get(zone["id"], "")}, img, mask)
        page = cv2.cvtColor(np.asarray(page), cv2.COLOR_RGB2BGR)
        page = cv2.resize(page, (PAGE_W, PAGE_H), interpolation=cv2.INTER_AREA)
        desk[PAGE_Y:PAGE_Y + PAGE_H, ZONE_X[zone["id"]]:ZONE_X[zone["id"]] + PAGE_W] = page

    cards = {}
    for ing in sources["ingredients"]:
        img, mask = mp.cutout(mp.IMAGES / f"{ing['id']}.jpg", ing["segment"])
        cards[ing["id"]] = mp.card(ing, img, mask)
    copies = {ing["id"]: ing.get("copies", 1) for ing in sources["ingredients"]}

    OUT.parent.mkdir(parents=True, exist_ok=True)
    writer = cv2.VideoWriter(str(OUT), cv2.VideoWriter_fourcc(*"mp4v"), FPS, (W, H))
    for caption, placed in SESSION:
        frame = desk.copy()
        used: dict[str, int] = {}
        for zone_id, items in placed.items():
            # Cards in two columns over the page (below the big label), a little askew.
            for i, item in enumerate(items):
                sp = card_sprite(cards[item], rng.uniform(-12, 12))
                cx = ZONE_X[zone_id] + PAGE_W // 4 * (1 + 2 * (i % 2)) + rng.randint(-8, 8)
                cy = PAGE_Y + 140 + (i // 2) * 95 + rng.randint(-6, 6)
                paste(frame, sp, cx - sp.shape[1] // 2, cy - sp.shape[0] // 2)
                used[item] = used.get(item, 0) + 1
        # Everything not placed lies in the strip below the pages.
        x, y = 20, PAGE_Y + PAGE_H + 8
        for item, n in copies.items():
            for _ in range(n - used.get(item, 0)):
                sp = card_sprite(cards[item], 0)
                bx, by, w, h = cv2.boundingRect((sp[..., 3] > 0).astype(np.uint8))
                sp = sp[by:by + h, bx:bx + w]
                if x + w > W:
                    x, y = 20, y + h + 8
                paste(frame, sp, x, y)
                x += w + 10
        cv2.putText(frame, caption, (W - 330, H - 15), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (40, 40, 40), 2)
        for _ in range(FPS * SECONDS_PER_SCENE):
            writer.write(frame)
        print(f"{caption}: {placed}")
    writer.release()
    print(f"wrote {OUT} ({len(SESSION) * SECONDS_PER_SCENE} s)")


if __name__ == "__main__":
    main()
