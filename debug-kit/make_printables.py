"""Build the printable debug kit: zone pages and ingredient cards (+ CREDITS.md).

    python debug-kit/fetch.py              # once: download images
    python debug-kit/make_printables.py    # → debug-kit/out/debug-kit.pdf (+ PNG previews)

Use the assistant's venv (needs opencv, numpy, Pillow):
    assistant/.venv/bin/python debug-kit/make_printables.py

Print at 100% / "actual size" on A4. Each ingredient card carries an ArUco marker the
assistant identifies it by (the object detector misreads printed pictures).
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

# ArUco markers come from the assistant package, so the printed ids always match what it detects.
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "assistant" / "src"))
from cooking_assistant.perception.markers import marker_image  # noqa: E402

HERE = Path(__file__).parent
IMAGES = HERE / "images"
OUT = HERE / "out"

DPI = 300
PX_PER_CM = DPI / 2.54
A4 = (round(21.0 * PX_PER_CM), round(29.7 * PX_PER_CM))  # 2480 x 3508 portrait
MARGIN = round(1.0 * PX_PER_CM)
#: Zone marker: size and top-left position on the page. Must match ZoneMarker defaults in
#: assistant/src/cooking_assistant/recipes.py.
MARKER_CM = 4.0
MARKER_POS_CM = (1.0, 1.0)
#: Ingredient cards: size, and the marker on them. 3.5 cm markers were found 45/45 times
#: (rotated, blurred, JPEG) at the debug camera's ~12.7 px/cm, and at 10 px/cm; 2.5 cm
#: started to fail.
#: Cards rendered into a live camera frame with this 0.4 cm white border: 48/48 found.
CARD_CM = (9.0, 4.3)
CARD_MARKER_CM = 3.5
CARD_PAD_CM = 0.4
CARD_GRID = (2, 6)  # columns × rows per A4 page: the 12 cards fit on one sheet


def cm(v: float) -> int:
    return round(v * PX_PER_CM)


def font(size_pt: float, bold: bool = False) -> ImageFont.FreeTypeFont:
    px = round(size_pt / 72 * DPI)
    for path, index in [
        ("/System/Library/Fonts/Helvetica.ttc", 1 if bold else 0),
        ("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf" if bold
         else "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", 0),
    ]:
        try:
            return ImageFont.truetype(path, px, index=index)
        except OSError:
            continue
    return ImageFont.load_default(px)


# -- segmentation ---------------------------------------------------------------------------


def _clean(mask: np.ndarray, keep_fraction: float) -> np.ndarray:
    """Close gaps, fill holes, drop small specks (keeps parts ≥ keep_fraction of the largest)."""
    h, w = mask.shape
    k = max(3, round(min(h, w) * 0.015)) | 1
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k)))
    n, labels, stats, _ = cv2.connectedComponentsWithStats(mask, 8)
    if n <= 1:
        raise ValueError("nothing segmented")
    areas = stats[1:, cv2.CC_STAT_AREA]
    keep = [i + 1 for i, a in enumerate(areas) if a >= keep_fraction * areas.max()]
    mask = np.isin(labels, keep).astype(np.uint8) * 255
    # Fill holes: flood the background from the border; anything not reached is inside.
    flood = cv2.copyMakeBorder(mask, 1, 1, 1, 1, cv2.BORDER_CONSTANT, value=0)
    cv2.floodFill(flood, None, (0, 0), 255)
    return mask | cv2.bitwise_not(flood[1:-1, 1:-1])


def mask_colourful(img: np.ndarray, min_sat: int = 45) -> np.ndarray:
    """Saturated object on a plain light background (ingredient photos).

    Requires both a colour difference from the background and saturation ≥ min_sat, which
    drops grey shadows; raise min_sat for warm-tinted shadows (lemon, carrot).
    """
    border = np.concatenate([img[:10].reshape(-1, 3), img[-10:].reshape(-1, 3),
                             img[:, :10].reshape(-1, 3), img[:, -10:].reshape(-1, 3)])
    lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB).astype(np.float32)
    bg = cv2.cvtColor(np.median(border, axis=0).astype(np.uint8)[None, None], cv2.COLOR_BGR2LAB)
    dist = np.linalg.norm(lab - bg.astype(np.float32)[0, 0], axis=2)
    sat = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)[..., 1]
    return ((dist > 30) & (sat >= min_sat)).astype(np.uint8) * 255


def mask_low_saturation(img: np.ndarray, max_sat: int = 60) -> np.ndarray:
    """Grey/white object (pan, plate) on a strongly coloured background (wood, pink)."""
    sat = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)[..., 1]
    return (sat < max_sat).astype(np.uint8) * 255


def mask_grabcut(img: np.ndarray) -> np.ndarray:
    """Object on a textured background: GrabCut from a slightly inset rectangle."""
    h, w = img.shape[:2]
    inset = round(min(h, w) * 0.02)
    mask = np.zeros((h, w), np.uint8)
    bgd, fgd = np.zeros((1, 65), np.float64), np.zeros((1, 65), np.float64)
    cv2.grabCut(img, mask, (inset, inset, w - 2 * inset, h - 2 * inset), bgd, fgd, 6,
                cv2.GC_INIT_WITH_RECT)
    return np.isin(mask, [cv2.GC_FGD, cv2.GC_PR_FGD]).astype(np.uint8) * 255


def cutout(path: Path, spec: dict) -> tuple[np.ndarray, np.ndarray]:
    """Cut the object out of a photo. Returns (BGR crop, mask crop) at full resolution.

    spec (from sources.json): {"methods": [...], "min_sat", "max_sat", "keep"}. Each method
    gives a mask; they are intersected, so methods that fail differently cancel out (e.g.
    GrabCut leaks into wood on one side, the saturation mask on the other).
    """
    img = cv2.imread(str(path))
    if img is None:
        raise OSError(f"cannot read {path}")
    h, w = img.shape[:2]
    scale = 900 / max(h, w)  # segment small (fast), then upscale the mask
    small = cv2.resize(img, (round(w * scale), round(h * scale)), interpolation=cv2.INTER_AREA)
    m = np.full(small.shape[:2], 255, np.uint8)
    for method in spec["methods"]:
        if method == "colourful":
            m &= mask_colourful(small, spec.get("min_sat", 45))
        elif method == "low_saturation":
            m &= mask_low_saturation(small, spec.get("max_sat", 60))
        elif method == "grabcut":
            m &= mask_grabcut(small)
        else:
            raise ValueError(f"unknown segment method {method!r}")
    m = _clean(m, spec.get("keep", 0.5))
    m = cv2.resize(m, (w, h), interpolation=cv2.INTER_LINEAR)
    m = cv2.GaussianBlur(m, (0, 0), 2.0)
    m = (m > 127).astype(np.uint8) * 255
    x, y, bw, bh = cv2.boundingRect(m)
    return img[y:y + bh, x:x + bw], m[y:y + bh, x:x + bw]


# -- rendering ------------------------------------------------------------------------------


def render_piece(img: np.ndarray, mask: np.ndarray, longest_px: int) -> Image.Image:
    """Object on white, scaled so its longest side is `longest_px`."""
    h, w = mask.shape
    s = longest_px / max(h, w)
    size = (max(1, round(w * s)), max(1, round(h * s)))
    img = cv2.resize(img, size, interpolation=cv2.INTER_AREA)
    mask = cv2.resize(mask, size, interpolation=cv2.INTER_LINEAR)
    alpha = (mask.astype(np.float32) / 255)[..., None]
    out = (img * alpha + 255 * (1 - alpha)).astype(np.uint8)  # object on white paper
    return Image.fromarray(cv2.cvtColor(out, cv2.COLOR_BGR2RGB))


def zone_page(zone: dict, img: np.ndarray, mask: np.ndarray) -> Image.Image:
    page = Image.new("RGB", A4, "white")
    d = ImageDraw.Draw(page)
    if zone.get("marker") is not None:
        # The assistant finds the zone (this whole page) from this marker. Keep it uncovered.
        m = Image.fromarray(marker_image(zone["marker"], cm(MARKER_CM))).convert("RGB")
        page.paste(m, (cm(MARKER_POS_CM[0]), cm(MARKER_POS_CM[1])))
        d.text((cm(MARKER_POS_CM[0]), cm(MARKER_POS_CM[1] + MARKER_CM) + 15),
               f"marker {zone['marker']}: keep visible", fill=(150, 150, 150), font=font(7))
    d.text((A4[0] // 2, MARGIN), zone["label"], fill="black", font=font(72, bold=True), anchor="mt")
    d.text((A4[0] // 2, MARGIN + cm(3.0)), zone["subtitle"], fill=(90, 90, 90), font=font(13),
           anchor="mt")

    if mask.shape[1] > mask.shape[0]:  # use the portrait page: rotate landscape objects
        img, mask = np.rot90(img).copy(), np.rot90(mask).copy()
    top = MARGIN + cm(4.5)
    box = (A4[0] - 2 * MARGIN, A4[1] - top - MARGIN)
    h, w = mask.shape
    longest = round(max(h, w) * min(box[0] / w, box[1] / h))
    piece = render_piece(img, mask, longest)
    page.paste(piece, ((A4[0] - piece.width) // 2, top + (box[1] - piece.height) // 2))
    return page


def card(ing: dict, img: np.ndarray, mask: np.ndarray) -> Image.Image:
    """One ingredient card: marker on the left, picture and name on the right."""
    w, h = cm(CARD_CM[0]), cm(CARD_CM[1])
    pad, side = cm(CARD_PAD_CM), cm(CARD_MARKER_CM)
    c = Image.new("RGB", (w, h), "white")
    d = ImageDraw.Draw(c)
    # The marker needs a white border around it (the card margin): keep it uncovered.
    m = Image.fromarray(marker_image(ing["marker"], side)).convert("RGB")
    c.paste(m, (pad, (h - side) // 2))

    text_h = cm(0.95)
    box_x, box_w = 2 * pad + side, w - 3 * pad - side
    box_h = h - 2 * pad - text_h
    mh, mw = mask.shape
    longest = round(max(mh, mw) * min(box_w / mw, box_h / mh))
    piece = render_piece(img, mask, longest)
    c.paste(piece, (box_x + (box_w - piece.width) // 2, pad + (box_h - piece.height) // 2))
    cx = box_x + box_w // 2
    d.text((cx, h - pad - text_h + cm(0.15)), ing["id"], fill="black", font=font(12, bold=True),
           anchor="mt")
    d.text((cx, h - pad), f"marker {ing['marker']}", fill=(150, 150, 150), font=font(7),
           anchor="mb")
    return c


def card_pages(cards: list[Image.Image]) -> list[Image.Image]:
    """Cards in a grid, edge to edge, so one cut separates two cards."""
    cols, rows = CARD_GRID
    w, h = cm(CARD_CM[0]), cm(CARD_CM[1])
    x0 = (A4[0] - cols * w) // 2
    y0 = MARGIN + cm(1.8)
    pages = []
    for start in range(0, len(cards), cols * rows):
        page = Image.new("RGB", A4, "white")
        d = ImageDraw.Draw(page)
        d.text((x0, MARGIN), "Cooking assistant debug kit: ingredient cards", fill="black",
               font=font(16, bold=True))
        d.text((x0, MARGIN + cm(0.8)),
               "Print at 100% (actual size). Cut along the grey lines. Keep the black "
               "markers uncovered and flat.", fill=(90, 90, 90), font=font(10))
        for i, c in enumerate(cards[start:start + cols * rows]):
            x, y = x0 + (i % cols) * w, y0 + (i // cols) * h
            page.paste(c, (x, y))
            d.rectangle([x, y, x + w, y + h], outline=(150, 150, 150), width=3)
        pages.append(page)
    return pages


def write_credits(credits: list[dict], path: Path) -> None:
    """Attribution for the images (CC BY / BY-SA require it), as Markdown instead of a page."""
    lines = [
        "# Image credits",
        "",
        "All images are from Wikimedia Commons. They were cropped, cut out from their",
        "backgrounds and resized for the printable debug kit.",
        "",
        "| Used as | Image | Author | License |",
        "| --- | --- | --- | --- |",
    ]
    for c in credits:
        lines.append(f"| {c['id']} | [{c['title']}]({c['source']}) | {c['author']} | "
                     f"[{c['license']}]({c['license_url']}) |")
    path.write_text("\n".join(lines) + "\n")


SUBTITLES = {
    "prep": "Ingredients wait here before cooking",
    "cook": "Ingredients go here while cooking",
    "done": "Finished ingredients end up here",
}


def main() -> None:
    sources = json.loads((HERE / "sources.json").read_text())
    credits = json.loads((IMAGES / "credits.json").read_text())
    OUT.mkdir(exist_ok=True)

    pages: list[Image.Image] = []
    for zone in sources["zones"]:
        zone = {**zone, "subtitle": SUBTITLES.get(zone["id"], "")}
        img, mask = cutout(IMAGES / f"{zone['id']}.jpg", zone["segment"])
        pages.append(zone_page(zone, img, mask))
        print(f"zone {zone['id']}: {mask.shape[1]}x{mask.shape[0]} px cut-out")

    cards = []
    for ing in sources["ingredients"]:
        img, mask = cutout(IMAGES / f"{ing['id']}.jpg", ing["segment"])
        cards += [card(ing, img, mask)] * ing.get("copies", 1)
        print(f"ingredient {ing['id']}: marker {ing['marker']} × {ing.get('copies', 1)} cards")
    n_zones = len(pages)
    pages += card_pages(cards)
    write_credits(credits, HERE / "CREDITS.md")

    def save(path: Path, subset: list[Image.Image]) -> None:
        subset[0].save(path, save_all=True, append_images=subset[1:], resolution=DPI)

    save(OUT / "debug-kit.pdf", pages)
    save(OUT / "zone-pages.pdf", pages[:n_zones])  # just the zone pages, for reprinting
    save(OUT / "ingredient-cards.pdf", pages[n_zones:])  # just the cards
    for old in OUT.glob("page-*.png"):
        old.unlink()
    for i, p in enumerate(pages, 1):
        preview = p.copy()
        preview.thumbnail((620, 877))
        preview.save(OUT / f"page-{i}.png")
    print(f"wrote {OUT / 'debug-kit.pdf'} ({len(pages)} pages), zone-pages.pdf, "
          "ingredient-cards.pdf")


if __name__ == "__main__":
    main()
