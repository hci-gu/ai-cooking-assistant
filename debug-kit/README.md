# debug-kit

A paper version of cooking: print zone pages and ingredient cards, move them around under the
camera, and test the pipeline after detection (zones → scene → step tracking) with a recipe
whose right answer is known at every moment (`assistant/recipes/debug-zones.yaml`).

```bash
assistant/.venv/bin/python debug-kit/fetch.py            # once: images from Wikimedia Commons
assistant/.venv/bin/python debug-kit/make_printables.py  # → out/debug-kit.pdf (+ zone-pages, ingredient-cards)
assistant/.venv/bin/python debug-kit/simulate.py         # → assistant/recordings/sim-session.mp4
```

## Printing and setup

1. Print `out/debug-kit.pdf` at **100% / actual size**. Pages 1–3 are the zones, page 4 the
   12 ingredient cards. `out/zone-pages.pdf` and `out/ingredient-cards.pdf` are each part on
   its own, for reprinting.
2. Cut the cards apart along the grey lines. Keep each card's black marker uncovered and flat.
3. Lay the zone pages side by side, **PREP · COOK · DONE**, under the camera, looking straight
   down. Then either draw the zones in the visualizer (**✎ zones** → drag a rectangle over each
   page; saved, so only once per camera position), or keep the black square in each page's
   corner visible: it's an ArUco marker the assistant locates the page from.
   Drawn zones win over markers.
4. Put all cards off the pages, then play the recipe in `debug-zones.yaml`.

## Why markers

The object detector can't reliably read *printed* pictures. Across YOLOE-26 s/m/l the
printed pan never scored above 0.12. The cut-out carrots came out as "spoon", or as nothing
(< 0.2 as "carrot"). Prompting "paper cutout of a carrot" got them to 0.5–0.7, but carrots
still flipped to "red onion". Tuning prompts for paper teaches nothing about real food.

So the kit identifies everything by ArUco marker: found in ~1 ms at any angle, and never
confused. Zone pages carry a 4 cm marker (its corners give the page outline); ingredient
cards a 3.5 cm one, one id per ingredient (see `sources.json`, matched by `marker:` in the
recipe). 3.5 cm markers were found 48/48 times rendered into a real camera frame, rotated
and blurred. Ingredients with a marker are left out of the detector's vocabulary, so the
picture on a card is never counted twice.

This makes the kit a test of everything *after* detection. Test detection itself with real
food.

## Files

| | |
| --- | --- |
| `sources.json` | Which Commons image is used for what, real-world size, how to cut it out, zone marker ids |
| `fetch.py` | Downloads the images + license/author metadata (`images/`, git-ignored) |
| `make_printables.py` | Cuts the objects out of their photos, lays out zone pages and marker cards (`out/`, git-ignored), writes `CREDITS.md` |
| `simulate.py` | Renders the cards being played through the recipe as a video, for testing without a camera |
| `CREDITS.md` | Image attributions (CC BY / BY-SA) |
