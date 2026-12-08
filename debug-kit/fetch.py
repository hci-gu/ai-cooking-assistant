"""Download the debug-kit images from Wikimedia Commons, with author/license metadata.

    python debug-kit/fetch.py        → debug-kit/images/<id>.jpg + debug-kit/images/credits.json

Polite to Commons: one metadata request, then one download every couple of seconds.
"""

from __future__ import annotations

import html
import json
import re
import time
import urllib.parse
import urllib.request
from pathlib import Path

HERE = Path(__file__).parent
OUT = HERE / "images"
API = "https://commons.wikimedia.org/w/api.php"
UA = {"User-Agent": "cooking-assistant-debug-kit/0.1 (personal research project)"}
#: Download width. Enough for ~300 dpi at the sizes we print (zones: ~19 cm wide).
WIDTH = 2400
#: Licenses fine for printing a personal debug kit (attribution goes on the credits page).
ALLOWED = re.compile(r"^(CC0|Public domain|CC BY(-SA)? [0-9.]+)$", re.IGNORECASE)


def _get(url: str) -> bytes:
    for attempt in range(4):
        try:
            return urllib.request.urlopen(urllib.request.Request(url, headers=UA), timeout=60).read()
        except urllib.error.HTTPError as e:
            if e.code != 429 or attempt == 3:
                raise
            time.sleep(10 * (attempt + 1))  # rate limited: back off
    raise RuntimeError("unreachable")


def _text(value: str) -> str:
    return html.unescape(re.sub(r"<[^>]+>", "", value or "")).strip()


def main() -> None:
    sources = json.loads((HERE / "sources.json").read_text())
    items = sources["zones"] + sources["ingredients"]
    params = {
        "action": "query",
        "format": "json",
        "titles": "|".join(i["title"] for i in items),
        "prop": "imageinfo",
        "iiprop": "url|size|extmetadata",
        "iiurlwidth": str(WIDTH),
    }
    pages = json.loads(_get(f"{API}?{urllib.parse.urlencode(params)}"))["query"]["pages"]
    info = {p["title"]: p["imageinfo"][0] for p in pages.values() if "imageinfo" in p}

    OUT.mkdir(exist_ok=True)
    credits = []
    for item in items:
        ii = info.get(item["title"])
        if ii is None:
            raise SystemExit(f"not found on Commons: {item['title']}")
        md = ii.get("extmetadata", {})
        license_name = _text(md.get("LicenseShortName", {}).get("value", ""))
        if not ALLOWED.match(license_name):
            raise SystemExit(f"{item['title']}: license {license_name!r} not in the allowed list")
        dest = OUT / f"{item['id']}.jpg"
        if not dest.exists():
            url = ii.get("thumburl") or ii["url"]  # thumburl is only given when original > WIDTH
            dest.write_bytes(_get(url))
            print(f"downloaded {dest.name} ({dest.stat().st_size // 1024} KB)")
            time.sleep(2)
        credits.append({
            "id": item["id"],
            "title": item["title"].removeprefix("File:"),
            "author": _text(md.get("Artist", {}).get("value", "")) or "unknown",
            "license": license_name,
            "license_url": md.get("LicenseUrl", {}).get("value", ""),
            "source": ii["descriptionurl"],
        })
    (OUT / "credits.json").write_text(json.dumps(credits, indent=2, ensure_ascii=False))
    print(f"{len(credits)} images + credits.json in {OUT}")


if __name__ == "__main__":
    main()
