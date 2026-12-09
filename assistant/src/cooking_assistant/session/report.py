"""`cooking-assistant report <session folder>`: one HTML page to look back on a session.

A single timeline merging:
  - the session journal: what Claude looked at (the exact image), said and why, timers,
    notes, working-memory versions, what the cook said, when Claude was woken;
  - a thumbnail of the room at each of those moments (from the session video, or the
    replayed recording);
  - optionally Claude Code's own transcript (its written replies, reasoning if recorded,
    and tool calls), matched by wall-clock time. Auto-detected from ~/.claude/projects.

Writes <session>/report.html (+ report_frames/); images are referenced relatively, so keep
the folder together.
"""

from __future__ import annotations

import html
import json
import logging
from datetime import datetime
from pathlib import Path

import cv2

from .core import fmt_t

log = logging.getLogger(__name__)

#: Journal kinds worth a room thumbnail.
KEY_KINDS = {
    "say",
    "heard",
    "timer",
    "set_timer",
    "note",
    "state",
    "wake",
    "cancel_timer",
    "stove",
    "set_stove",
}
#: Routine kinds shown as a single muted line.
QUIET_KINDS = {"check-in", "get_state", "get_notes", "session_status"}
ICONS = {
    "get_frame": "👁",
    "get_frames": "🎞",
    "say": "🔊",
    "heard": "🗣",
    "timer": "⏰",
    "set_timer": "⏲",
    "cancel_timer": "✕",
    "stove": "🔥",
    "set_stove": "▭",
    "note": "📝",
    "state": "🧠",
    "wake": "⚡",
    "check-in": "·",
    "event": "■",
    "claude": "💬",
    "thinking": "💭",
    "tool": "🔧",
    "user": "⌨",
}


def write_report(session_dir: Path, claude_transcript: str | None = None) -> Path:
    session_dir = Path(session_dir)
    meta = _read_json(session_dir / "session.json")
    journal = (
        [json.loads(x) for x in (session_dir / "journal.jsonl").read_text().splitlines() if x]
        if (session_dir / "journal.jsonl").exists()
        else []
    )
    if not journal:
        raise SystemExit(f"{session_dir} has no journal.jsonl entries")

    frames = _FrameSource(session_dir, meta)
    out_frames = session_dir / "report_frames"
    out_frames.mkdir(exist_ok=True)

    rows: list[dict] = []
    for e in journal:
        row = {"wall": e["wall"], "t": e["t"], "kind": e["kind"], "entry": e}
        if e["kind"] in KEY_KINDS:
            row["room"] = frames.thumbnail(e["t"], out_frames / f"{e['id']:04d}.jpg")
        rows.append(row)

    start, end = journal[0]["wall"], journal[-1]["wall"]
    transcript = _find_transcript(session_dir, start, end, claude_transcript)
    if transcript:
        for item in _transcript_items(transcript, start - 60, end + 60):
            item["t"] = item["wall"] - (start - journal[0]["t"])  # session time, roughly
            rows.append(item)
    rows.sort(key=lambda r: (r["wall"], r.get("entry", {}).get("id", 0)))

    out = session_dir / "report.html"
    out.write_text(_render(session_dir, meta, journal, rows, transcript))
    return out


# -- sources -------------------------------------------------------------------------------


def _read_json(path: Path) -> dict:
    try:
        return json.loads(path.read_text())
    except (OSError, ValueError):
        return {}


class _FrameSource:
    """Room thumbnails at session time t: the live video, the replayed file, or frames/."""

    def __init__(self, session_dir: Path, meta: dict) -> None:
        self.cap = None
        self.frames: list[tuple[float, Path]] = []
        candidates = [session_dir / "video.mp4"]
        if meta.get("mode") == "replay" and meta.get("source"):
            src = Path(meta["source"])
            candidates += [src, session_dir.parent.parent / src, session_dir.parent / src]
        for c in candidates:
            if c.is_file():
                cap = cv2.VideoCapture(str(c))
                if cap.isOpened():
                    self.cap, self.fps = cap, cap.get(cv2.CAP_PROP_FPS) or 15.0
                    break
        if self.cap is None and (session_dir / "frames").is_dir():
            self.frames = sorted((float(p.stem), p) for p in (session_dir / "frames").glob("*.jpg"))

    @property
    def available(self) -> bool:
        return self.cap is not None or bool(self.frames)

    def read(self, t: float):
        """The room at session time t (BGR image), or None."""
        if self.cap is not None:
            self.cap.set(cv2.CAP_PROP_POS_FRAMES, int(round(t * self.fps)))
            ok, img = self.cap.read()
            return img if ok else None
        if self.frames:
            _, path = min(self.frames, key=lambda f: abs(f[0] - t))
            return cv2.imread(str(path))
        return None

    def thumbnail(self, t: float, out: Path) -> str | None:
        img = self.read(t)
        if img is None:
            return None
        h, w = img.shape[:2]
        img = cv2.resize(img, (360, round(h * 360 / w)), interpolation=cv2.INTER_AREA)
        cv2.imwrite(str(out), img, [cv2.IMWRITE_JPEG_QUALITY, 70])
        return f"{out.parent.name}/{out.name}"


def _find_transcript(session_dir: Path, start: float, end: float, given: str | None):
    if given:
        return Path(given)
    # Claude Code keeps transcripts in ~/.claude/projects/<repo path with / → ->/<id>.jsonl
    repo = next(
        (p for p in [session_dir, *session_dir.resolve().parents] if (p / ".mcp.json").exists()),
        None,
    )
    if repo is None:
        return None
    project = Path.home() / ".claude" / "projects" / str(repo.resolve()).replace("/", "-")
    best, best_overlap = None, 0
    for path in project.glob("*.jsonl") if project.is_dir() else []:
        if path.stat().st_mtime < start:
            continue
        overlap = sum(1 for item in _transcript_items(path, start, end))
        if overlap > best_overlap:
            best, best_overlap = path, overlap
    return best


def _transcript_items(path: Path, start: float, end: float):
    for line in path.read_text(errors="replace").splitlines():
        try:
            rec = json.loads(line)
            wall = datetime.fromisoformat(rec["timestamp"].replace("Z", "+00:00")).timestamp()
        except (ValueError, KeyError, TypeError):
            continue
        if not start <= wall <= end:
            continue
        content = (rec.get("message") or {}).get("content")
        if rec.get("type") == "assistant" and isinstance(content, list):
            for block in content:
                kind = block.get("type")
                if kind == "text" and block.get("text", "").strip():
                    yield {"wall": wall, "kind": "claude", "text": block["text"].strip()}
                elif kind == "thinking" and block.get("thinking", "").strip():
                    yield {"wall": wall, "kind": "thinking", "text": block["thinking"].strip()}
                elif kind == "tool_use":
                    name = block.get("name", "").replace("mcp__cookcam__", "")
                    args = json.dumps(block.get("input", {}), ensure_ascii=False)
                    yield {"wall": wall, "kind": "tool", "text": f"{name} {args[:300]}"}
        elif rec.get("type") == "user":
            texts = (
                [content]
                if isinstance(content, str)
                else [b.get("text", "") for b in content or [] if b.get("type") == "text"]
            )
            for text in texts:
                text = text.strip()
                if text and not text.startswith("<"):  # skip harness/system messages
                    yield {"wall": wall, "kind": "user", "text": text}


# -- rendering -----------------------------------------------------------------------------


def _render(session_dir: Path, meta: dict, journal: list, rows: list, transcript) -> str:
    def esc(s) -> str:
        return html.escape(str(s))

    counts = {
        k: sum(1 for e in journal if e["kind"] == k)
        for k in ("get_frame", "get_frames", "say", "heard", "set_timer", "timer", "state", "wake")
    }
    duration = journal[-1]["t"] - journal[0]["t"]
    started = datetime.fromtimestamp(journal[0]["wall"]).strftime("%Y-%m-%d %H:%M")
    state_now = (
        (session_dir / "state.md").read_text() if (session_dir / "state.md").exists() else ""
    )

    parts = []
    for r in rows:
        kind = r["kind"]
        e = r.get("entry")
        clock = datetime.fromtimestamp(r["wall"]).strftime("%H:%M:%S")
        icon = ICONS.get(kind, "•")
        if e is None:  # from the Claude Code transcript
            text = esc(r["text"])
            if len(r["text"]) > 400:
                text = f"<details><summary>{esc(r['text'][:200])}…</summary>{text}</details>"
            parts.append(
                f'<div class="row cc {kind}"><div class="when">{clock}</div>'
                f'<div class="icon">{icon}</div><div class="body"><div class="text">{text}'
                f"</div></div></div>"
            )
            continue
        cls = "quiet" if kind in QUIET_KINDS else ""
        body = [f'<div class="text">{esc(e["text"])}</div>']
        if e.get("reason"):
            body.append(f'<div class="reason">why: {esc(e["reason"])}</div>')
        if e.get("reminder"):
            body.append(f'<div class="reason">reminder: {esc(e["reminder"])}</div>')
        if e.get("mode"):
            body.append(f'<div class="reason">({esc(e["mode"])})</div>')
        if kind == "state" and e.get("file") and (session_dir / e["file"]).exists():
            md = (session_dir / e["file"]).read_text()
            body.append(
                f"<details><summary>working memory v{e.get('version')}</summary>"
                f"<pre>{esc(md)}</pre></details>"
            )
        pics = []
        if e.get("image"):
            pics.append(
                f'<figure><a href="{esc(e["image"])}"><img src="{esc(e["image"])}"></a>'
                "<figcaption>what Claude saw</figcaption></figure>"
            )
        if r.get("room"):
            pics.append(
                f'<figure><img src="{esc(r["room"])}"><figcaption>the room at'
                f" {esc(e['at'])}</figcaption></figure>"
            )
        if pics:
            body.append(f'<div class="pics">{"".join(pics)}</div>')
        parts.append(
            f'<div class="row {kind} {cls}"><div class="when">{esc(e["at"])}<br>'
            f'<span>{clock}</span></div><div class="icon">{icon}</div>'
            f'<div class="body">{"".join(body)}</div></div>'
        )

    source = esc(meta.get("source", "?"))
    cc = f"merged from <code>{esc(transcript)}</code>" if transcript else "not found"
    return f"""<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8"><title>Cooking session {esc(session_dir.name)}</title>
<style>
  body {{ margin: 0; background: #15171a; color: #e6e6e3;
         font: 14px/1.5 -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif; }}
  header {{ padding: 20px 28px; border-bottom: 1px solid #2c3036; }}
  h1 {{ font-size: 20px; margin: 0 0 6px; }}
  .meta {{ color: #8b9096; }} .meta b {{ color: #e6e6e3; font-weight: 500; }}
  main {{ display: grid; grid-template-columns: minmax(0, 1fr) 360px; }}
  #timeline {{ padding: 8px 28px 60px; }}
  aside {{ border-left: 1px solid #2c3036; padding: 16px 20px; position: sticky; top: 0;
          height: 100vh; overflow: auto; background: #1b1e22; }}
  aside h2 {{ font-size: 12px; text-transform: uppercase; letter-spacing: .06em; color: #8b9096; }}
  pre {{ white-space: pre-wrap; font: 12.5px/1.5 ui-monospace, Menlo, monospace; color: #d6d6d0;
         background: #111316; padding: 10px; border-radius: 6px; }}
  .row {{ display: grid; grid-template-columns: 74px 26px minmax(0, 1fr); gap: 8px;
          padding: 10px 0; border-top: 1px solid #24282d; }}
  .when {{ font: 600 13px ui-monospace, Menlo, monospace; }}
  .when span {{ font-weight: 400; color: #6c7177; font-size: 11px; }}
  .icon {{ text-align: center; }}
  .reason {{ color: #9aa0a6; font-style: italic; font-size: 13px; }}
  .say .text {{ color: #c9dcff; font-size: 15px; }}
  .heard .text {{ color: #ffd27a; font-size: 15px; font-weight: 500; }}
  .note .text {{ color: #7ad3a0; }}
  .timer .text, .set_timer .text {{ color: #ff9f6b; }}
  .quiet {{ padding: 2px 0; color: #6c7177; font-size: 12px; }}
  .quiet .when {{ font-size: 11px; font-weight: 400; }}
  .cc .text {{ color: #a9adb3; white-space: pre-wrap; font-size: 13px; }}
  .cc.thinking .text {{ color: #8f8a7f; font-style: italic; }}
  .cc.tool .text {{ font: 12px ui-monospace, Menlo, monospace; color: #7f858c; }}
  .pics {{ display: flex; gap: 10px; margin-top: 8px; flex-wrap: wrap; }}
  figure {{ margin: 0; }} figure img {{ max-width: 360px; max-height: 280px; border-radius: 4px; }}
  figcaption {{ color: #6c7177; font-size: 11px; }}
  label {{ color: #8b9096; margin-right: 14px; font-size: 13px; }}
</style></head><body>
<header>
  <h1>Cooking session · {esc(started)}</h1>
  <div class="meta"><b>{esc(meta.get("mode", "?"))}</b> from <code>{source}</code> ·
    <b>{fmt_t(duration)}</b> · looked {counts["get_frame"] + counts["get_frames"]}× ·
    said {counts["say"]} lines · heard {counts["heard"]} · {counts["set_timer"]} timers set,
    {counts["timer"]} rang · {counts["state"]} memory updates · woken {counts["wake"]}× ·
    Claude Code transcript {cc}</div>
  <div style="margin-top:10px">
    <label><input type="checkbox" id="showcc" checked> Claude's replies &amp; tool calls</label>
    <label><input type="checkbox" id="showquiet" checked> routine check-ins</label>
  </div>
</header>
<main>
  <section id="timeline">{"".join(parts)}</section>
  <aside><h2>Final working memory</h2><pre>{esc(state_now) or "(none)"}</pre></aside>
</main>
<script>
  const toggle = (id, sel) => document.getElementById(id).addEventListener("change", (e) =>
    document.querySelectorAll(sel).forEach((el) =>
      el.style.display = e.target.checked ? "" : "none"));
  toggle("showcc", ".cc"); toggle("showquiet", ".quiet");
</script>
</body></html>
"""
