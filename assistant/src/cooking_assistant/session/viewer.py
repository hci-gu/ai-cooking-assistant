"""`cooking-assistant view <session folder>`: a local web page to scroll through a session.

Reads a session folder (journal.jsonl, state/, images/, session.json) and serves one page:
a timeline grouped into turns (what woke Claude, then what it looked at, said, set and
remembered), an overview strip with the timers as bars, and a side panel that follows the
scroll: the room at that moment (from the session video or the replayed recording), the
timers running then, and the working memory as it was. Claude Code's own transcript
(replies, reasoning, tool calls) is merged in when it can be found, as in `report`.

Point it at one session folder or at the sessions/ folder; either way every session next
to it can be picked from the page. Nothing is written to the session folder.

    GET /                        the page (viewer.html)
    GET /api/sessions            the session folders
    GET /api/session?s=NAME      everything about one session (JSON)
    GET /files/NAME/PATH         a file from that session folder (images, state)
    GET /room.jpg?s=NAME&t=SEC   the room at session time t (&w= width, default 640)
"""

from __future__ import annotations

import bisect
import difflib
import json
import logging
import re
import threading
from collections import OrderedDict
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, unquote, urlparse

import cv2

from .core import fmt_t, parse_seconds
from .report import _find_transcript, _FrameSource, _read_json, _transcript_items

log = logging.getLogger(__name__)

PAGE = Path(__file__).with_name("viewer.html")

#: What starts a new turn in the timeline: whatever woke Claude (or would have).
TRIGGER_KINDS = {"wake", "check-in", "timer", "heard", "stove", "event", "user"}
CATEGORY = {
    "say": "said",
    "heard": "heard",
    "get_frame": "looked",
    "get_frames": "looked",
    "set_timer": "timers",
    "timer": "timers",
    "cancel_timer": "timers",
    "state": "memory",
    "note": "memory",
    "stove": "hob",
    "set_stove": "hob",
    "claude": "claude",
    "user": "claude",
    "thinking": "thinking",
    "tool": "tools",
}

_T = r"\d+(?::\d\d){1,2}"
_SET_RE = re.compile(
    rf"^⏲ (?P<label>.+?) (?P<dur>{_T})(?: \(replaced[^)]*\))?(?:, counting from (?P<from>{_T}))?$"
)
_RANG_RE = re.compile(rf"^⏰ (?P<label>.+) \((?P<dur>{_T})\) rang$")
_CANCEL_RE = re.compile(r"^✕ (?P<label>.+)$")


# -- the session model -----------------------------------------------------------------------


def load_session(session_dir: Path, transcript: bool = True) -> dict:
    """Everything the page shows about one session, as plain JSON-able data."""
    session_dir = Path(session_dir)
    meta = _read_json(session_dir / "session.json")
    journal_path = session_dir / "journal.jsonl"
    journal = (
        [json.loads(x) for x in journal_path.read_text().splitlines() if x.strip()]
        if journal_path.exists()
        else []
    )

    entries = []
    for e in journal:
        entry = {**e, "cat": CATEGORY.get(e["kind"], "routine"), "src": "journal"}
        if e["kind"] == "say" and e.get("source") == "timer":
            entry["cat"] = "said"
        entries.append(entry)

    states = _states(session_dir, entries)
    timers = _timers(journal)

    transcript_path = None
    if transcript and journal:
        start, end = journal[0]["wall"], journal[-1]["wall"]
        transcript_path = _find_transcript(session_dir, start, end, None)
        if transcript_path:
            to_t = _wall_to_t(journal, meta.get("speed") or 1.0)
            for item in _transcript_items(transcript_path, start - 30, end + 30):
                t = to_t(item["wall"])
                entries.append(
                    {
                        **item,
                        "t": round(t, 1),
                        "at": fmt_t(t),
                        "cat": CATEGORY.get(item["kind"], "claude"),
                        "src": "claude-code",
                    }
                )
    entries.sort(key=lambda x: (x["wall"], x.get("id") or 0))
    _group_turns(entries)

    frames = _FrameSource(session_dir, meta)
    last_t = max([e["t"] for e in entries] + [tm["end_t"] for tm in timers] + [0])
    return {
        "name": session_dir.name,
        "meta": meta,
        "stove": _read_json(session_dir / "stove.json"),
        "duration": round(last_t, 1),
        "has_room": frames.available,
        "transcript": str(transcript_path) if transcript_path else None,
        "counts": _counts(journal, timers),
        "entries": entries,
        "states": states,
        "timers": timers,
    }


def _states(session_dir: Path, entries: list[dict]) -> list[dict]:
    """Every working-memory version, with a line diff against the one before."""
    states, previous = [], []
    for e in entries:
        if e["kind"] != "state" or not e.get("file"):
            continue
        path = session_dir / e["file"]
        text = path.read_text() if path.is_file() else ""
        lines = text.splitlines()
        diff = [
            [line[0], line[2:]]
            for line in difflib.ndiff(previous, lines)
            if line[:1] in "+-" and line[2:].strip()
        ]
        e["diff"] = diff
        states.append(
            {
                "version": e.get("version"),
                "t": e["t"],
                "at": e["at"],
                "reason": e.get("reason", ""),
                "text": text,
            }
        )
        previous = lines
    return states


def _timers(journal: list[dict]) -> list[dict]:
    """Each timer as a bar: set (and backdated start) → rang / cancelled / replaced.

    Uses the structured fields new journals carry, and falls back to reading the text of
    older ones ("⏲ pasta water 8:00, counting from 6:04")."""
    timers: list[dict] = []
    running: dict[str, dict] = {}  # by timer id or label
    last_t = journal[-1]["t"] if journal else 0

    def key(e: dict, label: str) -> str:
        return f"#{e['timer_id']}" if "timer_id" in e else label.lower()

    def find(e: dict, label: str) -> dict | None:
        # A newer journal names the timer by id; match an old-style entry by label.
        tm = running.pop(key(e, label), None)
        if tm is None:
            for k, v in list(running.items()):
                if v["label"].lower() == label.lower():
                    tm = running.pop(k)
                    break
        return tm

    for e in journal:
        kind, text = e["kind"], e.get("text", "")
        if kind == "set_timer":
            m = _SET_RE.match(text)
            label = e.get("label") or (m["label"] if m else text.lstrip("⏲ "))
            duration = e.get("duration_s") or (parse_seconds(m["dur"]) if m else 0)
            start = e.get("started_t")
            if start is None:
                start = parse_seconds(m["from"]) if m and m["from"] else e["t"]
            old = find(e, label)
            if old:
                old.update(end_t=e["t"], end="replaced")
            tm = {
                "label": label,
                "set_t": e["t"],
                "start_t": round(start, 1),
                "due_t": round(e.get("due_t") or start + duration, 1),
                "duration_s": duration,
                "end_t": None,
                "end": "running",
                "reminder": e.get("reminder", ""),
                "reason": e.get("reason", ""),
                "set_id": e["id"],
            }
            running[key(e, label)] = tm
            timers.append(tm)
        elif kind in ("timer", "cancel_timer"):
            m = (_RANG_RE if kind == "timer" else _CANCEL_RE).match(text)
            label = e.get("label") or (m["label"] if m else "")
            tm = find(e, label)
            if tm:
                tm.update(end_t=e["t"], end="rang" if kind == "timer" else "cancelled")
                tm["end_id"] = e["id"]
    for tm in timers:
        if tm["end_t"] is None:  # still running when the journal stops
            tm["end_t"] = round(max(min(tm["due_t"], last_t), tm["set_t"]), 1)
    return timers


def _wall_to_t(journal: list[dict], speed: float):
    """Session time for a wall-clock time, interpolated between journal entries (a replay
    runs its clock at `speed`, so wall and session time don't move one to one)."""
    walls = [e["wall"] for e in journal]
    ts = [e["t"] for e in journal]

    def to_t(wall: float) -> float:
        i = bisect.bisect_left(walls, wall)
        if i <= 0:
            return max(0.0, ts[0] - (walls[0] - wall) * speed)
        if i >= len(walls):
            return ts[-1] + (wall - walls[-1]) * speed
        w0, w1, t0, t1 = walls[i - 1], walls[i], ts[i - 1], ts[i]
        return t0 if w1 == w0 else t0 + (t1 - t0) * (wall - w0) / (w1 - w0)

    return to_t


def _group_turns(entries: list[dict]) -> None:
    """Number the turns: a turn starts with what woke Claude (hob change, timer, the cook
    speaking, a check-in) and holds everything Claude did until the next one."""
    group, has_action = 0, False
    for e in entries:
        trigger = e["kind"] in TRIGGER_KINDS or (e["kind"] == "say" and e.get("source") == "timer")
        if trigger and has_action:
            group, has_action = group + 1, False
        e["group"], e["trigger"] = group, trigger
        has_action = has_action or not trigger


def _counts(journal: list[dict], timers: list[dict]) -> dict:
    def n(kind: str, **match) -> int:
        return sum(
            1 for e in journal if e["kind"] == kind and all(e.get(k) == v for k, v in match.items())
        )

    return {
        "looked": n("get_frame") + n("get_frames"),
        "said": n("say", source="claude"),
        "heard": n("heard"),
        "timers": len(timers),
        "rang": sum(1 for t in timers if t["end"] == "rang"),
        "cancelled": sum(1 for t in timers if t["end"] == "cancelled"),
        "memory": n("state"),
        "woken": n("wake"),
        "hob": n("stove"),
    }


# -- finding sessions --------------------------------------------------------------------------


def _is_session(path: Path) -> bool:
    return (path / "journal.jsonl").is_file()


def find_sessions(path: Path) -> tuple[Path, str]:
    """(folder holding the sessions, the one to show first) for a session or sessions/ path."""
    path = Path(path).resolve()
    if _is_session(path):
        return path.parent, path.name
    found = sorted(p.name for p in path.iterdir() if p.is_dir() and _is_session(p))
    if not found:
        raise SystemExit(f"{path} is not a session folder and holds none (no journal.jsonl)")
    return path, found[-1]


# -- the server ------------------------------------------------------------------------------


class Viewer:
    def __init__(self, root: Path, default: str, transcript: bool = True) -> None:
        self.root, self.default, self.transcript = root, default, transcript
        self._models: dict[str, tuple[tuple, dict]] = {}
        self._frames: dict[str, _FrameSource] = {}
        self._jpegs: OrderedDict[tuple, bytes] = OrderedDict()
        self._lock = threading.Lock()

    def sessions(self) -> list[dict]:
        names = sorted(p.name for p in self.root.iterdir() if p.is_dir() and _is_session(p))
        out = []
        for name in reversed(names):
            meta = _read_json(self.root / name / "session.json")
            out.append({"name": name, "mode": meta.get("mode"), "default": name == self.default})
        return out

    def session_dir(self, name: str | None) -> Path | None:
        name = name or self.default
        path = (self.root / name).resolve()
        if path.parent != self.root or not _is_session(path):
            return None
        return path

    def model(self, path: Path) -> dict:
        """Rebuilt when the journal grows, so a live session can be reloaded."""
        stat = (path / "journal.jsonl").stat()
        stamp = (stat.st_mtime, stat.st_size)
        with self._lock:
            cached = self._models.get(path.name)
        if cached and cached[0] == stamp:
            return cached[1]
        model = load_session(path, transcript=self.transcript)
        with self._lock:
            self._models[path.name] = (stamp, model)
        return model

    def room_jpeg(self, path: Path, t: float, width: int) -> bytes | None:
        key = (path.name, round(t, 1), width)
        with self._lock:
            if key in self._jpegs:
                self._jpegs.move_to_end(key)
                return self._jpegs[key]
            source = self._frames.get(path.name)
            if source is None:
                source = self._frames[path.name] = _FrameSource(
                    path, _read_json(path / "session.json")
                )
            img = source.read(t)  # one capture per session: seek + read under the lock
        if img is None:
            return None
        h, w = img.shape[:2]
        if w > width:
            img = cv2.resize(img, (width, round(h * width / w)), interpolation=cv2.INTER_AREA)
        ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 78])
        if not ok:
            return None
        data = buf.tobytes()
        with self._lock:
            self._jpegs[key] = data
            while len(self._jpegs) > 400:
                self._jpegs.popitem(last=False)
        return data


def make_handler(viewer: Viewer):
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, fmt, *args):  # quiet: one line per request is noise here
            log.debug("%s " + fmt, self.address_string(), *args)

        def send(self, status, body: bytes, ctype: str, cache: bool = False) -> None:
            self.send_response(status)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "max-age=3600" if cache else "no-store")
            self.end_headers()
            self.wfile.write(body)

        def send_json(self, data) -> None:
            self.send(
                HTTPStatus.OK, json.dumps(data, ensure_ascii=False).encode(), "application/json"
            )

        def not_found(self, what: str = "not found") -> None:
            self.send(HTTPStatus.NOT_FOUND, what.encode(), "text/plain; charset=utf-8")

        def do_GET(self) -> None:  # noqa: N802 (http.server naming)
            url = urlparse(self.path)
            q = {k: v[-1] for k, v in parse_qs(url.query).items()}
            try:
                if url.path in ("/", "/index.html"):
                    self.send(HTTPStatus.OK, PAGE.read_bytes(), "text/html; charset=utf-8")
                elif url.path == "/api/sessions":
                    self.send_json(viewer.sessions())
                elif url.path == "/api/session":
                    path = viewer.session_dir(q.get("s"))
                    if path is None:
                        return self.not_found("no such session")
                    self.send_json(viewer.model(path))
                elif url.path == "/room.jpg":
                    path = viewer.session_dir(q.get("s"))
                    if path is None:
                        return self.not_found("no such session")
                    t = float(q.get("t", 0))
                    width = max(80, min(int(q.get("w", 640)), 1600))
                    data = viewer.room_jpeg(path, t, width)
                    if data is None:
                        return self.not_found("no video for this session")
                    self.send(HTTPStatus.OK, data, "image/jpeg", cache=True)
                elif url.path.startswith("/files/"):
                    name, _, rel = unquote(url.path[len("/files/") :]).partition("/")
                    path = viewer.session_dir(name)
                    if path is None:
                        return self.not_found("no such session")
                    target = (path / rel).resolve()
                    if not target.is_relative_to(path) or not target.is_file():
                        return self.not_found()
                    ctype = {
                        ".jpg": "image/jpeg",
                        ".png": "image/png",
                        ".md": "text/plain; charset=utf-8",
                        ".json": "application/json",
                    }.get(target.suffix, "application/octet-stream")
                    self.send(HTTPStatus.OK, target.read_bytes(), ctype, cache=True)
                else:
                    self.not_found()
            except (BrokenPipeError, ConnectionResetError):
                pass
            except ValueError as e:
                self.send(HTTPStatus.BAD_REQUEST, str(e).encode(), "text/plain; charset=utf-8")

    return Handler


def serve(
    path: Path, host: str = "127.0.0.1", port: int = 8791, transcript: bool = True, on_ready=None
) -> None:
    root, default = find_sessions(path)
    viewer = Viewer(root, default, transcript=transcript)
    httpd = ThreadingHTTPServer((host, port), make_handler(viewer))
    httpd.daemon_threads = True
    url = f"http://{host}:{httpd.server_address[1]}/"
    if on_ready:
        on_ready(url)
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        httpd.server_close()
