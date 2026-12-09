"""The cooking session's state, shared by the MCP tools, the watch page and the listener.

Everything that happens is written to the session folder, so Claude can recover after a
context compaction and you can look back afterwards (`cooking-assistant report`):

    sessions/<stamp>-<live|replay>/
      session.json          how the session was started
      journal.jsonl         append-only log of everything: what Claude looked at (with the
                            image), said and why, timers, notes, state updates, what the
                            cook said, every wake-up
      images/               every image Claude was given, named <id>-<m>m<ss>s-<kind>.jpg
      state.md              Claude's working memory: dish, steps, what's on the heat, next
      state/0001-8m20s.md   every version of state.md
      stove.json            the stove area Claude marked (set_stove_area)
      video.mp4 (+ .json)   live sessions: the recording; frames/ for looking back
"""

from __future__ import annotations

import json
import logging
import threading
import time
from pathlib import Path

import numpy as np
from mcp.server.mcpserver.exceptions import ToolError

from . import images
from .stove import StoveWatcher
from .timeline import SessionFrame, Timeline
from .timers import EventQueue, Timer, TimerBoard
from .voice import Speaker

log = logging.getLogger(__name__)

#: How often (session seconds) the stove area is sampled for changes.
STOVE_SAMPLE_S = 0.5
#: Colours (BGR) of the work area and the stove area on the watch feed and previews.
WORK_AREA_COLOR = (80, 200, 255)
STOVE_COLOR = (60, 90, 255)

STATE_TEMPLATE = """\
## Dish
(not known yet)

## Steps
(none yet)

## On the heat
nothing

## Next

## Watch out

## Cook said
"""


# -- session time --------------------------------------------------------------------------


def fmt_t(t: float) -> str:
    t = max(0, int(round(t)))
    h, rem = divmod(t, 3600)
    m, s = divmod(rem, 60)
    return f"{h}:{m:02d}:{s:02d}" if h else f"{m}:{s:02d}"


def parse_seconds(text: str) -> float:
    """ "90" / "1:30" / "1:02:03" → seconds."""
    parts = text.strip().split(":")
    if not 1 <= len(parts) <= 3:
        raise ValueError(text)
    total = 0.0
    for p in parts:
        total = total * 60 + float(p)
    return total


class BadTime(ToolError, ValueError):
    """A time argument we can't read. A ToolError, so the message reaches the model."""


def parse_when(text: str | float | int, now: float) -> float:
    """'now', '-90' / '-1:30' (relative), '12:34' / '754' (absolute session time)."""
    if isinstance(text, int | float):
        return now + text if text < 0 else float(text)
    s = str(text).strip().lower()
    if s in ("", "now"):
        return now
    try:
        if s.startswith("-"):
            return now - parse_seconds(s[1:])
        return parse_seconds(s.lstrip("+"))
    except ValueError:
        raise BadTime(
            f"can't read time {text!r}: use 'now', '-90', '-1:30' or a session time like '12:34'"
        ) from None


def stamp(t: float) -> str:
    """Session time for file names: 8m20s."""
    m, s = divmod(int(round(t)), 60)
    return f"{m}m{s:02d}s"


# -- session -------------------------------------------------------------------------------


class Session:
    def __init__(
        self,
        timeline: Timeline,
        session_dir: Path,
        crop: images.Box | None,
        speaker: Speaker | None = None,
    ) -> None:
        self.timeline = timeline
        self.speaker = speaker
        self.listener = None  # set by the CLI when voice input is on (listener.Listener)
        self.dir = Path(session_dir)
        self.crop = crop
        self.images_dir = self.dir / "images"
        self.images_dir.mkdir(parents=True, exist_ok=True)
        (self.dir / "state").mkdir(exist_ok=True)
        self.journal_path = self.dir / "journal.jsonl"
        self.state_path = self.dir / "state.md"
        self._lock = threading.Lock()
        #: journal entries, in memory too (the watch page polls them)
        self.journal: list[dict] = []
        if self.journal_path.exists():
            self.journal = [json.loads(x) for x in self.journal_path.read_text().splitlines()]
        self.state_version = sum(1 for e in self.journal if e["kind"] == "state")
        self.events = EventQueue()
        self.timers = TimerBoard(timeline.now, self._timer_fired)
        self._replay_end_sent = False
        self._stop = threading.Event()
        self._ticker = threading.Thread(target=self._tick, name="Timers", daemon=True)
        self.stove_path = self.dir / "stove.json"
        self.stove: images.Box | None = None
        self.stove_watcher: StoveWatcher | None = None
        if self.stove_path.exists():  # e.g. the server restarted mid-session
            self.stove = tuple(json.loads(self.stove_path.read_text())["box"])
            self.stove_watcher = StoveWatcher(self.stove)
        self._stove_thread = threading.Thread(target=self._watch_stove, name="Stove", daemon=True)

    # -- lifecycle -------------------------------------------------------------------------

    def start(self) -> None:
        self._ticker.start()
        self._stove_thread.start()

    def stop(self) -> None:
        self._stop.set()

    def _tick(self) -> None:
        while not self._stop.wait(0.25):
            self.timers.check()
            if getattr(self.timeline, "ended", False) and not self._replay_end_sent:
                self._replay_end_sent = True
                self.events.push("replay_ended", at=fmt_t(self.timeline.now()))
                self.log("event", "the replay reached the end of the recording")

    # -- journal ---------------------------------------------------------------------------

    def log(self, kind: str, text: str, jpeg: bytes | None = None, **extra) -> dict:
        """Append to journal.jsonl (and the in-memory copy). An image is saved to images/."""
        t = self.timeline.now()
        with self._lock:
            entry = {
                "id": len(self.journal) + 1,
                "kind": kind,
                "t": round(t, 1),
                "at": fmt_t(t),
                "wall": round(time.time(), 1),
                "clock": time.strftime("%H:%M:%S"),
                "text": text,
                **{k: v for k, v in extra.items() if v not in (None, "")},
            }
            if jpeg is not None:
                name = f"{entry['id']:04d}-{stamp(t)}-{kind}.jpg"
                (self.images_dir / name).write_bytes(jpeg)
                entry["image"] = f"images/{name}"
            self.journal.append(entry)
            with self.journal_path.open("a") as fh:
                fh.write(json.dumps(entry, ensure_ascii=False) + "\n")
        return entry

    def entries(self, kind: str) -> list[dict]:
        return [e for e in self.journal if e["kind"] == kind]

    # -- notes -----------------------------------------------------------------------------

    def add_note(self, text: str) -> dict:
        return self.log("note", text)

    def notes_text(self) -> str:
        notes = self.entries("note")
        if not notes:
            return "no notes yet"
        return "\n".join(f"{n['at']}  {n['text']}" for n in notes)

    # -- working memory (state.md) ---------------------------------------------------------

    def state_text(self, with_timers: bool = True) -> str:
        body = self.state_path.read_text() if self.state_path.exists() else STATE_TEMPLATE
        if not with_timers:
            return body
        now = self.timeline.now()
        active = self.timers.active()
        timers = (
            "\n".join(
                f"- {t.label}: {fmt_t(t.remaining(now))} left (rings at {fmt_t(t.due_t)})"
                for t in active
            )
            if active
            else "none"
        )
        header = f"# Session state at {fmt_t(now)} (version {self.state_version})\n\n"
        return f"{header}{body.rstrip()}\n\n## Timers (live, kept by the server)\n{timers}\n"

    def update_state(self, markdown: str, reason: str = "") -> dict:
        body = markdown.strip() + "\n"
        with self._lock:
            self.state_version += 1
            version = self.state_version
        name = f"state/{version:04d}-{stamp(self.timeline.now())}.md"
        (self.dir / name).write_text(body)
        tmp = self.state_path.with_suffix(".tmp")
        tmp.write_text(body)
        tmp.replace(self.state_path)
        return self.log("state", f"state v{version}", reason=reason, version=version, file=name)

    # -- speaking --------------------------------------------------------------------------

    def say(self, text: str, style: str = "", reason: str = "", source: str = "claude") -> str:
        """Speak through the speakers (if there is a voice) and journal it."""
        sp = self.speaker
        self.log("say", text, style=style, reason=reason, source=source)
        if sp is None:
            return "no voice in this session; the cook won't hear it (answer in text)"
        if sp.error:
            return f"voice unavailable ({sp.error}); answer in text instead"
        on_done = None
        # A question opens a short window where the cook can answer without "Hey Claude".
        if self.listener is not None and text.rstrip().endswith("?") and source == "claude":
            on_done = self.listener.open_followup
        queued = sp.speaking
        sp.say(text, style or None, on_done=on_done)
        if not sp.ready.is_set():
            return "voice model still loading; it will speak once loaded"
        return "queued after the current line" if queued else "speaking"

    # -- the cook talking to us ------------------------------------------------------------

    def heard(self, text: str, mode: str) -> None:
        """The cook said something to Claude (after "Hey Claude", as a follow-up answer, or
        typed with `cooking-assistant tell`): wake Claude with it."""
        now = self.timeline.now()
        self.events.push("heard", text=text, mode=mode, at=fmt_t(now))
        self.log("heard", text, mode=mode)

    # -- timers ----------------------------------------------------------------------------

    def _timer_fired(self, timer: Timer) -> None:
        now = self.timeline.now()
        announce = self.speaker is not None and not self.speaker.error
        if announce:
            self.say(f"Your {timer.label} timer is done.", source="timer")
        self.events.push(
            "timer",
            timer_id=timer.id,
            label=timer.label,
            duration=fmt_t(timer.duration_s),
            started_at=fmt_t(timer.started_t),
            rang_at=fmt_t(now),
            reminder=timer.reminder,
            announced=announce,
        )
        self.log(
            "timer",
            f"⏰ {timer.label} ({fmt_t(timer.duration_s)}) rang",
            reminder=timer.reminder,
            timer_id=timer.id,
            label=timer.label,
            started_t=round(timer.started_t, 1),
            due_t=round(timer.due_t, 1),
        )

    # -- the stove ---------------------------------------------------------------------------

    def set_stove(self, box: images.Box) -> None:
        """Mark the stove area (normalized, full frame) and start watching it for changes."""
        self.stove = box
        self.stove_watcher = StoveWatcher(box)
        self.stove_path.write_text(json.dumps({"box": list(box), "set_at": self.timeline.now()}))

    def _watch_stove(self) -> None:
        last_t = -1e9
        # Poll often so a sped-up replay is still sampled every STOVE_SAMPLE_S session seconds.
        while not self._stop.wait(0.05):
            watcher = self.stove_watcher
            now = self.timeline.now()
            if watcher is None or now - last_t < STOVE_SAMPLE_S:
                continue
            if getattr(self.timeline, "ended", False):
                continue
            last_t = now
            try:
                f = self.timeline.frame_at(now)
                change = watcher.feed(f.t, f.image)
            except Exception:  # no frame yet, camera hiccup: try again next sample
                log.debug("stove sample failed", exc_info=True)
                continue
            if change is not None and watcher is self.stove_watcher:
                self._stove_changed(change, f)

    def _stove_changed(self, change, f: SessionFrame) -> None:
        at, since = fmt_t(change.t), fmt_t(change.since_t)
        self.events.push_merged("stove", keep=("since",), at=at, since=since, change=change.change)
        jpeg = images.to_jpeg(images.fit(self.stove_view(f), 480), quality=75)
        pct = round(change.change * 100)
        self.log("stove", f"the hob looks different from {since} ({pct}% of it)", jpeg)

    def stove_view(self, f: SessionFrame, margin: float = 0.04) -> np.ndarray:
        """The stove area with a little context, outlined."""
        assert self.stove is not None
        x0, y0, x1, y1 = self.stove
        wide = (max(0, x0 - margin), max(0, y0 - margin), min(1, x1 + margin), min(1, y1 + margin))
        img = images.crop(f.image, wide).copy()
        ww, wh = wide[2] - wide[0], wide[3] - wide[1]
        inner = ((x0 - wide[0]) / ww, (y0 - wide[1]) / wh, (x1 - wide[0]) / ww, (y1 - wide[1]) / wh)
        return images.label(images.outline(img, inner, STOVE_COLOR), self.caption(f))

    def areas_view(self, f: SessionFrame, max_side: int, grid: bool = False) -> np.ndarray:
        """Whole frame with the work area and stove area outlined (optionally a grid)."""
        img = images.fit(f.image, max_side).copy()
        if grid:
            img = images.grid(img)
        if self.crop is not None:
            images.outline(img, self.crop, WORK_AREA_COLOR, "work area")
        if self.stove is not None:
            images.outline(img, self.stove, STOVE_COLOR, "stove")
        return images.label(img, self.caption(f))

    # -- frames ----------------------------------------------------------------------------

    def caption(self, f: SessionFrame) -> str:
        return f"{fmt_t(f.t)}  ({time.strftime('%H:%M:%S', time.localtime(f.wall))})"

    def view(self, f: SessionFrame, full: bool, max_side: int) -> np.ndarray:
        img = f.image if full or self.crop is None else images.crop(f.image, self.crop)
        return images.label(images.fit(img, max_side), self.caption(f))

    def stream_frame(self, max_side: int = 960) -> bytes:
        """The current frame, whole room, with the work area outlined and the clock."""
        f = self.timeline.frame_at(self.timeline.now())
        return images.to_jpeg(self.areas_view(f, max_side), quality=75)
