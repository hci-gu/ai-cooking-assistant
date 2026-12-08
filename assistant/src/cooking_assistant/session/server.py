"""MCP server that gives Claude (in Claude Code) eyes on the kitchen during a cooking session.

Run with `cooking-assistant session --source <camera URL | recording.mp4>`; Claude Code
connects over streamable HTTP (see the repo's .mcp.json). Plain HTTP routes for humans and
scripts:

    GET /                    watch page: the feed as the session clock plays it, the work
                             area, and what Claude looked at / noted (with the images it got)
    GET /stream.mjpg         the feed (MJPEG) with the work area outlined
    GET /activity?after=N    Claude's tool calls since activity id N (JSON)
    GET /activity/<id>.jpg   the image Claude received in that call
    GET /status              session status (JSON)
    GET /frame.jpg?at=now&full=0
"""

from __future__ import annotations

import json
import logging
import threading
import time
from collections import OrderedDict
from pathlib import Path

import anyio
import cv2
import numpy as np
from mcp.server.mcpserver import Image, MCPServer
from mcp.server.mcpserver.exceptions import ToolError
from starlette.requests import Request
from starlette.responses import HTMLResponse, JSONResponse, Response, StreamingResponse

from . import images
from .timeline import SessionFrame, Timeline
from .timers import EventQueue, Timer, TimerBoard, parse_duration
from .voice import Speaker

log = logging.getLogger(__name__)

WATCH_HTML = (Path(__file__).parent / "watch.html").read_text()
#: Frame rate of /stream.mjpg (display only; replay speed comes from the session clock).
STREAM_FPS = 10
#: Images Claude received that the watch page can still show.
KEEP_IMAGES = 50

INSTRUCTIONS = """\
Camera access for a live cooking session. You are the cooking assistant: the person cooks,
you watch through these tools and talk to them in this conversation.

Times: session time `t` is seconds since the session started, written m:ss. Arguments that
take a time accept "now", a relative "-90" or "-1:30" (that long ago), or an absolute
session time "12:34". Frames are labelled with session time and wall-clock time.

Use images sparingly; each one costs tokens:
- get_frame: one frame. By default cropped to the work area (stove + counter), which is
  cheaper and more detailed; full=True for the whole room (where is the person, what are
  they holding away from the counter).
- get_frames: several moments in ONE contact-sheet image. Use it to catch up on a span
  ("what happened in the last 5 minutes?") instead of calling get_frame repeatedly.
- Do not poll in a loop. Look when the person talks to you, or when the recipe says
  something should have happened by now.

Talk with `say` (when the session has a voice): the person is cooking and won't read the
screen. Keep spoken lines short, one or two sentences, and only speak when it helps: an answer,
a heads-up, the next step. Your text replies in the chat are the written log.

Timers (set_timer / list_timers / cancel_timer) run on the session clock. When one rings, the
server announces it out loud right away and queues a wake-up event with your reminder. You
receive events through `cooking-assistant wait`, which you keep running in the background
(see AGENTS.md): it exits when a timer rings or when its check-in timeout runs out.

Keep the story in notes: after you see a step happen (onions in, meat browned, pasta
drained), add_note it with what you saw. get_notes returns them all; read them first when
you (re)join a session or after your context was compacted, before looking at frames.
"""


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


class Session:
    """State shared by the tools: the timeline, the work-area crop and the notes."""

    def __init__(
        self,
        timeline: Timeline,
        session_dir: Path,
        crop: images.Box | None,
        speaker: Speaker | None = None,
    ) -> None:
        self.timeline = timeline
        self.speaker = speaker
        self.session_dir = Path(session_dir)
        self.crop = crop
        self.notes_path = self.session_dir / "notes.jsonl"
        self.notes: list[dict] = []
        # What Claude did, for the watch page: tool calls (+ the image returned) and notes.
        self.activity: list[dict] = []
        self.activity_images: OrderedDict[int, bytes] = OrderedDict()
        self._lock = threading.Lock()
        self.events = EventQueue()
        self.timers = TimerBoard(timeline.now, self._timer_fired)
        self._replay_end_sent = False
        self._stop = threading.Event()
        self._ticker = threading.Thread(target=self._tick, name="Timers", daemon=True)
        if self.notes_path.exists():
            self.notes = [json.loads(line) for line in self.notes_path.read_text().splitlines()]

    def start(self) -> None:
        self._ticker.start()

    def stop(self) -> None:
        self._stop.set()

    def _tick(self) -> None:
        while not self._stop.wait(0.25):
            self.timers.check()
            if getattr(self.timeline, "ended", False) and not self._replay_end_sent:
                self._replay_end_sent = True
                self.events.push("replay_ended", at=fmt_t(self.timeline.now()))
                self.log("event", "the replay reached the end of the recording")

    def _timer_fired(self, timer: Timer) -> None:
        now = self.timeline.now()
        announce = self.speaker is not None and not self.speaker.error
        if announce:
            self.speaker.say(f"Your {timer.label} timer is done.")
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
        self.log("timer", f"⏰ {timer.label} ({fmt_t(timer.duration_s)}) rang")

    def caption(self, f: SessionFrame) -> str:
        return f"{fmt_t(f.t)}  ({time.strftime('%H:%M:%S', time.localtime(f.wall))})"

    def view(self, f: SessionFrame, full: bool, max_side: int) -> np.ndarray:
        img = f.image if full or self.crop is None else images.crop(f.image, self.crop)
        return images.label(images.fit(img, max_side), self.caption(f))

    def add_note(self, text: str) -> dict:
        t = self.timeline.now()
        note = {
            "t": round(t, 1),
            "at": fmt_t(t),
            "wall": round(self.timeline.wall(t), 1),
            "text": text,
        }
        with self._lock:
            self.notes.append(note)
            with self.notes_path.open("a") as fh:
                fh.write(json.dumps(note) + "\n")
        self.log("note", text)
        return note

    def log(self, kind: str, text: str, jpeg: bytes | None = None) -> None:
        t = self.timeline.now()
        with self._lock:
            item = {
                "id": len(self.activity) + 1,
                "kind": kind,
                "at": fmt_t(t),
                "wall": time.strftime("%H:%M:%S"),
                "text": text,
                "image": jpeg is not None,
            }
            self.activity.append(item)
            if jpeg is not None:
                self.activity_images[item["id"]] = jpeg
                while len(self.activity_images) > KEEP_IMAGES:
                    self.activity_images.popitem(last=False)

    def stream_frame(self, max_side: int = 960) -> bytes:
        """The current frame, whole room, with the work area outlined and the clock."""
        f = self.timeline.frame_at(self.timeline.now())
        img = images.fit(f.image, max_side).copy()
        if self.crop is not None:
            h, w = img.shape[:2]
            x0, y0, x1, y1 = self.crop
            p0, p1 = (int(x0 * w), int(y0 * h)), (int(x1 * w) - 1, int(y1 * h) - 1)
            cv2.rectangle(img, p0, p1, (80, 200, 255), 2)
        return images.to_jpeg(images.label(img, self.caption(f)), quality=75)


def build_server(session: Session) -> MCPServer:
    mcp = MCPServer(name="cookcam", instructions=INSTRUCTIONS)
    tl = session.timeline

    @mcp.tool(structured_output=False)
    def get_frame(at: str = "now", full: bool = False) -> list:
        """One camera frame. `at`: "now", "-90"/"-1:30" (ago) or a session time "12:34".
        Cropped to the work area unless full=True (whole room)."""
        f = tl.frame_at(parse_when(at, tl.now()))
        img = session.view(f, full, max_side=1024 if full else 768)
        view = "full frame" if full or session.crop is None else "work area"
        jpeg = images.to_jpeg(img)
        session.log("get_frame", f"frame at {fmt_t(f.t)} · {view}", jpeg)
        return [
            f"frame at {session.caption(f)} · {view} · now is {fmt_t(tl.now())}",
            Image(data=jpeg, format="jpeg"),
        ]

    @mcp.tool(structured_output=False)
    def get_frames(start: str, end: str = "now", count: int = 6, full: bool = False) -> list:
        """`count` (2-12) evenly spaced frames from `start` to `end`, as ONE labelled contact
        sheet (read left to right, top to bottom). Times as in get_frame, e.g.
        start="-5:00" for the last five minutes."""
        now = tl.now()
        t0, t1 = sorted((parse_when(start, now), parse_when(end, now)))
        t0, t1 = max(0.0, t0), min(now, t1)
        count = max(2, min(12, count))
        if t1 - t0 < 1:
            t0 = max(0.0, t1 - count)
        step = (t1 - t0) / (count - 1)
        frames = [tl.frame_at(t0 + i * step) for i in range(count)]
        tiles = [session.view(f, full, max_side=480 if full else 400) for f in frames]
        cols = 2 if count <= 4 else 3 if count <= 9 else 4
        sheet = images.to_jpeg(images.contact_sheet(tiles, cols=cols))
        span = f"{count} frames {fmt_t(frames[0].t)} → {fmt_t(frames[-1].t)}"
        session.log("get_frames", span, sheet)
        return [
            f"{span} (every ~{fmt_t(step)}) · now is {fmt_t(now)}",
            Image(data=sheet, format="jpeg"),
        ]

    @mcp.tool()
    def session_status() -> dict:
        """Session clock, source health and number of notes. No image; cheap."""
        session.log("session_status", "checked the session status")
        return status_dict()

    @mcp.tool()
    def add_note(text: str) -> str:
        """Log something that happened (a step done, a problem seen), stamped with the
        current session time. Notes are the session's memory; see get_notes."""
        note = session.add_note(text)
        return f"noted at {note['at']}"

    @mcp.tool()
    def get_notes() -> str:
        """All notes so far, oldest first."""
        session.log("get_notes", f"read {len(session.notes)} notes")
        if not session.notes:
            return "no notes yet"
        return "\n".join(f"{n['at']}  {n['text']}" for n in session.notes)

    @mcp.tool()
    def set_timer(label: str, duration: str, reminder: str = "") -> str:
        """Start a kitchen timer on the session clock, e.g. label="onions", duration="2:00"
        (also "90", "90s", "5m", "1m30s"). When it rings the server says "Your <label> timer
        is done" out loud and wakes you with an event carrying `reminder`: write there what
        to check or tell the cook then ("check colour; if soft and golden, garlic goes in").
        Setting a label that is already running replaces it (use that to extend/shorten).
        Tell the cook you set it (say)."""
        try:
            seconds = parse_duration(duration)
        except ValueError:
            raise ToolError(
                f"can't read duration {duration!r}: use e.g. '2:00', '90', '90s', '5m', '1m30s'"
            ) from None
        timer, replaced = session.timers.set(label, seconds, reminder)
        session.log(
            "set_timer",
            f"⏲ {timer.label} {fmt_t(seconds)}"
            + (
                f" (replaced the running one, {fmt_t(replaced.remaining(tl.now()))} left)"
                if replaced
                else ""
            ),
        )
        return (
            f"timer #{timer.id} '{timer.label}' set for {fmt_t(seconds)}; rings at session time "
            f"{fmt_t(timer.due_t)} (now {fmt_t(tl.now())})"
            + (f"; replaced the previous '{timer.label}' timer" if replaced else "")
        )

    @mcp.tool()
    def list_timers() -> str:
        """Running timers with time left. Cheap, no image."""
        now = tl.now()
        active = session.timers.active()
        if not active:
            return f"no timers running (now {fmt_t(now)})"
        return "\n".join(
            f"#{t.id} {t.label}: {fmt_t(t.remaining(now))} left of {fmt_t(t.duration_s)}"
            f" (rings at {fmt_t(t.due_t)})" + (f" — reminder: {t.reminder}" if t.reminder else "")
            for t in active
        )

    @mcp.tool()
    def cancel_timer(timer: str) -> str:
        """Cancel a running timer by label or id."""
        cancelled = session.timers.cancel(timer)
        if cancelled is None:
            raise ToolError(f"no running timer {timer!r}; see list_timers")
        session.log("cancel_timer", f"✕ {cancelled.label}")
        return f"cancelled '{cancelled.label}' ({fmt_t(cancelled.remaining(tl.now()))} was left)"

    def status_dict() -> dict:
        status = tl.status()
        status["now"] = fmt_t(tl.now())
        status["started_at"] = time.strftime("%H:%M:%S", time.localtime(tl.started_at))
        status["work_area_crop"] = session.crop
        status["notes"] = len(session.notes)
        status["voice"] = session.speaker.describe() if session.speaker else "none"
        status["timers"] = session.timers.as_dicts(tl.now())
        return status

    if session.speaker is not None:
        speaker = session.speaker

        @mcp.tool(
            description=(
                "Say something out loud to the cook through the kitchen speakers (local TTS)."
                " Returns immediately; lines play in order. Keep it to one or two short sentences."
                f" Voice: {speaker.engine}. {speaker.hint}"
            )
        )
        def say(text: str, style: str = "") -> str:
            if speaker.error:
                return f"voice unavailable ({speaker.error}); answer in text instead"
            queued = speaker.speaking
            speaker.say(text, style or None)
            session.log("say", text + (f"  [{style}]" if style else ""))
            if not speaker.ready.is_set():
                return "voice model still loading; it will speak once loaded"
            return "queued after the current line" if queued else "speaking"

    @mcp.custom_route("/status", methods=["GET"])
    async def http_status(request: Request) -> Response:
        return JSONResponse(status_dict())

    @mcp.custom_route("/events/wait", methods=["GET"])
    async def http_wait(request: Request) -> Response:
        """Long-poll for Claude's background `cooking-assistant wait`: returns pending events
        at once, else blocks until one arrives or `timeout` session seconds pass."""
        try:
            timeout = parse_duration(request.query_params.get("timeout", "180"))
        except ValueError:
            return JSONResponse({"error": "bad timeout"}, status_code=400)
        deadline = tl.now() + timeout
        wall_cap = time.monotonic() + max(timeout, 3600)  # e.g. a replay that has ended
        while not len(session.events) and tl.now() < deadline and time.monotonic() < wall_cap:
            await anyio.sleep(0.25)
        events = session.events.take()
        return JSONResponse(
            {"now": fmt_t(tl.now()), "events": events, "timers": status_dict()["timers"]}
        )

    @mcp.custom_route("/", methods=["GET"])
    async def http_watch(request: Request) -> Response:
        return HTMLResponse(WATCH_HTML)

    @mcp.custom_route("/stream.mjpg", methods=["GET"])
    async def http_stream(request: Request) -> Response:
        async def frames():
            while True:
                started = time.monotonic()
                jpeg = await anyio.to_thread.run_sync(session.stream_frame)
                yield (
                    b"--frame\r\nContent-Type: image/jpeg\r\n"
                    + f"Content-Length: {len(jpeg)}\r\n\r\n".encode()
                    + jpeg
                    + b"\r\n"
                )
                await anyio.sleep(max(0.0, 1 / STREAM_FPS - (time.monotonic() - started)))

        return StreamingResponse(
            frames(),
            media_type="multipart/x-mixed-replace; boundary=frame",
            headers={"Cache-Control": "no-store"},
        )

    @mcp.custom_route("/activity", methods=["GET"])
    async def http_activity(request: Request) -> Response:
        after = int(request.query_params.get("after", "0") or 0)
        return JSONResponse(
            {"status": status_dict(), "items": [a for a in session.activity if a["id"] > after]}
        )

    @mcp.custom_route("/activity/{item_id:int}.jpg", methods=["GET"])
    async def http_activity_image(request: Request) -> Response:
        jpeg = session.activity_images.get(request.path_params["item_id"])
        if jpeg is None:
            return JSONResponse({"error": "no such image (only the latest are kept)"}, 404)
        return Response(jpeg, media_type="image/jpeg")

    @mcp.custom_route("/frame.jpg", methods=["GET"])
    async def http_frame(request: Request) -> Response:
        full = request.query_params.get("full", "0") in ("1", "true", "yes")
        try:
            t = parse_when(request.query_params.get("at", "now"), tl.now())
        except BadTime as e:
            return JSONResponse({"error": str(e)}, status_code=400)
        f = tl.frame_at(t)
        img = session.view(f, full, max_side=1280)
        return Response(images.to_jpeg(img, quality=85), media_type="image/jpeg")

    return mcp
