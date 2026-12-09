"""MCP server that gives Claude (in Claude Code) eyes, a voice and a memory in the kitchen.

Run with `cooking-assistant session --source <camera URL | recording.mp4>`; Claude Code
connects over streamable HTTP (see the repo's .mcp.json). The session's state lives in
`core.Session` (and on disk in the session folder); this module is the MCP tools and the
plain HTTP routes:

    GET  /                    watch page: the feed as the session clock plays it, Claude's
                              working memory, and everything it looked at / said / heard
    GET  /stream.mjpg         the feed (MJPEG) with the work area and stove area outlined
    GET  /activity?after=N    journal entries since id N + status (JSON)
    GET  /files/images/<f>    an image Claude was given
    GET  /state               Claude's working memory (markdown)
    GET  /status              session status (JSON)
    GET  /events/wait?timeout=3m   long-poll used by `cooking-assistant wait`
    POST /tell                {"text": ...} as if the cook said it (`cooking-assistant tell`)
    GET  /frame.jpg?at=now&full=0
"""

from __future__ import annotations

import logging
import time
from pathlib import Path

import anyio
from mcp.server.mcpserver import Image, MCPServer
from mcp.server.mcpserver.exceptions import ToolError
from starlette.requests import Request
from starlette.responses import (
    FileResponse,
    HTMLResponse,
    JSONResponse,
    PlainTextResponse,
    Response,
    StreamingResponse,
)

from . import images
from .core import BadTime, Session, fmt_t, parse_seconds, parse_when
from .timers import parse_duration

__all__ = ["BadTime", "Session", "build_server", "fmt_t", "parse_seconds", "parse_when"]

log = logging.getLogger(__name__)

WATCH_HTML = (Path(__file__).parent / "watch.html").read_text()
#: Frame rate of /stream.mjpg (display only; replay speed comes from the session clock).
STREAM_FPS = 10

INSTRUCTIONS = """\
Camera, voice, timers and memory for a live cooking session. You are the cooking helper,
and you lead: the cook doesn't know the recipe, so you tell them each step out loud when
it's due, watch it get done and give the next one. See AGENTS.md for how to run the
session (planning the recipe, leading each step, the background `cooking-assistant wait`
loop, typical cooking times).

Times: session time is seconds since the session started, written m:ss. Arguments that
take a time accept "now", a relative "-90" or "-1:30" (that long ago), or an absolute
session time "12:34". Frames are labelled with session time and wall-clock time.

First, every session: get_frame(grid=True), read off where the hob is, and set_stove_area
with it. The server then watches the hob and wakes your `wait` with a STOVE event when it
looks different (pan on/off, food in/out), so you notice things starting without polling.

Seeing (images cost tokens):
- get_frame: one frame, cropped to the work area (stove + counter) unless full=True.
- get_frames: several moments in ONE contact sheet; use it to catch up on a span.
- Don't poll in a loop; look when woken, asked, or when something should have happened.

Memory, all saved in the session folder for review afterwards:
- get_state / update_state: your working memory (dish, steps done/next, what's on the heat,
  watch-outs, what the cook said). Read it first whenever you wake up or rejoin; rewrite it
  after anything changes. Running timers are appended by the server.
- add_note: a timestamped observation ("8:20 onions in, medium-high").
- `reason` (on say, set_timer, update_state): one short line on why. It is how your thinking
  can be reviewed after the session, so fill it in for decisions.

Talking: say speaks through the kitchen speakers. Short, one or two sentences. Ending a line
with a question opens a few seconds where the cook can answer without "Hey Claude".

Timers (set_timer / list_timers / cancel_timer) run on the session clock. When one rings the
server announces it out loud and wakes you with your reminder. If you noticed food late,
pass `started` (when it went in) so the timer counts from then.

The cook talks to you by saying "Hey Claude ..." (the server already replied "Yes?" if they
paused). It reaches you as a "cook said" event from `wait`. Answer with say.
"""


def build_server(session: Session) -> MCPServer:
    mcp = MCPServer(name="cookcam", instructions=INSTRUCTIONS)
    tl = session.timeline

    # -- seeing --------------------------------------------------------------------------

    @mcp.tool(structured_output=False)
    def get_frame(at: str = "now", full: bool = False, grid: bool = False) -> list:
        """One camera frame. `at`: "now", "-90"/"-1:30" (ago) or a session time "12:34".
        Cropped to the work area unless full=True (whole room). grid=True: the whole room
        with a 0.1 grid of normalized coordinates and the work/stove areas outlined, for
        reading off a box for set_stove_area."""
        f = tl.frame_at(parse_when(at, tl.now()))
        if grid:
            img = session.areas_view(f, max_side=1024, grid=True)
            view = "full frame with grid"
        else:
            img = session.view(f, full, max_side=1024 if full else 768)
            view = "full frame" if full or session.crop is None else "work area"
        jpeg = images.to_jpeg(img)
        session.log("get_frame", f"frame at {fmt_t(f.t)} · {view}", jpeg, frame_t=round(f.t, 1))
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

    @mcp.tool(structured_output=False)
    def set_stove_area(box: str, reason: str = "") -> list:
        """Mark where the hob is, as normalized "x0,y0,x1,y1" of the whole frame (read it
        off get_frame(grid=True)): all the burners and the pans on them, as little of the
        counter and the cook as possible. Do this first in every session. From then on the
        server watches that area and wakes your `wait` with a STOVE event when it looks
        different (a pan on or off, food in or out). Returns a preview to check; call it
        again to correct."""
        try:
            parsed = images.parse_box(box)
        except ValueError as e:
            raise ToolError(f"{e}; e.g. box='0.54,0.17,0.70,0.39'") from None
        session.set_stove(parsed)
        f = tl.frame_at(tl.now())
        jpeg = images.to_jpeg(session.areas_view(f, max_side=768))
        session.log("set_stove", f"stove area {box}", jpeg, reason=reason)
        return [
            f"stove area set to {box}; watching it for changes from {fmt_t(tl.now())}."
            " Check the red box covers the burners and pans; if not, call again.",
            Image(data=jpeg, format="jpeg"),
        ]

    # -- memory --------------------------------------------------------------------------

    @mcp.tool()
    def get_state() -> str:
        """Your working memory for this session (markdown), with the running timers.
        Read it first whenever you wake up or rejoin."""
        session.log("get_state", f"read state v{session.state_version}")
        return session.state_text()

    @mcp.tool()
    def update_state(markdown: str, reason: str = "") -> str:
        """Replace your working memory with `markdown`: the whole document, keeping these
        sections: ## Dish, ## Steps (✓ done, → in progress, · to do, with session times),
        ## On the heat (what, since when, heat), ## Next, ## Watch out, ## Cook said.
        Don't include timers (the server adds them). `reason`: what changed and why."""
        entry = session.update_state(markdown, reason)
        return f"state v{entry['version']} saved at {entry['at']}"

    @mcp.tool()
    def add_note(text: str) -> str:
        """Log an observation with the current session time ("onions in, medium-high")."""
        note = session.add_note(text)
        return f"noted at {note['at']}"

    @mcp.tool()
    def get_notes() -> str:
        """All notes so far, oldest first."""
        session.log("get_notes", f"read {len(session.entries('note'))} notes")
        return session.notes_text()

    # -- talking -------------------------------------------------------------------------

    voice = session.speaker
    voice_hint = (
        f" Voice: {voice.engine}. {voice.hint}" if voice else " (This session has no voice.)"
    )

    @mcp.tool(
        description=(
            "Say something out loud to the cook through the kitchen speakers (local TTS)."
            " Returns immediately; lines play in order. One or two short sentences. Ending"
            " with a question lets the cook answer without saying 'Hey Claude'. `reason`: why"
            " you're saying it (for the session review)." + voice_hint
        )
    )
    def say(text: str, style: str = "", reason: str = "") -> str:
        return session.say(text, style, reason)

    # -- timers --------------------------------------------------------------------------

    @mcp.tool()
    def set_timer(
        label: str, duration: str, reminder: str = "", reason: str = "", started: str = ""
    ) -> str:
        """Start a kitchen timer on the session clock, e.g. label="onions", duration="3:00"
        (also "90", "90s", "5m", "1m30s"). When it rings the server says "Your <label> timer
        is done" out loud and wakes you with an event carrying `reminder`: write there what
        to check or tell the cook then ("check colour; if soft and golden, garlic goes in").
        Setting a label that is already running replaces it (use that to extend/shorten).
        `started`: when the food actually went in, if that was before now (a session time
        "7:25" or "-40"); the timer counts from then, so a late noticer doesn't overcook.
        `reason`: why this duration. Tell the cook the time actually left (say)."""
        try:
            seconds = parse_duration(duration)
        except ValueError:
            raise ToolError(
                f"can't read duration {duration!r}: use e.g. '2:00', '90', '90s', '5m', '1m30s'"
            ) from None
        now = tl.now()
        started_t = parse_when(started, now) if started.strip() else None
        if started_t is not None and started_t > now + 1:
            raise ToolError(f"started {started!r} is in the future (now {fmt_t(now)})")
        timer, replaced = session.timers.set(label, seconds, reminder, started_t=started_t)
        extra = (
            f" (replaced the running one, {fmt_t(replaced.remaining(now))} left)"
            if replaced
            else ""
        )
        backdated = timer.started_t < now - 1
        if backdated:
            extra += f", counting from {fmt_t(timer.started_t)}"
        session.log(
            "set_timer",
            f"⏲ {timer.label} {fmt_t(seconds)}{extra}",
            reason=reason,
            reminder=reminder,
            timer_id=timer.id,
            label=timer.label,
            duration_s=round(seconds, 1),
            started_t=round(timer.started_t, 1),
            due_t=round(timer.due_t, 1),
        )
        left = timer.remaining(now)
        return (
            f"timer #{timer.id} '{timer.label}' set for {fmt_t(seconds)}"
            + (f" from {fmt_t(timer.started_t)}" if backdated else "")
            + f"; rings at session time {fmt_t(timer.due_t)}, {fmt_t(left)} from now"
            f" (now {fmt_t(now)})"
            + (" — already due, it rings now" if left <= 0 else "")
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
    def cancel_timer(timer: str, reason: str = "") -> str:
        """Cancel a running timer by label or id."""
        cancelled = session.timers.cancel(timer)
        if cancelled is None:
            raise ToolError(f"no running timer {timer!r}; see list_timers")
        session.log(
            "cancel_timer",
            f"✕ {cancelled.label}",
            reason=reason,
            timer_id=cancelled.id,
            label=cancelled.label,
        )
        return f"cancelled '{cancelled.label}' ({fmt_t(cancelled.remaining(tl.now()))} was left)"

    # -- status --------------------------------------------------------------------------

    def status_dict() -> dict:
        status = tl.status()
        status["now"] = fmt_t(tl.now())
        status["started_at"] = time.strftime("%H:%M:%S", time.localtime(tl.started_at))
        status["work_area_crop"] = session.crop
        status["notes"] = len(session.entries("note"))
        status["state_version"] = session.state_version
        status["voice"] = session.speaker.describe() if session.speaker else "none"
        status["listening"] = session.listener.status() if session.listener else None
        status["timers"] = session.timers.as_dicts(tl.now())
        status["stove_area"] = list(session.stove) if session.stove else None
        status["session_dir"] = str(session.dir)
        return status

    @mcp.tool()
    def session_status() -> dict:
        """Session clock, source health, voice, listening, timers. No image; cheap."""
        session.log("session_status", "checked the session status")
        return status_dict()

    # -- HTTP ----------------------------------------------------------------------------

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
            await anyio.sleep(0.1)
        events = session.events.take()
        if events:
            session.log("wake", "woke: " + ", ".join(_describe(e) for e in events))
        else:
            session.log("check-in", f"check-in after {fmt_t(timeout)} (no events)")
        status = status_dict()
        return JSONResponse(
            {
                "now": status["now"],
                "events": events,
                "timers": status["timers"],
                "stove_area": status["stove_area"],
            }
        )

    @mcp.custom_route("/tell", methods=["POST"])
    async def http_tell(request: Request) -> Response:
        body = await request.json()
        text = str(body.get("text", "")).strip()
        if not text:
            return JSONResponse({"error": "no text"}, status_code=400)
        session.heard(text, mode="typed")
        return JSONResponse({"ok": True, "at": fmt_t(tl.now())})

    @mcp.custom_route("/state", methods=["GET"])
    async def http_state(request: Request) -> Response:
        return PlainTextResponse(session.state_text())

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
        items = [e for e in session.journal[after:] if e["id"] > after]
        return JSONResponse({"status": status_dict(), "items": items})

    @mcp.custom_route("/files/images/{name}", methods=["GET"])
    async def http_image(request: Request) -> Response:
        name = Path(request.path_params["name"]).name  # no path traversal
        path = session.images_dir / name
        if not path.is_file():
            return JSONResponse({"error": "no such image"}, status_code=404)
        return FileResponse(path, media_type="image/jpeg")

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


def _describe(event: dict) -> str:
    if event["kind"] == "timer":
        return f"timer '{event['label']}' rang"
    if event["kind"] == "heard":
        return f"cook said {event['text']!r}"
    if event["kind"] == "stove":
        return f"the hob changed at {event['at']}"
    return event["kind"]
