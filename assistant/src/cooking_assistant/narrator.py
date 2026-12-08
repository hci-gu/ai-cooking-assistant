"""The narrator: a language model writes everything the coach says.

The coach (coach.py) decides *that* something must be said: a step is done, a timer is up,
an item went somewhere too soon, a step is running late. Those **signals** go to the
narrator, which asks a local LLM to say it, given the whole situation: the recipe and where
the cook is in it, the re-planned schedule, the timers, where everything is, what changed
recently, what it has already said, and (optionally) the camera image. The model may
combine signals, rephrase, and add what it notices.

**Prepared lines.** The most common line, the next step's announcement, is predictable: as
soon as a step starts, it's known what will be said when it's done. The narrator writes it
ahead of time, while the cook works, and says it the moment the step completes (no wait).

It is also asked **open questions** (only with the camera image: as text, it knows nothing
the rules don't, and would only repeat them or invent rules): when the scene changes without
any rule firing, or the kitchen has been quiet for a while, "is there anything worth
saying?". It can react to things no rule covers, and usually stays silent.

Guard rails:
- Signals must be said. If the model is down, slow (`timeout_s`), returns nothing usable or
  declines, the coach's template line is spoken instead.
- A warning that resolved itself while the model was thinking is dropped.
- Optional remarks keep `min_gap_s` from the last thing said, and are dropped if anything
  was said while the model was thinking about them.

Speed (Qwen3.5-9B on an M1 Max, next to YOLOE and Kev): the situation as text takes ~2-3 s;
an image adds ~4 s at 448 px and ~12 s at 1280 px. So signals are text-only (they must be
quick, and the text says exactly where everything is), and only the open checks, which
aren't urgent, get the camera image (`image_width`). They run on separate threads, so an
open check never delays a signal.

`step_signals(now)` / `step_open(now)` do one round synchronously (tests drive them with a
fake clock); `start` runs each on its own thread so a slow model never holds up step
tracking.
"""

from __future__ import annotations

import base64
import json
import logging
import re
import threading
import time
from collections import deque
from collections.abc import Callable
from dataclasses import dataclass, field
from difflib import SequenceMatcher
from typing import Any, Literal

import cv2
import httpx
import numpy as np
from pydantic import BaseModel, Field

from .coach import Feedback
from .recipes import Recipe
from .scene import SceneState

log = logging.getLogger(__name__)

Publish = Callable[[str, dict[str, Any]], None]

SYSTEM = """You are a friendly cooking coach. You watch the cook through an overhead camera \
and talk to them; your words are spoken aloud by text-to-speech.

How to talk:
- At most two short sentences. Plain spoken English: no lists, markdown, emojis or symbols.
- Warm and encouraging, but brief. Name the concrete next action.
- Only describe actions the recipe asks for, with the things that are actually there. Don't \
invent tools, containers or techniques (no chopping or stirring unless the recipe says so).
- Follow "BY THE RECIPE, RIGHT NOW" exactly. Only ask for moves listed under "Do now" (you \
may mention the optional ones). Never tell the cook to move, remove or keep something away unless \
it is listed under "Problems"; if there are no problems, don't invent any. Optional items may \
be moved back and forth freely.
- Never repeat a sentence you said recently: if it still needs saying, say it differently.
- Times: say "20 seconds", not "0:20".

Answer with JSON: {"say": true or false, "message": "what you say"}."""

MUST = """Just happened (the coach's checks found it). Your message must cover all of it; \
you may combine and rephrase, but keep every number and wait ("in 20 seconds" stays):"""

PREPARE_FIRST = """The cook is about to start. Greet them in a few words and give the first \
instruction: "{instruction}"."""

PREPARE_NEXT = """The cook has just finished: "{done}". Acknowledge that in a few words (no \
step numbers), then give the next instruction: "{instruction}"."""

OPEN = """Nothing specific triggered this check. Reminders, timers and the listed problems \
are handled separately: don't bring them up. Speak only about something unexpected that \
nothing above covers (for example something in the picture that shouldn't be there). If the \
cook is just working on the recipe, stay silent: answer {"say": false, "message": ""}."""

SCHEMA = {
    "type": "json_schema",
    "json_schema": {
        "name": "coach_line",
        "strict": True,
        "schema": {
            "type": "object",
            "properties": {"say": {"type": "boolean"}, "message": {"type": "string"}},
            "required": ["say", "message"],
        },
    },
}


class NarratorConfig(BaseModel):
    #: "llm": the model writes every line (templates as fallback). "templates": no model.
    mode: Literal["llm", "templates"] = "llm"
    #: Send the camera image (zones outlined) with the open checks. Signals are text-only.
    use_image: bool = True
    #: Images are shrunk to this width (vision tokens, i.e. time, grow with pixels).
    image_width: int = Field(448, ge=128, le=1920)
    #: Open check when the scene changes, at most this often (0 = never).
    watch_s: float = Field(30.0, ge=0)
    #: Open check after this long without saying anything (0 = never).
    idle_s: float = Field(45.0, ge=0)
    #: Optional remarks keep at least this gap to the last thing said.
    min_gap_s: float = Field(8.0, ge=0)
    #: Past this, a signal is said from its template instead.
    timeout_s: float = Field(8.0, gt=0, le=120)
    #: Open checks may take longer (they have an image, and nothing waits for them).
    open_timeout_s: float = Field(20.0, gt=0, le=120)


class NarratorConfigPatch(BaseModel):
    mode: Literal["llm", "templates"] | None = None
    use_image: bool | None = None
    watch_s: float | None = Field(None, ge=0)
    idle_s: float | None = Field(None, ge=0)
    min_gap_s: float | None = Field(None, ge=0)
    image_width: int | None = Field(None, ge=128, le=1920)
    timeout_s: float | None = Field(None, gt=0, le=120)
    open_timeout_s: float | None = Field(None, gt=0, le=120)


@dataclass
class NarratorContext:
    """What the narrator needs from the rest of the assistant, fetched for each request."""

    session: dict[str, Any]  # Coach.snapshot()
    scene: SceneState
    image_jpeg: bytes | None = None


@dataclass
class _Said:
    ts: float
    message: str


@dataclass
class Narrator:
    recipe: Recipe
    publish: Publish
    #: () → NarratorContext (with_image)
    context: Callable[[bool], NarratorContext]
    #: Feedback → is it still true? (warnings that resolved themselves are dropped)
    still_valid: Callable[[Feedback], bool] = lambda f: True
    #: () → the signals that will come next, to prepare lines for (Coach.upcoming)
    upcoming: Callable[[], list[Feedback]] = lambda: []
    url: str = "http://localhost:1234/v1"
    model: str = "qwen/qwen3.5-9b"
    config: NarratorConfig = field(default_factory=NarratorConfig)
    transport: httpx.BaseTransport | None = None

    def __post_init__(self) -> None:
        self._client = httpx.Client(transport=self.transport)
        self._lock = threading.Lock()
        self._wake = threading.Event()
        self._stop = threading.Event()
        self._threads: list[threading.Thread] = []
        #: One request at a time: overlapping requests slow each other down (shared GPU).
        self._llm = threading.Lock()
        self._pending: list[Feedback] = []
        self._said: deque[_Said] = deque(maxlen=8)
        self._changes: deque[tuple[float, str]] = deque(maxlen=12)
        self._last_scene: dict[str, dict[str, int]] | None = None
        self._scene_changed_at: float | None = None
        #: template message → the model's line for it, written ahead of time
        self._prepared: dict[str, str] = {}
        self._last_open: float = 0.0
        self._last_said: float = 0.0
        self._said_mono: float = 0.0
        # stats
        self.state = "idle"  # idle | thinking | error
        self.requests = 0
        self.fallbacks = 0
        self.last_error: str | None = None
        self.last_latency_ms: int | None = None
        self.last_prompt: str | None = None

    # -- inputs (any thread) ----------------------------------------------------------------

    def submit(self, feedback: list[Feedback]) -> None:
        """Signals from the coach: must be said."""
        if not feedback:
            return
        with self._lock:
            self._pending += feedback
        self._wake.set()

    def observe(self, scene: SceneState, now: float) -> None:
        """Every smoothed scene: keep a log of what moved where (for the model's context)."""
        where = _locations(scene)
        with self._lock:
            if self._last_scene is not None and where != self._last_scene:
                for change in _diff(self._last_scene, where, self.recipe):
                    self._changes.append((now, change))
                self._scene_changed_at = now
            self._last_scene = where
        self._wake.set()

    def reset(self) -> None:
        """New session: forget what was said and seen (prepared lines stay valid)."""
        with self._lock:
            self._said.clear()
            self._changes.clear()
            self._scene_changed_at = None
            self._last_open = self._last_said = 0.0

    def update_config(self, patch: NarratorConfigPatch) -> NarratorConfig:
        with self._lock:
            self.config = self.config.model_copy(update=patch.model_dump(exclude_none=True))
        return self.config

    def stats(self) -> dict[str, Any]:
        return {
            "mode": self.config.mode,
            "model": self.model if self.config.mode == "llm" else None,
            "state": self.state,
            "requests": self.requests,
            "fallbacks": self.fallbacks,
            "last_error": self.last_error,
            "last_latency_ms": self.last_latency_ms,
        }

    # -- thread -----------------------------------------------------------------------------

    def start(self) -> None:
        if self._threads:
            return
        for name, fn in (("narrator", self._run_signals), ("narrator-open", self._run_open)):
            t = threading.Thread(target=fn, name=name, daemon=True)
            t.start()
            self._threads.append(t)

    def stop(self, timeout: float = 5.0) -> None:
        self._stop.set()
        self._wake.set()
        for t in self._threads:
            t.join(timeout)
        self._threads = []

    def _run_signals(self) -> None:
        if self.config.mode == "llm":
            self._warm_up()
        while not self._stop.is_set():
            try:
                self.step_signals(time.time())
            except Exception:
                log.exception("narrator failed")
            self._wake.wait(0.25)
            self._wake.clear()

    def _run_open(self) -> None:
        while not self._stop.wait(0.5):
            try:
                self.step_open(time.time())
            except Exception:
                log.exception("narrator open check failed")

    def _warm_up(self) -> None:
        """Load the model and cache the system prompt, so the first line isn't the slow one."""
        try:
            self._client.post(
                f"{self.url.rstrip('/')}/chat/completions",
                json={
                    "model": self.model,
                    "messages": [
                        {"role": "system", "content": SYSTEM},
                        {"role": "user", "content": f"Recipe: {self.recipe.title}. Say hi."},
                    ],
                    "max_tokens": 1,
                    "reasoning_effort": "none",
                },
                timeout=60,
            )
        except Exception as e:
            log.info("narrator warm-up failed (model not reachable?): %s", e)

    # -- one round --------------------------------------------------------------------------

    def step(self, now: float) -> None:
        """Both rounds, one after the other (for tests)."""
        self.step_signals(now)
        self.step_open(now)

    def step_signals(self, now: float) -> None:
        with self._lock:
            pending, self._pending = self._pending, []
            cfg = self.config
        if pending:
            self._say_signals(pending, cfg, now)

    def step_prepare(self, now: float) -> bool:
        """Write the next step announcement ahead of time. True if it asked the model."""
        with self._lock:
            cfg = self.config
            busy = bool(self._pending)
        if cfg.mode != "llm" or busy:
            return False
        upcoming = self.upcoming()
        wanted = {f.message for f in upcoming}
        with self._lock:
            for key in list(self._prepared):
                if key not in wanted:
                    del self._prepared[key]
            todo = [f for f in upcoming if f.message not in self._prepared]
        if not todo:
            return False
        f = todo[0]
        # Only what's needed (no live situation: the model mixed up current and next).
        index = next(i for i, s in enumerate(self.recipe.steps) if s.id == f.step_id)
        step = self.recipe.steps[index]
        if index == 0:
            task = PREPARE_FIRST.format(instruction=step.instruction)
        else:
            done = self.recipe.steps[index - 1].instruction
            task = PREPARE_NEXT.format(done=done, instruction=step.instruction)
        line = self._ask(None, task, cfg, now, must=True)
        if line:
            with self._lock:
                self._prepared[f.message] = line
            log.info("narrator: prepared %r", line)
        return True

    def step_open(self, now: float) -> None:
        if self.step_prepare(now):
            return  # one request per round; open checks come after
        with self._lock:
            cfg = self.config
            open_checks = cfg.mode == "llm" and cfg.use_image  # text-only: nothing to add
            why = self._open_reason(now, cfg) if open_checks and not self._pending else None
            if why:
                self._last_open = now
        if not why:
            return
        ctx = self.context(cfg.use_image)
        if ctx.session.get("state") != "cooking":
            return
        asked_at = time.monotonic()
        answer = self._ask(
            ctx, OPEN + f"\n(Reason for this check: {why}.)", cfg, now, image=cfg.use_image
        )
        with self._lock:
            # Something was said while the model was thinking: this answer didn't know.
            stale = self._said_mono > asked_at or bool(self._pending)
        if answer and not stale and not self._repeats(answer, now):
            self._speak(answer, "remark", None, "llm", now)

    def _open_reason(self, now: float, cfg: NarratorConfig) -> str | None:
        if now - self._last_said < cfg.min_gap_s:
            return None
        changed = self._scene_changed_at
        if cfg.watch_s and changed and changed > self._last_open and now - self._last_open >= cfg.watch_s:
            return "the scene changed"
        quiet = now - max(self._last_said, self._last_open)
        if cfg.idle_s and quiet >= cfg.idle_s:
            return f"nothing was said for {round(quiet)} seconds"
        return None

    def _say_signals(self, pending: list[Feedback], cfg: NarratorConfig, now: float) -> None:
        # Only the latest step announcement matters (a quick double step); drop warnings that
        # fixed themselves.
        instructions = [f for f in pending if f.kind == "instruction"]
        signals = [
            f
            for f in pending
            if (f.kind != "instruction" or f is instructions[-1]) and self.still_valid(f)
        ]
        if not signals:
            return
        template = " ".join(f.message for f in signals)
        kind = _main_kind(signals)
        step_id = signals[-1].step_id
        if cfg.mode != "llm" or all(f.kind == "stopped" for f in signals):
            self._speak(template, kind, step_id, "template", now)
            return
        if len(signals) == 1:
            with self._lock:
                prepared = self._prepared.pop(signals[0].message, None)
            if prepared:
                self._speak(prepared, kind, step_id, "llm", now, prepared=True)
                return
        ctx = self.context(False)  # text only: signals must be quick
        facts = "\n".join(f"- [{f.kind}] {f.message}" for f in signals)
        answer = self._ask(ctx, f"{MUST}\n{facts}", cfg, now, must=True)
        # Re-check after the wait: a warning may have resolved while the model was writing.
        signals = [f for f in signals if self.still_valid(f)]
        if not signals:
            return
        if answer and self._repeats(answer, now):
            log.info("narrator: model repeated itself, using the template: %r", answer)
            answer = None
        if answer:
            self._speak(answer, kind, step_id, "llm", now)
        else:
            self.fallbacks += 1
            self._speak(" ".join(f.message for f in signals), kind, step_id, "template", now)

    def _repeats(self, message: str, now: float, window_s: float = 90.0) -> bool:
        """Is this (nearly) something said in the last `window_s`?"""
        def norm(text: str) -> str:
            return re.sub(r"[^a-z ]", "", text.lower())

        with self._lock:
            recent = [x.message for x in self._said if now - x.ts <= window_s]
        return any(SequenceMatcher(None, norm(message), norm(r)).ratio() >= 0.8 for r in recent)

    def _speak(
        self,
        message: str,
        kind: str,
        step_id: str | None,
        source: str,
        now: float,
        prepared: bool = False,
    ) -> None:
        with self._lock:
            self._said.append(_Said(now, message))
            self._last_said = now
            self._said_mono = time.monotonic()
        log.info("coach (%s, %s): %s", kind, source, message)
        self.publish(
            "feedback",
            {
                "kind": kind,
                "message": message,
                "step_id": step_id,
                "speak": True,
                "source": source,
                "prepared": prepared,
                "latency_ms": 0 if prepared else self.last_latency_ms if source == "llm" else None,
            },
        )

    # -- the model --------------------------------------------------------------------------

    def _ask(
        self,
        ctx: NarratorContext | None,
        task: str,
        cfg: NarratorConfig,
        now: float,
        must: bool = False,
        image: bool = False,
    ) -> str | None:
        """The model's line, or None (declined, failed, timed out). Without `ctx`: the recipe
        and the task only."""
        jpeg = _shrink(ctx.image_jpeg, cfg.image_width) if ctx and image and ctx.image_jpeg else None
        situation = self._prompt(ctx, now, with_image=jpeg is not None) if ctx else self._static_prompt()
        prompt = situation + "\n\n" + task
        self.last_prompt = prompt
        content: list[dict[str, Any]] = [{"type": "text", "text": prompt}]
        if jpeg:
            b64 = base64.b64encode(jpeg).decode()
            content.append({"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{b64}"}})
        body = {
            "model": self.model,
            "messages": [{"role": "system", "content": SYSTEM}, {"role": "user", "content": content}],
            "temperature": 0.7,
            "max_tokens": 150,
            "reasoning_effort": "none",  # no thinking: seconds, not minutes
            "response_format": SCHEMA,
        }
        t0 = time.perf_counter()
        budget = cfg.timeout_s if must else cfg.open_timeout_s
        # A signal waits for an open check in flight (they're short), within its budget.
        if not self._llm.acquire(timeout=budget if must else 0.01):
            log.info("narrator: %s request skipped: model busy", "signal" if must else "open")
            return None
        self.state = "thinking"
        self.requests += 1
        try:
            timeout = max(0.5, budget - (time.perf_counter() - t0))
            r = self._client.post(
                f"{self.url.rstrip('/')}/chat/completions", json=body, timeout=timeout
            )
            r.raise_for_status()
            message = r.json()["choices"][0]["message"]
            raw = message.get("content") or message.get("reasoning_content") or ""
        except Exception as e:
            self.state = "error"
            log.info("narrator: %s request failed after %.1f s", "signal" if must else "open",
                     time.perf_counter() - t0)
            error = f"{type(e).__name__}: {e}"[:200]
            if error != self.last_error:
                log.warning("narrator LLM failed: %s", error)
            self.last_error = error
            return None
        finally:
            self._llm.release()
        self.last_latency_ms = round((time.perf_counter() - t0) * 1000)
        log.info("narrator: %s request %.1f s%s", "signal" if must else "open",
                 self.last_latency_ms / 1000, " (image)" if jpeg else "")
        self.state, self.last_error = "idle", None
        say, line = _parse(raw)
        if must and line:
            return line  # a signal is said even if the model thought it needn't be
        return line if say else None

    def _static_prompt(self) -> str:
        """The recipe: never changes, so it goes first and the model server can reuse its
        work on it (prefix cache). Everything that changes comes after it."""
        lines = [f"Recipe: {self.recipe.title}."]
        if self.recipe.description.strip():
            lines.append(self.recipe.description.strip())
        lines.append("Steps:")
        for i, step in enumerate(self.recipe.steps, 1):
            text = f"{i}. {step.instruction}"
            if step.done_when:
                text += f" (Done when: {step.done_when})"
            lines.append(text)
        lines.append("Zones: " + "; ".join(f"{z.name} = {z.spoken_place}" for z in self.recipe.zones))
        return "\n".join(lines)

    def _prompt(self, ctx: NarratorContext, now: float, with_image: bool = False) -> str:
        s = ctx.session
        started = s.get("started_at")
        lines = [self._static_prompt(), "", "NOW"]
        if started:
            lines.append(f"Cooking for {_mmss(now - started)}.")
        plan = {p["id"]: p for p in s.get("plan", [])}
        done = []
        for i, step in enumerate(self.recipe.steps, 1):
            p = plan.get(step.id, {})
            status = p.get("status")
            if status == "done":
                at = p.get("completed_at")
                done.append(f"{i} (at {_mmss(at - started)})" if at and started else str(i))
            elif status == "current":
                tag = f"Current step: {i}"
                if s.get("baseline"):
                    tag += f", on it for {_mmss(now - s['baseline'])}"
                start, end = p.get("expected_start"), p.get("expected_end")
                if start and start > now:
                    tag += f", must wait {round(start - now)} s for a timer first"
                elif end:
                    tag += (
                        f", {round(now - end)} s behind schedule"
                        if now > end
                        else f", expected done in {round(end - now)} s"
                    )
                lines.append(tag + ".")
        if done:
            lines.append("Steps done: " + ", ".join(done) + ".")
        if s.get("state") == "finished":
            lines.append("The recipe is finished.")

        timers = s.get("timers", [])
        for t in timers:
            left = max(0, round(t["ends_at"] - now))
            lines.append(
                f"Timer: {', '.join(t['items'])} {self._place(t['zone'])}, "
                f"{left} s left of {round(t['duration_s'])} s."
            )

        guide = s.get("guidance") or {}
        if guide:
            lines.append("BY THE RECIPE, RIGHT NOW:")
            for key, label in (
                ("do_now", "Do now (still missing)"),
                ("done_now", "Already done for this step"),
                ("fine_to_start", "Allowed already, optional (next step; don't insist)"),
                ("stay_put", "Must stay where they are"),
                ("later", "Not needed yet (later steps)"),
            ):
                if guide.get(key):
                    lines.append(f"- {label}: {'; '.join(guide[key])}")
            lines.append(f"- Problems: {'; '.join(guide.get('problems') or []) or 'none'}")

        lines.append("Where things are:")
        sc = ctx.scene
        for z in self.recipe.zones:
            lines.append(f"- {z.spoken_place}: {_items(sc.zones.get(z.id, {}))}")
        lines.append(f"- elsewhere: {_items(sc.elsewhere)}")
        lines.append(f"- hands visible: {sc.hands}")

        with self._lock:
            changes = [(t, c) for t, c in self._changes if now - t <= 90]
            said = [x for x in self._said if now - x.ts <= 180]
        if changes:
            lines.append("Recent changes:")
            lines += [f"- {round(now - t)} s ago: {c}" for t, c in changes[-5:]]
        if said:
            lines.append("You said recently:")
            lines += [f'- {round(now - x.ts)} s ago: "{x.message}"' for x in said[-4:]]
        if with_image:
            lines.append("The image is the camera view now, with the zones outlined and labelled.")
        return "\n".join(lines)

    def _place(self, zone_id: str) -> str:
        zone = self.recipe.zone(zone_id)
        return zone.spoken_place if zone else f"in {zone_id}"


# -- helpers --------------------------------------------------------------------------------


def _shrink(jpeg: bytes, width: int) -> bytes:
    img = cv2.imdecode(np.frombuffer(jpeg, np.uint8), cv2.IMREAD_COLOR)
    if img is None or img.shape[1] <= width:
        return jpeg
    h = round(img.shape[0] * width / img.shape[1])
    small = cv2.resize(img, (width, h), interpolation=cv2.INTER_AREA)
    ok, buf = cv2.imencode(".jpg", small, [cv2.IMWRITE_JPEG_QUALITY, 85])
    return buf.tobytes() if ok else jpeg


def _locations(scene: SceneState) -> dict[str, dict[str, int]]:
    return {**{z: dict(i) for z, i in scene.zones.items()}, "": dict(scene.elsewhere)}


def _diff(before: dict, after: dict, recipe: Recipe) -> list[str]:
    """What changed, as sentences: "carrot left the cutting board, now in the frying pan"."""
    def place(zone_id: str) -> str:
        if not zone_id:
            return "elsewhere on the table"
        zone = recipe.zone(zone_id)
        return zone.spoken_place.split(" ", 1)[-1] if zone else zone_id

    items = {i for where in (before, after) for z in where.values() for i in z}
    out = []
    for item in sorted(items):
        gone = [z for z in before if before[z].get(item, 0) > after.get(z, {}).get(item, 0)]
        came = [z for z in after if after[z].get(item, 0) > before.get(z, {}).get(item, 0)]
        if gone and came:
            out.append(f"{item} moved from {place(gone[0])} to {place(came[0])}")
        elif came:
            out.append(f"{item} appeared at {place(came[0])}")
        elif gone:
            out.append(f"{item} disappeared from {place(gone[0])}")
    return out


def _items(items: dict[str, int]) -> str:
    return ", ".join(f"{n} {k}" if n > 1 else k for k, n in sorted(items.items())) or "nothing"


def _main_kind(signals: list[Feedback]) -> str:
    order = ["warning", "timer", "instruction", "reminder", "done", "stopped"]
    kinds = {f.kind for f in signals}
    return next((k for k in order if k in kinds), signals[-1].kind)


def _parse(raw: str) -> tuple[bool, str]:
    """(say, message) from the model's answer; tolerant of code fences and plain text."""
    text = re.sub(r"^```(?:json)?|```$", "", raw.strip(), flags=re.M).strip()
    try:
        data = json.loads(text)
        say, message = bool(data.get("say")), str(data.get("message") or "")
    except (ValueError, AttributeError):
        match = re.search(r"\{.*\}", text, re.S)
        if match:
            return _parse(match.group(0))
        say, message = bool(text), text
    message = re.sub(r"[*_#`]", "", message).strip().strip('"').strip()
    return say and bool(message), message[:400]


def _mmss(seconds: float) -> str:
    s = max(0, round(seconds))
    return f"{s // 60}:{s % 60:02d}"
