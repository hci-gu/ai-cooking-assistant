"""The coach: guides a cooking session out loud.

Press start, and the coach follows the cook through the recipe:

- **Instructions**: says each step when it becomes current ("Next: ...").
- **Timers**: a step with `duration_s` (fry for 20 s) starts a timer when it's done. Moving
  those items on before it's up is a warning; when it's up, the coach says so.
- **Deviations**: compares the scene with where the recipe says things should be *now*:
  - an ingredient in a zone it doesn't belong in yet ("not yet: the broccoli goes in the
    frying pan later"),
  - something already placed taken away again ("put the carrots back in the frying pan").
  The current *and* the next step's moves are allowed, so a cook who is a little ahead of
  the step tracker isn't told off. A deviation must last `deviation_s` before it's said
  (`moving_s` for missing / moved-too-early: an item in the cook's hand on its way is neither)
  (hands cover things, cards are carried across), and isn't repeated within `repeat_s`.
- **Reminders**: each step has an expected time (`expected_s`). Past it, the coach says what
  is still missing ("still waiting for one more carrot on the cutting board").

**Re-baselining.** The schedule is a plan, not a deadline from the start: every time a step
is done, the remaining steps are re-planned from that moment. Being slow on one step never
makes the coach nag about the next ones; each is judged from when it became the cook's turn
(or when the timer that blocks it runs out).

Pure logic with an injected clock (`now`), so it can be tested without waiting. The
reasoning worker calls `update` a few times a second; which step the cook is on comes from
the reasoner (forward-only), where things are from the scene tracker.
"""

from __future__ import annotations

import re
import threading
import time
from dataclasses import dataclass, field
from typing import Any

from .reasoning import FINISHED
from .recipes import Recipe, Step
from .scene import SceneState

NUMBERS = ["zero", "one", "two", "three", "four", "five", "six"]

IDLE, COOKING, FINISHED_STATE = "idle", "cooking", "finished"


@dataclass
class Feedback:
    #: instruction | warning | reminder | timer | done | stopped
    kind: str
    message: str
    step_id: str | None = None
    #: warnings: the deviations it is about, (kind, item, zone), to check it's still true
    keys: tuple = ()

    def as_dict(self) -> dict[str, Any]:
        return {"kind": self.kind, "message": self.message, "step_id": self.step_id, "speak": True}


@dataclass
class Timer:
    step_id: str
    #: item → (zone id, count) that must stay put until `ends_at`
    items: dict[str, tuple[str, int]]
    duration_s: float
    ends_at: float


@dataclass
class _Deviation:
    kind: str  # ahead | early | missing
    item: str
    zone: str
    count: int = 1
    seconds_left: int = 0


@dataclass
class Coach:
    recipe: Recipe
    #: Expected time for a step without `expected_s`.
    default_step_s: float = 60.0
    #: A deviation must be seen this long before it's said.
    deviation_s: float = 4.0
    #: ...for "missing" and "moved too early": things in the cook's hands are neither here
    #: nor there while being moved, so give it longer.
    moving_s: float = 7.0
    #: Don't repeat the same warning more often than this.
    repeat_s: float = 20.0
    #: Reminders: first this long after the expected time, then every max(this, expected_s).
    reminder_grace_s: float = 5.0
    reminder_every_s: float = 30.0

    state: str = IDLE
    started_at: float | None = None
    finished_at: float | None = None
    index: int = 0  # current step; len(steps) = finished
    #: When the current step became the cook's turn: the baseline the schedule is planned from.
    baseline: float | None = None
    completed_at: dict[str, float] = field(default_factory=dict)
    timers: list[Timer] = field(default_factory=list)
    #: Bumped on every change the UI should see.
    version: int = 0
    _first_seen: dict[tuple, float] = field(default_factory=dict)
    _last_said: dict[tuple, float] = field(default_factory=dict)
    _active: list[_Deviation] = field(default_factory=list)
    _next_reminder: float | None = None
    _lock: threading.RLock = field(default_factory=threading.RLock)

    @property
    def steps(self) -> list[Step]:
        return self.recipe.steps

    # -- control ---------------------------------------------------------------------------

    def start(self, now: float) -> list[Feedback]:
        with self._lock:
            self.state = COOKING
            self.started_at, self.finished_at = now, None
            self.index, self.baseline = 0, now
            self.completed_at.clear()
            self.timers.clear()
            self._reset_step_tracking()
            self._next_reminder = self._expected_end(0, now) + self.reminder_grace_s
            self.version += 1
            first = self.steps[0]
            return [
                Feedback(
                    "instruction",
                    f"Let's make {self._title}. First: {first.instruction}",
                    first.id,
                )
            ]

    def stop(self, now: float) -> list[Feedback]:
        with self._lock:
            if self.state == IDLE:
                return []
            self.state = IDLE
            self.timers.clear()
            self._reset_step_tracking()
            self.version += 1
            return [Feedback("stopped", "Stopped cooking.")]

    # -- the loop --------------------------------------------------------------------------

    def update(self, now: float, scene: SceneState, current_step: str | None) -> list[Feedback]:
        """Call often (a few times a second). Returns what to say now."""
        with self._lock:
            if self.state != COOKING:
                return []
            out: list[Feedback] = []
            index = self._index_of(current_step)
            if index is not None and index > self.index:
                out += self._advance(now, index)
                if self.state != COOKING:
                    return out
            out += self._check_timers(now)
            warnings = self._check_deviations(now, scene)
            out += warnings
            if not self._active:
                out += self._check_reminder(now, scene)
            return out

    # -- progress --------------------------------------------------------------------------

    def _index_of(self, step_id: str | None) -> int | None:
        if step_id == FINISHED:
            return len(self.steps)
        return next((i for i, s in enumerate(self.steps) if s.id == step_id), None)

    def _advance(self, now: float, index: int) -> list[Feedback]:
        for step in self.steps[self.index : index]:
            self.completed_at[step.id] = now
            if step.duration_s and step.expect:
                items = {e.item: (e.zone, e.count) for e in step.expect}
                self.timers.append(Timer(step.id, items, step.duration_s, now + step.duration_s))
        # New baseline: the rest of the recipe is planned from here. (Deviation tracking
        # carries over: a spare card left on the plate isn't re-announced every step.)
        self.index, self.baseline = index, now
        self.version += 1

        if index >= len(self.steps):
            self.state = FINISHED_STATE
            self.finished_at = now
            self.timers.clear()
            total = _clock(now - (self.started_at or now))
            return [Feedback("done", f"All done! {self._title} is ready, in {total}.")]

        step = self.steps[index]
        self._next_reminder = self._expected_end(index, now) + self.reminder_grace_s
        wait = self._blocked_until(index) - now
        if wait >= 2:
            message = f"Next, in {round(wait)} seconds: {step.instruction}"
        else:
            message = f"Next: {step.instruction}"
        return [Feedback("instruction", message, step.id)]

    def _reset_step_tracking(self) -> None:
        self._first_seen.clear()
        self._last_said.clear()
        self._active = []

    # -- schedule --------------------------------------------------------------------------

    def _blocks(self, earlier: Step, later: Step) -> bool:
        """`later` moves items that `earlier` must leave alone for its duration."""
        if not earlier.duration_s:
            return False
        held = {e.item: e.zone for e in earlier.expect}
        return any(e.item in held and e.zone != held[e.item] for e in later.expect)

    def _blocked_until(self, index: int) -> float:
        """When the current step can start: its baseline, or later if a timer blocks it."""
        start = self.baseline or 0.0
        for timer in self.timers:
            done_step = next(s for s in self.steps if s.id == timer.step_id)
            if self._blocks(done_step, self.steps[index]):
                start = max(start, timer.ends_at)
        return start

    def _expected_s(self, step: Step) -> float:
        return step.expected_s if step.expected_s is not None else self.default_step_s

    def _expected_end(self, index: int, now: float) -> float:
        return self._blocked_until(index) + self._expected_s(self.steps[index])

    def plan(self, now: float) -> list[dict[str, Any]]:
        """Every step: done (when), current or upcoming (expected start/end), re-planned
        from the current baseline."""
        out: list[dict[str, Any]] = []
        hold_end: dict[int, float] = {}  # step index → its timer's end
        prev_end = self.baseline or now
        for i, step in enumerate(self.steps):
            if i < self.index or self.state == FINISHED_STATE:
                done = self.completed_at.get(step.id)
                if done is not None and step.duration_s:
                    hold_end[i] = done + step.duration_s
                out.append({"id": step.id, "status": "done", "completed_at": done})
                continue
            if i == self.index:
                start = self._blocked_until(i)
            else:
                blocked = [hold_end[j] for j in hold_end if self._blocks(self.steps[j], step)]
                start = max([prev_end, *blocked])
            end = start + self._expected_s(step)
            if step.duration_s:
                hold_end[i] = end + step.duration_s
            out.append(
                {
                    "id": step.id,
                    "status": "current" if i == self.index else "upcoming",
                    "expected_start": round(start, 2),
                    "expected_end": round(end, 2),
                    "expected_s": self._expected_s(step),
                }
            )
            prev_end = end
        return out

    # -- timers ----------------------------------------------------------------------------

    def _check_timers(self, now: float) -> list[Feedback]:
        out: list[Feedback] = []
        for timer in [t for t in self.timers if now >= t.ends_at]:
            self.timers.remove(timer)
            self.version += 1
            current = self.steps[self.index]
            done_step = next(s for s in self.steps if s.id == timer.step_id)
            # The last timer holding up the current step says what to do now.
            if self._blocks(done_step, current) and self._blocked_until(self.index) <= now:
                message = f"Time's up. Now: {current.instruction}"
            else:
                items = _join([self._the(item, n) for item, (_, n) in timer.items.items()])
                message = f"Time's up: {round(timer.duration_s)} seconds for {items}."
            out.append(Feedback("timer", message, timer.step_id))
        return out

    def _held(self, item: str, now: float) -> Timer | None:
        return next((t for t in self.timers if item in t.items and now < t.ends_at), None)

    # -- deviations ------------------------------------------------------------------------

    def _placement(self) -> dict[str, tuple[str, int]]:
        """Where the done steps put each item: item → (zone, count)."""
        placed: dict[str, tuple[str, int]] = {}
        for step in self.steps[: self.index]:
            for e in step.expect:
                placed[e.item] = (e.zone, e.count)
        return placed

    def _deviations(self, now: float, scene: SceneState) -> list[_Deviation]:
        rank = self.recipe.zone_rank
        placed = self._placement()
        allowed: dict[str, int] = {item: rank(zone) for item, (zone, _) in placed.items()}
        for step in self.steps[self.index : self.index + 2]:  # current + next
            for e in step.expect:
                allowed[e.item] = max(allowed.get(e.item, 0), rank(e.zone))

        found: list[_Deviation] = []
        for zone_id, items in scene.zones.items():
            for item, n in items.items():
                if n > 0 and rank(zone_id) > allowed.get(item, 0):
                    found.append(_Deviation("ahead", item, zone_id, n))
        for item, (zone_id, need) in placed.items():
            timer = self._held(item, now)
            if timer:  # must stay exactly where it is until the timer is up
                have = scene.zones.get(zone_id, {}).get(item, 0)
            else:  # moving it on to a later zone is fine
                have = sum(
                    n.get(item, 0) for z, n in scene.zones.items() if rank(z) >= rank(zone_id)
                )
            if have < need:
                if timer:
                    left = max(1, round(timer.ends_at - now))
                    found.append(_Deviation("early", item, zone_id, need - have, left))
                else:
                    found.append(_Deviation("missing", item, zone_id, need - have))
        return found

    def _check_deviations(self, now: float, scene: SceneState) -> list[Feedback]:
        found = {(d.kind, d.item, d.zone): d for d in self._deviations(now, scene)}
        for key in list(self._first_seen):
            if key not in found:
                del self._first_seen[key]
        for key in found:
            self._first_seen.setdefault(key, now)
        active = [
            d
            for k, d in found.items()
            if now - self._first_seen[k]
            >= (self.deviation_s if d.kind == "ahead" else self.moving_s)
        ]
        if [(d.kind, d.item, d.zone) for d in active] != [
            (d.kind, d.item, d.zone) for d in self._active
        ]:
            self.version += 1
        self._active = active

        due = [
            d
            for d in active
            if now - self._last_said.get((d.kind, d.item, d.zone), -1e9) >= self.repeat_s
        ]
        groups: dict[tuple[str, str], list[_Deviation]] = {}
        for d in due:
            groups.setdefault((d.kind, d.zone), []).append(d)
            self._last_said[(d.kind, d.item, d.zone)] = now
        out = []
        current = self.steps[self.index].id
        for (kind, zone_id), devs in groups.items():
            keys = tuple((d.kind, d.item, d.zone) for d in devs)
            place = self._place(zone_id)
            if kind == "ahead":
                items = _join([self._the(d.item, d.count) for d in devs])
                message = f"Not yet: {items} {_be(devs)} not supposed to go {place} until later."
            elif kind == "early":
                items = _join([self._the(d.item, d.count) for d in devs])
                left = max(d.seconds_left for d in devs)
                message = f"Put {items} back {place}: {left} more seconds."
            else:
                items = _join([self._the(d.item, d.count) for d in devs])
                message = f"{items[0].upper()}{items[1:]} should still be {place}."
            out.append(Feedback("warning", message, current, keys))
        return out

    # -- reminders -------------------------------------------------------------------------

    def _missing(self, scene: SceneState) -> dict[str, list[str]]:
        """Current step: zone → what is still missing there ("one more carrot")."""
        rank = self.recipe.zone_rank
        out: dict[str, list[str]] = {}
        for e in self.steps[self.index].expect:
            have = sum(n.get(e.item, 0) for z, n in scene.zones.items() if rank(z) >= rank(e.zone))
            missing = e.count - have
            if missing <= 0:
                continue
            if have == 0:
                phrase = self._the(e.item, e.count, all_of=True)
            else:
                phrase = f"{_number(missing)} more {_plural(e.item, missing)}"
            out.setdefault(e.zone, []).append(phrase)
        return out

    def _check_reminder(self, now: float, scene: SceneState) -> list[Feedback]:
        if self._next_reminder is None or now < self._next_reminder:
            return []
        step = self.steps[self.index]
        self._next_reminder = now + max(self.reminder_every_s, self._expected_s(step))
        missing = self._missing(scene)
        if not missing:
            return []  # looks done: the step tracker just hasn't caught up yet
        parts = [f"{_join(things)} {self._place(zone)}" for zone, things in missing.items()]
        return [Feedback("reminder", f"Still waiting for {_join(parts)}.", step.id)]

    # -- words -----------------------------------------------------------------------------

    @property
    def _title(self) -> str:
        """The title as said out loud: without "(debug)" and the like."""
        return re.sub(r"\s*\(.*?\)", "", self.recipe.title).strip()

    def _place(self, zone_id: str) -> str:
        zone = self.recipe.zone(zone_id)
        return zone.spoken_place if zone else f"in {zone_id}"

    @staticmethod
    def _the(item: str, n: int, all_of: bool = False) -> str:
        if n == 1:
            return f"the {item}"
        if n == 2 and all_of:
            return f"both {_plural(item, n)}"
        return f"{_number(n)} {_plural(item, n)}" if all_of else f"the {_plural(item, n)}"

    def upcoming(self) -> list[Feedback]:
        """The step announcement that will be made next, if it can be known now (so the
        narrator can write it ahead of time). Same text as the real signal will have."""
        with self._lock:
            if self.state != COOKING:
                first = self.steps[0]
                return [
                    Feedback(
                        "instruction",
                        f"Let's make {self._title}. First: {first.instruction}",
                        first.id,
                    )
                ]
            nxt = self.index + 1
            if nxt >= len(self.steps):
                return []
            # (If a timer will hold the next step up, the line will say "in N seconds": not
            # predictable, so not prepared.)
            running = [next(s for s in self.steps if s.id == t.step_id) for t in self.timers]
            current = self.steps[self.index]  # starts its own timer when done
            if any(self._blocks(s, self.steps[nxt]) for s in [*running, current]):
                return []
            step = self.steps[nxt]
            return [Feedback("instruction", f"Next: {step.instruction}", step.id)]

    def guidance(self, scene: SceneState | None = None) -> dict[str, list[str]]:
        """What the recipe allows right now, in words, so a language model phrasing the
        coach's lines doesn't invent its own rules. Empty unless cooking. With the scene,
        "do_now" is only what's still missing (and "done_now" what's already there)."""
        with self._lock:
            if self.state != COOKING:
                return {}
            current = self.steps[self.index]
            nxt = self.steps[self.index + 1] if self.index + 1 < len(self.steps) else None

            def where(items) -> list[str]:
                return [f"{self._the(i, n, all_of=True)} {self._place(z)}" for i, (z, n) in items]

            now_items = [(e.item, (e.zone, e.count)) for e in current.expect]
            next_items = [(e.item, (e.zone, e.count)) for e in nxt.expect] if nxt else []
            moving = {i for i, _ in now_items + next_items}
            keep = []
            for item, (zone, n) in self._placement().items():
                if item in moving:
                    continue
                text = f"{self._the(item, n, all_of=True)} {self._place(zone)}"
                timer = next((t for t in self.timers if item in t.items), None)
                if timer:
                    text += f" (timer: {max(0, round(timer.ends_at - time.time()))} s left)"
                keep.append(text)
            placed = set(self._placement()) | moving
            later = [i.name for i in self.recipe.ingredients if i.name not in placed]
            problems = []
            for d in self._active:
                thing = self._the(d.item, d.count)
                place = self._place(d.zone)
                problems.append(
                    f"{thing} {place} too soon (belongs to a later step)"
                    if d.kind == "ahead"
                    else f"{thing} taken out of {place.split(' ', 1)[-1]} before the timer was up"
                    if d.kind == "early"
                    else f"{thing} missing from {place.split(' ', 1)[-1]}"
                )
            do_now, done_now = where(now_items), []
            if scene is not None:
                missing = self._missing(scene)
                do_now = [f"{_join(things)} {self._place(z)}" for z, things in missing.items()]
                missing_items = {e.item for e in current.expect if any(
                    e.item in t for things in missing.values() for t in things)}
                done_now = where([(i, zn) for i, zn in now_items if i not in missing_items])
            return {
                "do_now": do_now,
                "done_now": done_now,
                "fine_to_start": where(next_items),
                "stay_put": keep,
                "later": later,
                "problems": problems,
            }

    def still_valid(self, feedback: Feedback) -> bool:
        """Is this still worth saying? (The narrator asks after waiting for its model.)"""
        with self._lock:
            if feedback.kind in ("done", "stopped"):
                return True
            if self.state != COOKING:
                return False
            if feedback.kind == "warning":  # still seen right now?
                return any(k in self._first_seen for k in feedback.keys)
            if feedback.kind in ("instruction", "reminder"):  # still the current step?
                return feedback.step_id == self.steps[self.index].id
            return True

    # -- for the UI ------------------------------------------------------------------------

    def snapshot(self, now: float, scene: SceneState | None = None) -> dict[str, Any]:
        with self._lock:
            plan = self.plan(now) if self.state != IDLE else []
            current = next((p for p in plan if p["status"] == "current"), None)
            return {
                "state": self.state,
                "now": now,
                "started_at": self.started_at,
                "finished_at": self.finished_at,
                "current_step": (
                    self.steps[self.index].id if self.index < len(self.steps) else FINISHED
                ),
                "baseline": self.baseline,
                "expected_end": current["expected_end"] if current else None,
                "plan": plan,
                "timers": [
                    {
                        "step_id": t.step_id,
                        "items": list(t.items),
                        "zone": next(iter(t.items.values()))[0],
                        "duration_s": t.duration_s,
                        "ends_at": t.ends_at,
                    }
                    for t in self.timers
                ],
                "deviations": [
                    {"kind": d.kind, "item": d.item, "zone": d.zone, "count": d.count}
                    for d in self._active
                ],
                "guidance": self.guidance(scene),
            }


def _plural(item: str, n: int) -> str:
    if n == 1 or item.endswith("s") or item in {"broccoli"}:
        return item
    return item + ("es" if item.endswith("o") else "s")


def _number(n: int) -> str:
    return NUMBERS[n] if 0 <= n < len(NUMBERS) else str(n)


def _join(parts: list[str]) -> str:
    return parts[0] if len(parts) == 1 else ", ".join(parts[:-1]) + " and " + parts[-1]


def _be(devs: list[_Deviation]) -> str:
    return "is" if len(devs) == 1 and devs[0].count == 1 else "are"


def _clock(seconds: float) -> str:
    m, s = divmod(round(seconds), 60)
    return f"{m} minutes {s} seconds" if m else f"{s} seconds"
