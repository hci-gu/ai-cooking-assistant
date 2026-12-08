"""Kev decision model (github.com/jaredpalmer/kev) as the step judge.

Kev doesn't generate text: given a document (`state`) and typed questions, it returns a
calibrated probability per answer in one forward pass. That avoids what made chat models
unreliable here: no JSON to break, no thinking to run away, and the same input always gives
the same answer.

Per assessment we send the scene summary as the state and one yes/no (`noul`) question per
recipe step. Kev caches the state, so extra questions are cheap. Like the llm backend, *we*
keep the progress (forward-only state machine); only the current and next step's
probabilities move it. The rest are there for the debug view.

Question wording, measured on the debug recipe (judgements the state machine actually makes):
- step has `done_when` → 'Is this statement true right now? "<done_when>"': 19/19
- no `done_when` → 'Instruction: "..." Has this already been done, judging by where the
  items are now?': 18-19/19
- adding both into one question: 14/19 (worse), so we don't.

Run the server (in a checkout of the kev repo):
    uv run --extra serve python -m kev.serve --run jaredpalmer/kev-4b --port 8009
"""

from __future__ import annotations

import time
from typing import Any

import httpx

from ..recipes import Step
from . import FINISHED, Assessment, ReasoningContext, progress_of

DEFAULT_URL = "http://127.0.0.1:8009"

STATE_INTRO = (
    "An overhead camera watches a table while someone cooks. The table has zones, each "
    "marked by an object. Object detection reports which items are in which zone right now."
)


def build_state(ctx: ReasoningContext) -> str:
    return f"{STATE_INTRO}\n\n{ctx.scene.describe(ctx.recipe)}"


def step_question(step: Step) -> dict[str, Any]:
    if step.done_when:
        text = f'Is this statement true right now? "{step.done_when}"'
    else:
        text = (
            f'Instruction: "{step.instruction}" '
            "Has this already been done, judging by where the items are now?"
        )
    return {"type": "noul", "instructions": text}


class KevReasoner:
    name = "kev"

    def __init__(
        self,
        url: str = DEFAULT_URL,
        model: str = "kev-latest",
        threshold: float = 0.5,
        skip_threshold: float = 0.7,
        timeout_s: float = 30.0,
        transport: httpx.BaseTransport | None = None,
    ) -> None:
        self.url = url.rstrip("/")
        self.model = model
        self.threshold = threshold
        # Jumping past the current step on the next step's evidence alone needs more certainty.
        self.skip_threshold = skip_threshold
        self._client = httpx.Client(timeout=timeout_s, transport=transport)
        self._debug: dict[str, Any] = {}

    def assess(self, ctx: ReasoningContext) -> Assessment:
        steps = ctx.recipe.steps
        step_ids = [s.id for s in steps]
        _, current = progress_of(ctx)
        if current == FINISHED:
            self._debug = {"model": self.model, "skipped": "recipe finished"}
            return Assessment(
                current_step=FINISHED,
                completed_steps=step_ids,
                confidence=1.0,
                observation="Recipe finished.",
            )

        state = build_state(ctx)
        body = {
            "state": state,
            "model": self.model,
            "questions": {s.id: step_question(s) for s in steps},
        }
        self._debug = {"model": self.model, "state": state}
        t0 = time.perf_counter()
        resp = self._client.post(f"{self.url}/v1/systemone", json=body)
        self._debug["latency_ms"] = round((time.perf_counter() - t0) * 1000)
        if resp.status_code >= 400:
            self._debug["error"] = resp.text[:2000]
            raise RuntimeError(f"Kev server {resp.status_code}: {resp.text[:300]}")
        data = resp.json()
        p = {sid: float(data["answers"][sid]["noul"]) for sid in step_ids}
        self._debug.update(p_fulfilled=p, model_latency_ms=data.get("latency_ms"))

        # Forward-only: current fulfilled → move on; next fulfilled too (or a quick double
        # move where we missed the current one) → move past it as well.
        index = step_ids.index(current)
        p_cur = p[current]
        p_next = p[step_ids[index + 1]] if index + 1 < len(steps) else 0.0
        advanced = 0
        if p_next >= self.skip_threshold and index + 1 < len(steps):
            advanced = 2
        elif p_cur >= self.threshold:
            advanced = 1
        new_index = index + advanced
        decided = step_ids[index + 1] if advanced == 2 else current
        p_decided = p[decided]
        return Assessment(
            current_step=step_ids[new_index] if new_index < len(steps) else FINISHED,
            completed_steps=step_ids[:new_index],
            # How sure Kev is of the decision it made (yes or no) about the deciding step.
            confidence=round(p_decided if advanced else 1 - p_cur, 3),
            observation=f"P(fulfilled) {current} {p_cur:.2f}"
            + (f", {step_ids[index + 1]} {p_next:.2f}" if index + 1 < len(steps) else ""),
        )

    def debug(self) -> dict[str, Any]:
        return self._debug
