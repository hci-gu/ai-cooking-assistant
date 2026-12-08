"""Ask a local language/vision model whether the cook has finished the current step.

Works with any OpenAI-compatible API: LM Studio (default, http://localhost:1234/v1), Ollama
(http://localhost:11434/v1), llama.cpp's server, vLLM.

Design (each point learned from failures on the debug recipe; see README):
- *We* keep the progress: a forward-only state machine over the steps. Asking the model to
  judge every step from one snapshot failed: once items moved on ("carrots are in the pan
  now") it decided "carrots on the cutting board" was undone, and it read "current step"
  as "whatever the hands are doing".
- The model answers one narrow question per request: "is THIS instruction fulfilled in
  the scene right now?". Only that instruction is in the prompt. Showing it the whole
  recipe with CURRENT/NEXT markers made a small model judge the current step against
  the next step's instruction.
- If the current step is not fulfilled, we also ask about the next step, separately. That
  catches a quick double move (put on the board and straight into the pan within one cycle).
- Thinking on (default) needs free-form thinking: with a JSON grammar (response_format) LM
  Studio constrains the thinking too, so Qwen3.5 reasons *inside* the JSON fields and gets
  cut off. So with thinking we ask for JSON in the prompt and parse the final answer.
  Thinking off (`thinking=False`) is ~2x faster but a 9B model's yes/no is then unreliable.

The model gets the zones, the scene summary from perception, the instruction, and optionally
the camera frame with detections drawn (vision models only). It answers with JSON matching a
schema (structured output).
"""

from __future__ import annotations

import base64
import json
import logging
import re
import time
from typing import Any

import cv2
import httpx
import numpy as np

from ..recipes import Step
from . import FINISHED, Assessment, ReasoningContext, progress_of

log = logging.getLogger(__name__)

DEFAULT_URL = "http://localhost:1234/v1"
DEFAULT_MODEL = "qwen/qwen3.5-9b"

SYSTEM_PROMPT = """\
You watch a table from an overhead camera while someone cooks. The table has zones, each
marked by an object (for example a cutting board). Object detection reports which items are
in which zone. Detection is imperfect: items can be missed for a moment, especially under
hands.

You get one instruction. Decide whether it is fulfilled in the scene right now: the items
it mentions are where it says they should be. Ignore items it does not mention, what hands
are doing, and durations. Answer with JSON only."""

SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "observation": {
            "type": "string",
            "maxLength": 240,
            "description": "One short sentence: where are the items this instruction is about?",
        },
        "fulfilled": {"type": "boolean"},
        "confidence": {"type": "number", "minimum": 0, "maximum": 1},
    },
    # observation first: the model looks before it judges.
    "required": ["observation", "fulfilled", "confidence"],
    "additionalProperties": False,
}


JSON_INSTRUCTION = (
    "After thinking, reply with only this JSON object: "
    '{"observation": "<one short sentence>", "fulfilled": true|false, "confidence": 0.0-1.0}'
)


def build_prompt(ctx: ReasoningContext, step: Step) -> str:
    recipe = ctx.recipe
    lines = ["Zones on the table:"]
    for z in recipe.zones:
        lines.append(f"- {z.name}: {z.description or ', '.join(z.detect)}")
    lines += ["", "What the camera sees now:", ctx.scene.describe(recipe)]
    lines += ["", "Instruction:", f'"{step.instruction}"']
    if step.done_when:
        lines.append(f'It is fulfilled when: "{step.done_when}"')
    lines += ["", "Is this instruction fulfilled now?"]
    return "\n".join(lines)


class LlmReasoner:
    name = "llm"

    def __init__(
        self,
        url: str = DEFAULT_URL,
        model: str = DEFAULT_MODEL,
        use_image: bool = True,
        timeout_s: float = 60.0,
        max_tokens: int = 2000,
        max_image_px: int = 768,
        temperature: float = 0.1,
        thinking: bool = True,
        transport: httpx.BaseTransport | None = None,
    ) -> None:
        self.url = url.rstrip("/")
        self.model = model
        self.use_image = use_image
        self.max_tokens = max_tokens
        self.max_image_px = max_image_px
        self.temperature = temperature
        self.thinking = thinking
        self._client = httpx.Client(timeout=timeout_s, transport=transport)
        self._debug: dict[str, Any] = {}

    # -- public ---------------------------------------------------------------------------

    def assess(self, ctx: ReasoningContext) -> Assessment:
        steps = ctx.recipe.steps
        step_ids = [s.id for s in steps]
        _, current = progress_of(ctx)
        self._debug = {"model": self.model, "checks": []}
        if current == FINISHED:
            self._debug["skipped"] = "recipe finished"
            return Assessment(
                current_step=FINISHED,
                completed_steps=step_ids,
                confidence=1.0,
                observation="Recipe finished.",
            )

        index = step_ids.index(current)
        image = self._data_url(ctx.image_jpeg) if self.use_image and ctx.image_jpeg else None
        check = self._check(ctx, steps[index], image)
        advanced = 1 if check["fulfilled"] else 0
        decisive = check
        if not check["fulfilled"] and index + 1 < len(steps):
            # Maybe the cook already did the next step too (quick double move).
            ahead = self._check(ctx, steps[index + 1], image)
            if ahead["fulfilled"]:
                advanced, decisive = 2, ahead

        new_index = index + advanced
        return Assessment(
            current_step=step_ids[new_index] if new_index < len(steps) else FINISHED,
            completed_steps=step_ids[:new_index],
            confidence=float(decisive.get("confidence") or 0.0),
            observation=f"[{decisive['step']}: {'done' if decisive['fulfilled'] else 'not yet'}] "
            f"{decisive.get('observation', '')}",
        )

    def debug(self) -> dict[str, Any]:
        return self._debug

    # -- internals ------------------------------------------------------------------------

    def _check(self, ctx: ReasoningContext, step: Step, image_url: str | None) -> dict[str, Any]:
        prompt = build_prompt(ctx, step)
        content: list[dict[str, Any]] | str = prompt
        if image_url:
            content = [
                {"type": "text", "text": prompt},
                {"type": "image_url", "image_url": {"url": image_url}},
            ]
        body: dict[str, Any] = {
            "model": self.model,
            "temperature": self.temperature,
            "max_tokens": self.max_tokens,  # a runaway answer must not stall the loop
            "messages": [
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": content},
            ],
        }
        if self.thinking:
            # Let the model think freely, then answer. No response_format: LM Studio applies
            # the JSON grammar to the thinking too, which breaks it. JSON is asked for in the
            # prompt and parsed from the final answer instead.
            body["messages"][0]["content"] += "\n\n" + JSON_INSTRUCTION
        else:
            body["reasoning_effort"] = "none"
            body["response_format"] = {
                "type": "json_schema",
                "json_schema": {"name": "step_check", "strict": True, "schema": SCHEMA},
            }
        record: dict[str, Any] = {"step": step.id, "prompt": prompt, "image": image_url is not None}
        self._debug["checks"].append(record)
        t0 = time.perf_counter()
        resp = self._client.post(f"{self.url}/chat/completions", json=body)
        record["latency_ms"] = round((time.perf_counter() - t0) * 1000)
        if resp.status_code >= 400:
            record["error"] = resp.text[:2000]
            raise RuntimeError(f"LLM server {resp.status_code}: {resp.text[:300]}")
        data = resp.json()
        message = data["choices"][0]["message"]
        reasoning = message.get("reasoning_content") or message.get("reasoning") or ""
        raw = message.get("content") or ""
        if not raw.strip() and reasoning.strip():
            # Some thinking models end up with the whole answer in reasoning_content.
            raw = reasoning
        record.update(raw=raw, thinking=reasoning[-3000:], usage=data.get("usage"))
        parsed = _parse_json(raw)
        result = {
            "step": step.id,
            "fulfilled": bool(parsed.get("fulfilled")),
            "confidence": parsed.get("confidence"),
            "observation": str(parsed.get("observation") or ""),
        }
        record["result"] = result
        return result

    def _data_url(self, jpeg: bytes) -> str:
        img = cv2.imdecode(np.frombuffer(jpeg, np.uint8), cv2.IMREAD_COLOR)
        h, w = img.shape[:2]
        if max(h, w) > self.max_image_px:  # smaller image = much faster prefill
            s = self.max_image_px / max(h, w)
            img = cv2.resize(img, (round(w * s), round(h * s)), interpolation=cv2.INTER_AREA)
        ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 85])
        return "data:image/jpeg;base64," + base64.b64encode(buf.tobytes()).decode()


def _parse_json(text: str) -> dict[str, Any]:
    """Structured output should be pure JSON; tolerate <think> blocks and code fences anyway."""
    text = re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL).strip()
    text = re.sub(r"^```(?:json)?\s*|\s*```$", "", text).strip()
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        m = re.search(r"\{.*\}", text, flags=re.DOTALL)
        if not m:
            raise ValueError(f"model did not return JSON: {text[:200]!r}") from None
        return json.loads(m.group(0))
