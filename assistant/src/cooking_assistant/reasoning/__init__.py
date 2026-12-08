"""Reasoning: figure out where in the recipe we are (and later, what to tell the cook).

Every few seconds, or as soon as the scene changes, the `ReasoningWorker` (worker.py) gives a
reasoner the recipe, the smoothed scene (which items are in which zone, from perception), the
latest frame and its previous answer, and publishes the `Assessment` as a `recipe.progress`
event.

Backends (pick with `--reasoner`):
    rules   checks each step's `expect` against the scene. No model: ground truth for the
            debug recipe, and a baseline to compare models against
    kev     Kev decision model (github.com/jaredpalmer/kev): yes/no probability per step
            from the scene text, one forward pass, no text generation
    llm     asks a local chat model through an OpenAI-compatible API (LM Studio, Ollama,
            llama.cpp, vLLM), optionally with the camera image
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Protocol

from pydantic import BaseModel, Field

from ..recipes import Recipe
from ..scene import SceneState

FINISHED = "finished"


class Assessment(BaseModel):
    #: Step id the cook is on now, "finished" when all steps are done, None if unknown.
    current_step: str | None
    completed_steps: list[str] = Field(default_factory=list)
    confidence: float = 0.0
    #: One sentence: what the reasoner sees / why it decided this.
    observation: str = ""
    #: Optional short instruction for the cook (not used for display yet).
    feedback: str | None = None


@dataclass
class ReasoningContext:
    recipe: Recipe
    scene: SceneState
    #: JPEG of the analysed frame with detections drawn (for vision models), if available.
    image_jpeg: bytes | None = None
    previous: Assessment | None = None
    #: Seconds since the previous assessment changed step.
    seconds_on_step: float | None = None
    extra: dict[str, Any] = field(default_factory=dict)


def progress_of(ctx: ReasoningContext) -> tuple[list[str], str]:
    """(completed steps, current step) carried over from the previous assessment."""
    step_ids = [s.id for s in ctx.recipe.steps]
    prev = ctx.previous
    if prev is None or prev.current_step is None:
        return [], step_ids[0]
    if prev.current_step == FINISHED:
        return step_ids, FINISHED
    return [s for s in prev.completed_steps if s in step_ids], prev.current_step


class Reasoner(Protocol):
    name: str

    def assess(self, ctx: ReasoningContext) -> Assessment: ...

    def debug(self) -> dict[str, Any]:
        """Last prompt/response etc., shown in the visualizer."""
        ...


def create_reasoner(name: str, **options) -> Reasoner:
    if name == "rules":
        from .rules import RulesReasoner

        return RulesReasoner()
    if name == "kev":
        from .kev import KevReasoner

        return KevReasoner(**options)
    if name == "llm":
        from .llm import LlmReasoner

        return LlmReasoner(**options)
    raise ValueError(f"unknown reasoner {name!r} (choose from rules, kev, llm)")


REASONERS = ["none", "rules", "kev", "llm"]
