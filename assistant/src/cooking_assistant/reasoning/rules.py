"""Ground-truth reasoner for zone recipes: checks each step's `expect` against the scene.

A step is complete when every expectation holds: at least `count` of `item` have reached
`zone` or a later zone (zones are ordered, so items that moved on still count). The current
step is the first incomplete one. No model involved, so it is right exactly when perception
is right. Use it to tell perception mistakes from reasoning mistakes.
"""

from __future__ import annotations

from typing import Any

from . import FINISHED, Assessment, ReasoningContext


class RulesReasoner:
    name = "rules"

    def __init__(self) -> None:
        self._debug: dict[str, Any] = {}

    def assess(self, ctx: ReasoningContext) -> Assessment:
        recipe, scene = ctx.recipe, ctx.scene
        completed: list[str] = []
        checks: list[str] = []
        current = None
        for step in recipe.steps:
            if not step.expect:
                raise ValueError(
                    f"rules reasoner needs `expect` on every step ({step.id!r} has none)"
                )
            ok = True
            for e in step.expect:
                have = scene.count(e.item, recipe.zone_rank(e.zone), recipe)
                good = have >= e.count
                ok &= good
                checks.append(
                    f"{step.id}: {e.item} ≥{e.count} in {e.zone}+ → {have} {'✓' if good else '✗'}"
                )
            if ok and current is None:
                completed.append(step.id)
            elif current is None:
                current = step.id
        self._debug = {"checks": checks, "scene": scene.describe(recipe)}
        if current is None:
            return Assessment(
                current_step=FINISHED,
                completed_steps=completed,
                confidence=1.0,
                observation="All step outcomes are visible.",
            )
        missing = [c for c in checks if c.startswith(f"{current}:") and c.endswith("✗")]
        return Assessment(
            current_step=current,
            completed_steps=completed,
            confidence=1.0,
            observation="Waiting for: " + "; ".join(m.split(": ", 1)[1] for m in missing),
        )

    def debug(self) -> dict[str, Any]:
        return self._debug
