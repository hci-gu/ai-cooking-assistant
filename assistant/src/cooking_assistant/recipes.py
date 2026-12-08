"""Recipe model. Recipes are hand-written YAML for now (see recipes/*.yaml).

Besides the human-readable instructions, each step can carry hints for the models:
- `ingredients` / `tools`: what perception should look for during this step
- `visual_cues`: what it looks like when the step is in progress / done
- `duration_s`: expected duration, used for timing feedback ("onions have had 8 of 10 min")
- `done_when`: one sentence describing what is visible once the step is done ("both carrots
  are in the frying pan"). Reasoners check this as a fact, which is much easier for a model
  than working out what an instruction implies.

Optional, for recipes played out on a mat of zones (see recipes/debug-zones.yaml):
- `zones`: areas of the counter, each found by detecting an object (e.g. PREP = the cutting
  board). Zones are ordered: items progress through them.
- step `expect`: machine-checkable outcome, e.g. "2 carrots have reached COOK". Used by the
  `rules` reasoner (ground truth for debugging) and shown to no model.
"""

from __future__ import annotations

from pathlib import Path

import yaml
from pydantic import BaseModel, Field, field_validator, model_validator


class Ingredient(BaseModel):
    name: str
    quantity: str | None = None
    #: Alternative names / visual descriptions useful as detector prompts.
    aliases: list[str] = Field(default_factory=list)
    #: If set, the detector is prompted with exactly these labels instead of name + aliases.
    #: For when the plain name doesn't work on what the camera sees, e.g. paper cut-outs:
    #: "paper cutout of a carrot" scores 0.5-0.7 where "carrot" scores < 0.2.
    detect: list[str] = Field(default_factory=list)
    #: ArUco id (DICT_4X4_50) printed on this ingredient's card(s). When set, the ingredient
    #: is found by its marker instead of by the detector (see perception/markers.py). All
    #: copies share the id: two carrot cards are two carrots.
    marker: int | None = None

    @property
    def labels(self) -> list[str]:
        """Detector prompts for this ingredient."""
        return self.detect or [self.name, *self.aliases]

    @field_validator("quantity", mode="before")
    @classmethod
    def _quantity_to_str(cls, v: object) -> object:
        # YAML parses `quantity: 1` as an int; keep quantities as free text.
        return str(v) if isinstance(v, int | float) else v


class ZoneMarker(BaseModel):
    """An ArUco marker (DICT_4X4_50) printed on a page; the zone is that whole page."""

    id: int
    size_cm: float = 4.0
    #: The marker's top-left corner on the page.
    position_cm: tuple[float, float] = (1.0, 1.0)
    page_cm: tuple[float, float] = (21.0, 29.7)  # A4 portrait


class Zone(BaseModel):
    id: str
    name: str
    #: Detector labels that mark this zone (the object it is on), e.g. ["cutting board"].
    #: Used when there is no marker, or until the marker has been seen.
    detect: list[str] = Field(default_factory=list)
    #: Preferred: locate the zone by a printed marker (robust, ~1 ms, any angle).
    marker: ZoneMarker | None = None
    description: str = ""
    #: How to say "in this zone" out loud, e.g. "in the frying pan". Default: "in <name>".
    spoken: str | None = None

    @property
    def spoken_place(self) -> str:
        return self.spoken or f"in {self.name}"


class Expectation(BaseModel):
    """`count` of `item` have reached `zone` (or a later zone, since zones are ordered)."""

    item: str
    zone: str
    count: int = 1


class Step(BaseModel):
    id: str
    instruction: str
    ingredients: list[str] = Field(default_factory=list)
    tools: list[str] = Field(default_factory=list)
    visual_cues: list[str] = Field(default_factory=list)
    #: Time the result must be left alone once the step is done (cook time): "fry for 20 s".
    #: The coach starts a timer, and warns if the items are moved on before it's up.
    duration_s: int | None = None
    #: How long the cook should need to *do* the step once it's their turn (the coach's
    #: schedule; it reminds them when it's over). Default: the coach's default_step_s.
    expected_s: float | None = None
    done_when: str | None = None
    expect: list[Expectation] = Field(default_factory=list)


class Recipe(BaseModel):
    title: str
    description: str = ""
    servings: int | None = None
    ingredients: list[Ingredient] = Field(default_factory=list)
    tools: list[str] = Field(default_factory=list)
    zones: list[Zone] = Field(default_factory=list)
    steps: list[Step]

    @model_validator(mode="after")
    def _check(self) -> Recipe:
        ids = [s.id for s in self.steps]
        if len(ids) != len(set(ids)):
            raise ValueError("step ids must be unique")
        known = {i.name for i in self.ingredients}
        zone_ids = {z.id for z in self.zones}
        for s in self.steps:
            unknown = set(s.ingredients) - known
            if unknown:
                raise ValueError(f"step {s.id!r} uses undeclared ingredients: {sorted(unknown)}")
            for e in s.expect:
                if e.item not in known:
                    raise ValueError(f"step {s.id!r} expects undeclared ingredient {e.item!r}")
                if e.zone not in zone_ids:
                    raise ValueError(f"step {s.id!r} expects unknown zone {e.zone!r}")
        markers = [z.marker.id for z in self.zones if z.marker]
        markers += [i.marker for i in self.ingredients if i.marker is not None]
        if len(markers) != len(set(markers)):
            raise ValueError(f"marker ids must be unique across zones and ingredients: {markers}")
        return self

    def marker_items(self) -> dict[int, str]:
        """Marker id → ingredient name, for ingredients found by marker."""
        return {i.marker: i.name for i in self.ingredients if i.marker is not None}

    def detection_vocabulary(self) -> list[str]:
        """Everything perception should try to find: ingredients (+aliases), tools, zones.

        Ingredients with a marker are left out: they're found by marker, and a detection of
        the picture on the card would count them twice.
        """
        vocab: list[str] = []
        for i in self.ingredients:
            if i.marker is None:
                vocab += i.labels
        vocab += self.tools
        for s in self.steps:
            vocab += s.tools
        for z in self.zones:
            vocab += z.detect
        return list(dict.fromkeys(vocab))  # dedupe, keep order

    def canonical_item(self, label: str) -> str | None:
        """Map a detector label (name, alias or detect label) to the ingredient name."""
        label = label.strip().lower()
        for i in self.ingredients:
            if label in (n.lower() for n in [i.name, *i.aliases, *i.detect]):
                return i.name
        return None

    def zone(self, zone_id: str) -> Zone | None:
        return next((z for z in self.zones if z.id == zone_id), None)

    def zone_for_label(self, label: str) -> Zone | None:
        label = label.strip().lower()
        for z in self.zones:
            if label in (d.lower() for d in z.detect):
                return z
        return None

    def zone_rank(self, zone_id: str | None) -> int:
        """0 = not in any zone, then 1.. in zone order."""
        for rank, z in enumerate(self.zones, start=1):
            if z.id == zone_id:
                return rank
        return 0


def load_recipe(path: str | Path) -> Recipe:
    with open(path) as f:
        return Recipe.model_validate(yaml.safe_load(f))
