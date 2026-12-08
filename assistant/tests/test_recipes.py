from pathlib import Path

import pytest
from pydantic import ValidationError

from cooking_assistant.recipes import Recipe, load_recipe

RECIPES = Path(__file__).parent.parent / "recipes"


@pytest.mark.parametrize("path", sorted(RECIPES.glob("*.yaml")), ids=lambda p: p.name)
def test_bundled_recipes_load(path):
    recipe = load_recipe(path)
    assert recipe.steps
    assert recipe.detection_vocabulary()


def test_rejects_undeclared_ingredient():
    with pytest.raises(ValidationError, match="undeclared"):
        Recipe.model_validate(
            {"title": "x", "steps": [{"id": "a", "instruction": "do", "ingredients": ["egg"]}]}
        )


def test_rejects_duplicate_step_ids():
    with pytest.raises(ValidationError, match="unique"):
        Recipe.model_validate(
            {
                "title": "x",
                "steps": [{"id": "a", "instruction": "1"}, {"id": "a", "instruction": "2"}],
            }
        )
