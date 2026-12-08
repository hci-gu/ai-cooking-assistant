"""The coach, on a fake clock: what it says, and when."""

from pathlib import Path

from cooking_assistant.coach import Coach
from cooking_assistant.reasoning import FINISHED
from cooking_assistant.recipes import load_recipe
from cooking_assistant.scene import SceneState

RECIPE = load_recipe(Path(__file__).parent.parent / "recipes" / "debug-zones.yaml")
SQUARE = [[0, 0], [1, 0], [1, 1], [0, 1]]


def scene(**zones: dict[str, int]) -> SceneState:
    return SceneState(
        ts=0,
        frame_id=1,
        zones={"prep": {}, "cook": {}, "done": {}, **zones},
        elsewhere={},
        zone_polygons={"prep": SQUARE, "cook": SQUARE, "done": SQUARE},
        hands=0,
    )


EMPTY = scene()
ROOTS_ON_BOARD = scene(prep={"carrot": 2, "red onion": 1})
ROOTS_IN_PAN = scene(cook={"carrot": 2, "red onion": 1})


def run(coach: Coach, t0: float, t1: float, sc: SceneState, step: str | None, dt: float = 0.5):
    """Tick from t0 to t1 with a fixed scene; return everything said, with times."""
    said = []
    t = t0
    while t <= t1:
        said += [(t, f) for f in coach.update(t, sc, step)]
        t += dt
    return said


def kinds(said) -> list[str]:
    return [f.kind for _, f in said]


def test_start_says_the_first_step_and_nothing_while_on_time():
    c = Coach(RECIPE)
    (first,) = c.start(0)
    assert first.kind == "instruction" and "Put both carrots" in first.message
    # prep-roots is expected to take 25 s: quiet until then (+ grace).
    assert run(c, 0, 29, EMPTY, "prep-roots") == []


def test_reminder_names_what_is_missing_then_repeats():
    c = Coach(RECIPE)
    c.start(0)
    half = scene(prep={"carrot": 1})
    said = run(c, 0, 70, half, "prep-roots")
    assert kinds(said) == ["reminder", "reminder"]
    t, first = said[0]
    assert t == 30  # expected 25 s + 5 s grace
    assert first.message == (
        "Still waiting for one more carrot and the red onion on the cutting board."
    )
    assert said[1][0] == 60  # then every max(30 s, expected_s)


def test_step_change_rebaselines_the_schedule():
    c = Coach(RECIPE)
    c.start(0)
    run(c, 0, 100, EMPTY, "prep-roots")  # very slow: 100 s on a 25 s step
    said = run(c, 100.5, 100.5, ROOTS_ON_BOARD, "fry-roots")
    assert [f.message for _, f in said] == [
        "Next: Move the carrots and the red onion into the frying pan and fry them for 20 seconds."
    ]
    # fry-roots (15 s) is judged from t=100.5, not from the start: no reminder until ~120.5.
    assert run(c, 101, 120, ROOTS_ON_BOARD, "fry-roots") == []
    plan = {p["id"]: p for p in c.plan(101)}
    assert plan["prep-roots"]["status"] == "done"
    assert plan["fry-roots"]["expected_end"] == 115.5
    # The next step starts when this one is expected to end.
    assert plan["prep-greens"]["expected_start"] == 115.5


def test_timer_blocks_the_next_move_warns_if_early_and_announces_the_end():
    c = Coach(RECIPE)
    c.start(0)
    run(c, 0, 1, ROOTS_ON_BOARD, "fry-roots")
    run(c, 2, 2, ROOTS_IN_PAN, "prep-greens")  # roots fried from t=2: timer until 22
    greens_in_pan = scene(cook={"carrot": 2, "red onion": 1, "broccoli": 1, "green bell pepper": 1})
    said = run(c, 3, 4, greens_in_pan, "serve")
    (next_step,) = [f for _, f in said if f.kind == "instruction"]
    # serve moves the greens out of the pan, but they were only just added (20 s timer).
    assert next_step.message.startswith("Next, in 20 seconds: Move everything")

    # Plating the carrots right away: too early, they need 18 more seconds.
    early = scene(
        cook={"red onion": 1, "broccoli": 1, "green bell pepper": 1}, done={"carrot": 2}
    )
    said = run(c, 4.5, 11, early, "serve")
    assert [f for _, f in said if f.kind == "warning"] == []  # could be carrying them across
    said = run(c, 11.5, 12, early, "serve")  # 7 s: it's a mistake
    (warning,) = [f for _, f in said if f.kind == "warning"]
    assert warning.message == "Put the carrots back in the frying pan: 10 more seconds."

    said = run(c, 12.5, 25, greens_in_pan, "serve")
    timers = [f.message for _, f in said if f.kind == "timer"]
    assert timers == [
        "Time's up: 20 seconds for the carrots and the red onion.",
        "Time's up. Now: Move everything from the frying pan onto the plate.",
    ]


def test_ingredient_ahead_of_the_recipe_is_a_warning_after_it_persists():
    c = Coach(RECIPE)
    c.start(0)
    tomato_on_plate = scene(prep={"carrot": 2}, done={"tomato": 1})
    said = run(c, 0, 3.5, tomato_on_plate, "prep-roots")
    assert said == []  # not yet: could be a card being carried across
    said = run(c, 4, 4, tomato_on_plate, "prep-roots")
    assert [f.message for _, f in said] == [
        "Not yet: the tomato is not supposed to go on the plate until later."
    ]
    # Not repeated right away, and no reminder while a warning is active.
    assert run(c, 4.5, 23.5, tomato_on_plate, "prep-roots") == []
    assert kinds(run(c, 24, 24, tomato_on_plate, "prep-roots")) == ["warning"]


def test_the_next_steps_move_is_allowed():
    # The cook is a step ahead of the step tracker: carrots already in the pan.
    c = Coach(RECIPE)
    c.start(0)
    assert run(c, 0, 20, ROOTS_IN_PAN, "prep-roots") == []


def test_items_taken_away_again():
    c = Coach(RECIPE)
    c.start(0)
    run(c, 0, 1, ROOTS_ON_BOARD, "fry-roots")
    said = run(c, 1.5, 9, scene(prep={"carrot": 1, "red onion": 1}), "fry-roots")
    assert [f.message for _, f in said] == ["The carrot should still be on the cutting board."]


def test_finish_says_done_and_stops_talking():
    c = Coach(RECIPE)
    c.start(0)
    said = run(c, 0, 0, scene(), FINISHED)
    assert [f.kind for _, f in said] == ["done"]
    assert said[0][1].message == "All done! Paper stir-fry is ready, in 0 seconds."
    assert c.snapshot(1)["state"] == "finished"
    assert run(c, 1, 100, scene(done={"tomato": 2}), FINISHED) == []


def test_idle_until_started_and_start_resets():
    c = Coach(RECIPE)
    assert run(c, 0, 100, EMPTY, "prep-roots") == []
    c.start(0)
    run(c, 0, 1, ROOTS_ON_BOARD, "fry-roots")
    c.start(50)
    snap = c.snapshot(50)
    assert snap["current_step"] == "prep-roots" and snap["timers"] == []
    assert [p["status"] for p in snap["plan"]][:2] == ["current", "upcoming"]
