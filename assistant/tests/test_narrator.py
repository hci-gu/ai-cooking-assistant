"""The narrator: LLM-written coach lines, with template fallback and open checks."""

import json
from pathlib import Path

import httpx

from cooking_assistant.coach import Coach, Feedback
from cooking_assistant.narrator import Narrator, NarratorConfig, NarratorContext, _parse
from cooking_assistant.recipes import load_recipe
from cooking_assistant.scene import SceneState

RECIPE = load_recipe(Path(__file__).parent.parent / "recipes" / "debug-zones.yaml")
SQUARE = [[0, 0], [1, 0], [1, 1], [0, 1]]


def scene(**zones) -> SceneState:
    return SceneState(
        ts=0,
        frame_id=1,
        zones={"prep": {}, "cook": {}, "done": {}, **zones},
        elsewhere={"tomato": 2},
        zone_polygons={"prep": SQUARE, "cook": SQUARE, "done": SQUARE},
        hands=1,
    )


class FakeLLM:
    """An OpenAI-compatible chat endpoint that answers from a list (or fails)."""

    def __init__(self, *answers):
        self.answers = list(answers)
        self.requests: list[dict] = []

    def __call__(self, request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        self.requests.append(body)
        answer = self.answers.pop(0) if self.answers else {"say": False, "message": ""}
        if isinstance(answer, Exception):
            raise answer
        content = answer if isinstance(answer, str) else json.dumps(answer)
        return httpx.Response(200, json={"choices": [{"message": {"content": content}}]})

    def prompt(self, i: int = -1) -> str:
        return self.requests[i]["messages"][1]["content"][0]["text"]


def make(llm: FakeLLM, coach: Coach | None = None, **config):
    coach = coach or Coach(RECIPE)
    published: list[dict] = []
    sc = {"scene": scene()}
    narrator = Narrator(
        RECIPE,
        lambda t, d: published.append(d),
        context=lambda with_image: NarratorContext(
            session=coach.snapshot(100, sc["scene"]),
            scene=sc["scene"],
            image_jpeg=b"jpeg" if with_image else None,
        ),
        still_valid=coach.still_valid,
        config=NarratorConfig(**{"use_image": False, **config}),
        transport=httpx.MockTransport(llm),
    )
    return narrator, coach, published, sc


def test_signal_is_phrased_by_the_llm_with_the_situation_in_the_prompt():
    llm = FakeLLM({"say": True, "message": "Lovely! Pop both carrots and the onion on the board."})
    narrator, coach, published, _ = make(llm)
    narrator.submit(coach.start(100))
    narrator.step(100)
    assert [(p["message"], p["source"], p["kind"]) for p in published] == [
        ("Lovely! Pop both carrots and the onion on the board.", "llm", "instruction")
    ]
    prompt = llm.prompt()
    assert "Recipe: Paper stir-fry (debug)." in prompt
    # The unchanging recipe first (prompt cache), the live situation after it.
    assert (
        prompt.index("(Done when: Two carrots")
        < prompt.index("NOW")
        < prompt.index("Current step: 1")
    )
    assert "- on the cutting board: nothing" in prompt
    assert "- elsewhere: 2 tomato" in prompt
    assert "[instruction] Let's make Paper stir-fry. First:" in prompt
    assert llm.requests[0]["reasoning_effort"] == "none"


def test_falls_back_to_the_template_when_the_llm_fails_or_says_nothing():
    llm = FakeLLM(httpx.ConnectError("refused"), {"say": False, "message": ""})
    narrator, coach, published, _ = make(llm)
    narrator.submit(coach.start(100))
    narrator.step(100)
    narrator.submit([Feedback("timer", "Time's up: 20 seconds for the carrots.")])
    narrator.step(101)
    assert [(p["source"], p["message"][:20]) for p in published] == [
        ("template", "Let's make Paper sti"),
        ("template", "Time's up: 20 second"),
    ]
    assert narrator.fallbacks == 2 and narrator.last_error is None  # second call succeeded


def test_templates_mode_never_calls_the_model():
    llm = FakeLLM()
    narrator, coach, published, _ = make(llm, mode="templates")
    narrator.submit(coach.start(100))
    narrator.step(100)
    assert published[0]["source"] == "template" and llm.requests == []


def test_a_warning_that_resolved_itself_is_dropped():
    llm = FakeLLM({"say": True, "message": "Take the tomato off the plate for now."})
    narrator, coach, published, _ = make(llm)
    coach.start(0)
    tomato = scene(done={"tomato": 1})
    for t in range(0, 5):
        warnings = [f for f in coach.update(t, tomato, "prep-roots") if f.kind == "warning"]
    assert warnings and warnings[0].keys == (("ahead", "tomato", "done"),)
    coach.update(5, scene(), "prep-roots")  # the cook took it off again
    narrator.submit(warnings)
    narrator.step(5)
    assert published == [] and llm.requests == []


def test_open_check_on_scene_change_can_stay_silent_or_speak():
    llm = FakeLLM(
        {"say": False, "message": ""},
        {"say": True, "message": "Careful, the lemon wandered onto the plate."},
    )
    narrator, coach, published, sc = make(llm, watch_s=10, idle_s=0, min_gap_s=0, use_image=True)
    coach.start(0)
    narrator.observe(scene(), 1)
    narrator.step(1)
    assert llm.requests == []  # nothing changed yet
    narrator.observe(scene(prep={"carrot": 1}), 12)
    narrator.step(12)
    assert len(llm.requests) == 1 and published == []  # asked, declined
    assert "carrot appeared at the cutting board" in llm.prompt()
    assert "Nothing specific triggered this check" in llm.prompt()
    narrator.observe(scene(prep={"carrot": 1}, done={"lemon": 1}), 15)
    narrator.step(15)
    assert len(llm.requests) == 1  # within watch_s of the last check
    narrator.step(23)
    assert [p["message"] for p in published] == ["Careful, the lemon wandered onto the plate."]
    assert published[0]["kind"] == "remark"


def test_no_open_checks_unless_cooking():
    llm = FakeLLM()
    narrator, coach, published, _ = make(llm, watch_s=1, idle_s=1, min_gap_s=0)
    narrator.observe(scene(), 0)
    narrator.observe(scene(prep={"carrot": 1}), 5)
    narrator.step(10)
    assert llm.requests == []


def test_signals_are_text_only_open_checks_get_the_shrunk_image():
    import cv2
    import numpy as np

    big = cv2.imencode(".jpg", np.zeros((720, 1280, 3), np.uint8))[1].tobytes()
    llm = FakeLLM({"say": True, "message": "Hi!"}, {"say": False, "message": ""})
    narrator, coach, _, _ = make(llm, use_image=True, idle_s=30, min_gap_s=0)
    narrator.context = lambda with_image: NarratorContext(
        session=coach.snapshot(100), scene=scene(), image_jpeg=big if with_image else None
    )
    narrator.submit(coach.start(100))
    narrator.step_signals(100)
    assert len(llm.requests[0]["messages"][1]["content"]) == 1  # text only
    narrator.step_open(131)  # quiet for 31 s: open check, with the image
    parts = llm.requests[1]["messages"][1]["content"]
    jpeg = parts[1]["image_url"]["url"].split(",", 1)[1]
    import base64

    img = cv2.imdecode(np.frombuffer(base64.b64decode(jpeg), np.uint8), cv2.IMREAD_COLOR)
    assert img.shape[1] == 448
    assert "nothing was said for 31 seconds" in llm.prompt()


def test_parse_is_tolerant():
    assert _parse('{"say": true, "message": "Hi there."}') == (True, "Hi there.")
    assert _parse('```json\n{"say": true, "message": "**Hi**"}\n```') == (True, "Hi")
    assert _parse("Just say this.") == (True, "Just say this.")
    assert _parse('{"say": true, "message": ""}') == (False, "")


def test_next_step_announcement_is_prepared_ahead_and_said_instantly():
    llm = FakeLLM(
        {"say": True, "message": "Welcome! Start with both carrots and the onion on the board."},
        {"say": True, "message": "Nice! Now into the pan with them, for twenty seconds."},
    )
    coach = Coach(RECIPE)
    narrator, coach, published, _ = make(llm, coach=coach, watch_s=0, idle_s=0)
    narrator.upcoming = coach.upcoming
    narrator.step_open(0)  # idle: prepares the start greeting
    assert "The cook is about to start" in llm.prompt() and "NOW" not in llm.prompt()
    narrator.submit(coach.start(10))
    narrator.step_signals(10)
    assert published[-1]["message"].startswith("Welcome!") and published[-1]["prepared"]
    narrator.step_open(11)  # cooking step 1: prepares step 2's announcement
    assert 'just finished: "Put both carrots' in llm.prompt()
    assert 'next instruction: "Move the carrots' in llm.prompt()
    n = len(llm.requests)
    narrator.submit(coach.update(20, scene(prep={"carrot": 2, "red onion": 1}), "fry-roots"))
    narrator.step_signals(20)
    assert len(llm.requests) == n  # no wait for the model
    assert published[-1]["message"] == "Nice! Now into the pan with them, for twenty seconds."
    assert published[-1]["latency_ms"] == 0


def test_announcements_held_up_by_a_timer_are_not_prepared():
    coach = Coach(RECIPE)
    coach.start(0)
    coach.update(1, scene(), "fry-greens")  # fry-greens' own timer will hold up serve
    assert coach.upcoming() == []
    coach.update(2, scene(), "serve")
    coach.update(30, scene(), "serve")  # all timers over: garnish is predictable
    assert [f.message for f in coach.upcoming()] == [
        "Next: Finish the plate with one tomato and one lemon."
    ]


def test_a_repeated_line_is_replaced_by_the_template():
    same = "Great job! Now move the carrots and red onion into the frying pan."
    llm = FakeLLM({"say": True, "message": same}, {"say": True, "message": same + " "})
    narrator, coach, published, _ = make(llm)
    coach.start(0)
    narrator.submit([Feedback("instruction", "Next: Put the carrots on the board.", "prep-roots")])
    narrator.step_signals(1)
    narrator.submit([Feedback("timer", "Time's up: 20 seconds for the carrots.", "fry-roots")])
    narrator.step_signals(10)
    assert [(p["source"], p["message"]) for p in published] == [
        ("llm", same),
        ("template", "Time's up: 20 seconds for the carrots."),
    ]


def test_prompt_says_what_the_recipe_allows_right_now():
    llm = FakeLLM({"say": True, "message": "ok"})
    narrator, coach, _, sc = make(llm)
    coach.start(0)
    coach.update(1, scene(prep={"carrot": 2, "red onion": 1}), "fry-roots")
    narrator.submit([Feedback("reminder", "Still waiting.", "fry-roots")])
    narrator.step_signals(2)
    prompt = llm.prompt()
    assert "- Do now (still missing): both carrots and the red onion in the frying pan" in prompt
    assert (
        "- Allowed already, optional (next step; don't insist): the broccoli on the cutting "
        "board; the green bell pepper on the cutting board" in prompt
    )
    assert "- Not needed yet (later steps): tomato; lemon" in prompt
    assert "- Problems: none" in prompt


def test_no_open_checks_without_the_image():
    llm = FakeLLM()
    narrator, coach, _, _ = make(llm, watch_s=1, idle_s=1, min_gap_s=0, use_image=False)
    coach.start(0)
    narrator.observe(scene(), 0)
    narrator.observe(scene(prep={"carrot": 1}), 5)
    narrator.step_open(10)
    assert llm.requests == []
