import json
import threading
import time
from pathlib import Path

import cv2
import httpx
import pytest

from cooking_assistant.capture import LatestFrameBuffer
from cooking_assistant.perception import NullPerceiver
from cooking_assistant.perception.worker import PerceptionWorker
from cooking_assistant.reasoning import FINISHED, Assessment, ReasoningContext, create_reasoner
from cooking_assistant.reasoning.kev import KevReasoner
from cooking_assistant.reasoning.llm import LlmReasoner
from cooking_assistant.reasoning.rules import RulesReasoner
from cooking_assistant.reasoning.worker import ReasoningConfig, ReasoningWorker
from cooking_assistant.recipes import load_recipe
from cooking_assistant.scene import SceneState, SceneTracker

RECIPE = load_recipe(Path(__file__).parent.parent / "recipes" / "debug-zones.yaml")
STEPS = [s.id for s in RECIPE.steps]

# Zone pages side by side, like the printed kit.
ZONES = {
    "cutting board": (0, 0, 400, 600),
    "frying pan": (420, 0, 820, 600),
    "plate": (840, 0, 1240, 600),
}
ZONE_CENTER = {"prep": (200, 300), "cook": (620, 300), "done": (1040, 300), None: (600, 700)}


def det(label, bbox, score=0.6):
    return {"label": label, "score": score, "bbox": bbox, "track_id": None, "polygon": None}


def item_at(label, zone, dx=0):
    x, y = ZONE_CENTER[zone]
    return det(label, (x - 40 + dx, y - 40, x + 40 + dx, y + 40))


def result(*items, frame_id=1, zones=True):
    objects = [det(label, box, 0.5) for label, box in ZONES.items()] if zones else []
    return {"frame_id": frame_id, "objects": [*objects, *items]}


def scene(zones: dict, elsewhere: dict | None = None) -> SceneState:
    square = [[0, 0], [1, 0], [1, 1], [0, 1]]
    full = {"prep": {}, "cook": {}, "done": {}, **zones}
    return SceneState(
        ts=0,
        frame_id=1,
        zones=full,
        elsewhere=elsewhere or {},
        zone_polygons={"prep": square, "cook": square, "done": square},
        hands=0,
    )


# -- recipe ---------------------------------------------------------------------------------


def test_debug_recipe_finds_ingredients_by_marker_not_detector():
    vocab = RECIPE.detection_vocabulary()
    for label in ("cutting board", "frying pan", "plate"):
        assert label in vocab
    # Ingredients have card markers: the detector isn't asked for them (no double counting).
    assert not {"carrot", "red onion", "onion"} & set(vocab)
    assert RECIPE.marker_items()[11] == "carrot"
    assert RECIPE.canonical_item("Green Pepper") == "green bell pepper"
    assert RECIPE.zone_for_label("frying pan").id == "cook"
    assert [RECIPE.zone_rank(z) for z in (None, "prep", "cook", "done")] == [0, 1, 2, 3]


# -- scene tracker --------------------------------------------------------------------------


def test_scene_assigns_items_to_zones_and_aliases_to_names():
    t = SceneTracker(RECIPE, window=1)
    s = t.update(
        result(
            item_at("carrot", "prep"),
            item_at("carrot", "prep", dx=20),
            item_at("onion", "cook"),  # alias → "red onion"
            item_at("tomato", None),
            item_at("hand", "prep"),
            item_at("knife", None),
        )
    )
    assert s.zones == {"prep": {"carrot": 2}, "cook": {"red onion": 1}, "done": {}}
    assert s.elsewhere == {"tomato": 1}
    assert s.hands == 1 and s.other == {"knife": 1}
    assert all(s.zone_boxes.values())
    text = s.describe(RECIPE)
    assert "PREP" in text and "2 × carrot" in text and "Elsewhere on the table: 1 × tomato" in text


def test_scene_ignores_item_boxes_that_contain_other_items():
    # The whole PREP sheet detected as one big "tomato" around the real items on it.
    t = SceneTracker(RECIPE, window=1)
    s = t.update(
        result(
            item_at("carrot", "prep"),
            item_at("carrot", "prep", dx=60),
            det("tomato", (10, 10, 390, 590)),
            item_at("tomato", "done"),  # a real tomato containing nothing stays
        )
    )
    assert s.zones == {"prep": {"carrot": 2}, "cook": {}, "done": {"tomato": 1}}


def test_scene_remembers_zones_and_smooths_glitches():
    t = SceneTracker(RECIPE, window=3)
    t.update(result(item_at("carrot", "prep"), frame_id=1))
    t.update(result(item_at("carrot", "prep"), frame_id=2))
    # Frame 3: zones not detected (hand over them) and the carrot missed: zone boxes are
    # remembered and the median over 3 frames still has the carrot.
    s = t.update(result(frame_id=3, zones=False))
    assert s.zones["prep"] == {"carrot": 1}
    assert s.frame_id == 3
    # A real change shows up once it's in the majority of the window.
    t.update(result(item_at("carrot", "cook"), frame_id=4))
    s = t.update(result(item_at("carrot", "cook"), frame_id=5))
    assert s.zones["cook"] == {"carrot": 1} and s.zones["prep"] == {}


def test_scene_items_before_zones_are_elsewhere():
    t = SceneTracker(RECIPE, window=1)
    s = t.update(result(item_at("carrot", "prep"), zones=False))
    assert s.elsewhere == {"carrot": 1}
    assert "zone not located yet" in s.describe(RECIPE)


# -- rules (ground truth) -------------------------------------------------------------------

SESSION = [  # (scene, correct current step)
    (scene({}, {"carrot": 2, "red onion": 2}), "prep-roots"),
    (scene({"prep": {"carrot": 2, "red onion": 1}}), "fry-roots"),
    (scene({"prep": {"carrot": 1, "red onion": 1}, "cook": {"carrot": 1}}), "fry-roots"),
    (scene({"cook": {"carrot": 2, "red onion": 1}}), "prep-greens"),
    (
        scene(
            {"prep": {"broccoli": 1, "green bell pepper": 1}, "cook": {"carrot": 2, "red onion": 1}}
        ),
        "fry-greens",
    ),
    (
        scene({"done": {"carrot": 2, "red onion": 1, "broccoli": 1, "green bell pepper": 1}}),
        "garnish",
    ),
    (
        scene(
            {
                "done": {
                    "carrot": 2,
                    "red onion": 1,
                    "broccoli": 1,
                    "green bell pepper": 1,
                    "tomato": 1,
                    "lemon": 1,
                }
            }
        ),
        FINISHED,
    ),
]


@pytest.mark.parametrize("sc,expected", SESSION)
def test_rules_reasoner(sc, expected):
    a = RulesReasoner().assess(ReasoningContext(recipe=RECIPE, scene=sc))
    assert a.current_step == expected
    if expected != FINISHED:
        assert a.completed_steps == STEPS[: STEPS.index(expected)]
        assert a.observation.startswith("Waiting for:")


# -- kev backend (fake server) ----------------------------------------------------------------


def kev_transport(p_by_step: dict[str, float], seen: list):
    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        seen.append(body)
        answers = {
            sid: {"type": "noul", "noul": p_by_step.get(sid, 0.01)} for sid in body["questions"]
        }
        return httpx.Response(200, json={"answers": answers, "latency_ms": 5})

    return httpx.MockTransport(handler)


def test_kev_advances_on_current_step_and_uses_done_when():
    seen: list = []
    k = KevReasoner(transport=kev_transport({"prep-roots": 0.9}, seen))
    a = k.assess(ReasoningContext(recipe=RECIPE, scene=scene({})))
    assert a.current_step == "fry-roots" and a.completed_steps == ["prep-roots"]
    q = seen[0]["questions"]["prep-roots"]
    assert (
        q["type"] == "noul"
        and "Two carrots and the red onion are on the cutting board" in q["instructions"]
    )
    assert "PREP" in seen[0]["state"]
    assert k.debug()["p_fulfilled"]["prep-roots"] == 0.9


def test_kev_stays_when_unsure_and_skips_only_when_next_is_clear():
    prev = Assessment(current_step="prep-greens", completed_steps=STEPS[:2])
    ctx = ReasoningContext(recipe=RECIPE, scene=scene({}), previous=prev)
    stay = KevReasoner(transport=kev_transport({"prep-greens": 0.3, "fry-greens": 0.6}, []))
    assert stay.assess(ctx).current_step == "prep-greens"  # 0.6 < skip threshold 0.7
    skip = KevReasoner(transport=kev_transport({"prep-greens": 0.3, "fry-greens": 0.9}, []))
    a = skip.assess(ctx)
    assert a.current_step == "serve" and a.completed_steps == STEPS[:4]


def test_kev_never_goes_backwards_and_stops_when_finished():
    done = Assessment(current_step=FINISHED, completed_steps=STEPS)
    seen: list = []
    k = KevReasoner(transport=kev_transport({}, seen))
    assert (
        k.assess(ReasoningContext(recipe=RECIPE, scene=scene({}), previous=done)).current_step
        == FINISHED
    )
    assert seen == []  # no request needed


def test_kev_server_error_raises():
    k = KevReasoner(
        transport=httpx.MockTransport(lambda r: httpx.Response(422, text="state too long"))
    )
    with pytest.raises(RuntimeError, match="422"):
        k.assess(ReasoningContext(recipe=RECIPE, scene=scene({})))


# -- llm backend (fake OpenAI-compatible server) ----------------------------------------------


def llm_transport(answers: dict[str, bool], seen: list, field: str = "content"):
    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        seen.append(body)
        prompt = body["messages"][1]["content"]
        step = next(s for s in RECIPE.steps if s.instruction in prompt)
        content = json.dumps(
            {"observation": "x", "fulfilled": answers.get(step.id, False), "confidence": 0.8}
        )
        message = {"role": "assistant", "content": "", "reasoning_content": ""}
        message[field] = content
        return httpx.Response(200, json={"choices": [{"message": message}], "usage": {}})

    return httpx.MockTransport(handler)


def test_llm_checks_current_then_next_step():
    seen: list = []
    r = LlmReasoner(
        use_image=False, thinking=False, transport=llm_transport({"fry-roots": True}, seen)
    )
    # Current step (prep-roots) not fulfilled, but the next one is: quick double move.
    a = r.assess(ReasoningContext(recipe=RECIPE, scene=scene({"cook": {"carrot": 2}})))
    assert a.current_step == "prep-greens"
    assert len(seen) == 2
    assert seen[0]["reasoning_effort"] == "none" and "response_format" in seen[0]
    assert "It is fulfilled when" in seen[0]["messages"][1]["content"]


def test_llm_thinking_mode_parses_answer_from_reasoning_content():
    seen: list = []
    r = LlmReasoner(
        use_image=False,
        thinking=True,
        transport=llm_transport({"prep-roots": True}, seen, field="reasoning_content"),
    )
    a = r.assess(ReasoningContext(recipe=RECIPE, scene=scene({})))
    assert a.current_step == "fry-roots"
    assert "response_format" not in seen[0]  # grammar would constrain the thinking too


# -- worker ---------------------------------------------------------------------------------


def test_worker_publishes_progress_as_the_scene_changes():
    events: list[tuple[str, dict]] = []
    perception = PerceptionWorker(NullPerceiver(), LatestFrameBuffer(), lambda t, d: None)
    worker = ReasoningWorker(
        create_reasoner("rules"),
        RECIPE,
        perception,
        lambda t, d: events.append((t, d)),
        ReasoningConfig(interval_s=60, min_interval_s=0.0, use_image=False),
    )
    worker.start()

    def feed(*items, frame_id):
        for fn in perception._listeners:  # as the perception thread would
            fn(result(*items, frame_id=frame_id))

    def wait_for(step, timeout=3.0):
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            if worker.latest and worker.latest["current_step"] == step:
                return
            time.sleep(0.02)
        raise AssertionError(f"wanted {step}, latest {worker.latest}")

    try:
        for i in range(3):  # fill the smoothing window
            feed(item_at("carrot", None), frame_id=i)
        wait_for("prep-roots")
        roots = (
            item_at("carrot", "prep"),
            item_at("carrot", "prep", dx=20),
            item_at("red onion", "prep", dx=-20),
        )
        for i in range(3, 6):
            feed(*roots, frame_id=i)
        wait_for("fry-roots")

        progress = [d for t, d in events if t == "recipe.progress"]
        assert [p["current_step"] for p in progress] == ["prep-roots", "fry-roots"]
        assert progress[1]["previous_step"] == "prep-roots"
        assert any(t == "scene" for t, _ in events)
        reasoning = [d for t, d in events if t == "reasoning"]
        assert reasoning[-1]["trigger"] == "scene change" and reasoning[-1]["reasoner"] == "rules"
        assert worker.stats()["assessments"] >= 2
    finally:
        worker.stop()


def test_worker_session_start_resets_progress_and_the_coach_talks():
    events: list[tuple[str, dict]] = []
    perception = PerceptionWorker(NullPerceiver(), LatestFrameBuffer(), lambda t, d: None)
    worker = ReasoningWorker(
        create_reasoner("rules"),
        RECIPE,
        perception,
        lambda t, d: events.append((t, d)),
        ReasoningConfig(interval_s=60, min_interval_s=0.0, use_image=False),
    )
    worker.start()

    def feed(*items, frame_id):
        for fn in perception._listeners:
            fn(result(*items, frame_id=frame_id))

    def wait(cond, timeout=3.0):
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            if cond():
                return
            time.sleep(0.02)
        raise AssertionError(f"timed out; events: {[t for t, _ in events]}")

    try:
        roots = (
            item_at("carrot", "prep"),
            item_at("carrot", "prep", dx=20),
            item_at("red onion", "prep", dx=-20),
        )
        for i in range(3):
            feed(*roots, frame_id=i)
        wait(lambda: worker.latest and worker.latest["current_step"] == "fry-roots")
        assert not [d for t, d in events if t == "feedback"]  # not cooking: silent

        worker.start_session()
        wait(lambda: any(t == "feedback" for t, _ in events))
        said = [d for t, d in events if t == "feedback"]
        assert said[0]["kind"] == "instruction" and said[0]["speak"] is True
        assert said[0]["source"] == "template"  # the worker's default narrator: no LLM
        # Progress restarted from step 1, which the scene already satisfies: the coach
        # announces step 2 (step 1's "First: ..." is stale by then and isn't said).
        wait(
            lambda: any(
                d["message"].startswith("Next: Move the carrots")
                for t, d in events
                if t == "feedback"
            )
        )
        sessions = [d for t, d in events if t == "session"]
        assert sessions[-1]["state"] == "cooking"
        assert sessions[-1]["current_step"] == "fry-roots"
    finally:
        worker.stop()


def test_worker_reports_reasoner_errors():
    class Broken:
        name = "broken"

        def assess(self, ctx):
            raise RuntimeError("model offline")

        def debug(self):
            return {}

    events: list = []
    perception = PerceptionWorker(NullPerceiver(), LatestFrameBuffer(), lambda t, d: None)
    worker = ReasoningWorker(
        Broken(),
        RECIPE,
        perception,
        lambda t, d: events.append((t, d)),
        ReasoningConfig(min_interval_s=0.0, use_image=False),
    )
    worker.start()
    try:
        for fn in perception._listeners:
            fn(result(frame_id=1))
        deadline = time.monotonic() + 3
        while worker.errors == 0 and time.monotonic() < deadline:
            time.sleep(0.02)
        assert worker.state == "error" and "model offline" in worker.last_error
        assert any(t == "log" and "model offline" in d["message"] for t, d in events)
    finally:
        worker.stop()


@pytest.fixture(autouse=True)
def _no_thread_leak():
    before = threading.active_count()
    yield
    deadline = time.monotonic() + 3
    while threading.active_count() > before and time.monotonic() < deadline:
        time.sleep(0.05)


def test_zones_from_markers_beat_detections():
    import numpy as np

    from cooking_assistant.perception.markers import detect_markers, marker_image

    # Draw marker 2 (COOK) as printed: 4 cm at (1, 1) cm on an A4 page, at 20 px/cm.
    ppc = 20
    img = np.full((800, 1200, 3), 255, np.uint8)
    page_x, page_y = 300, 100
    m = marker_image(2, 4 * ppc)
    img[page_y + ppc : page_y + 5 * ppc, page_x + ppc : page_x + 5 * ppc] = m[..., None]
    markers = detect_markers(img)
    assert [mk["id"] for mk in markers] == [2]

    t = SceneTracker(RECIPE, window=1)
    # A wrong "frying pan" detection elsewhere must lose to the marker.
    s = t.update(
        {"frame_id": 1, "markers": markers, "objects": [det("frying pan", (0, 0, 50, 50), 0.9)]}
    )
    x1, y1, x2, y2 = s.zone_boxes["cook"]
    assert abs(x1 - page_x) < 3 and abs(y1 - page_y) < 3
    # ArUco reports the last pixel (not the outer edge) as the far corner, so the marker
    # measures ~1 px small and the page ~1% small: fine for assigning items to zones.
    assert abs(x2 - (page_x + 21 * ppc)) < 0.02 * 21 * ppc
    assert abs(y2 - (page_y + 29.7 * ppc)) < 0.02 * 29.7 * ppc
    assert s.zone_sources["cook"] == "marker"
    # Marker hidden (hand over it) + a detection elsewhere: the zone stays put.
    s = t.update({"frame_id": 2, "objects": [det("frying pan", (0, 0, 50, 50), 0.9)]})
    assert abs(s.zone_boxes["cook"][0] - page_x) < 3


def test_ingredient_card_markers_become_detections():
    import numpy as np

    from cooking_assistant.capture import Frame
    from cooking_assistant.perception.markers import marker_image

    # Two carrot cards (same id) and a red onion card on the PREP page.
    img = np.full((600, 1000, 3), 255, np.uint8)
    for marker_id, x in ((11, 100), (11, 300), (13, 500)):
        img[200:270, x : x + 70] = marker_image(marker_id, 70)[..., None]
    ok, jpeg = cv2.imencode(".jpg", img)
    events: list[tuple[str, dict]] = []
    worker = PerceptionWorker(
        NullPerceiver(),
        LatestFrameBuffer(),
        lambda t, d: events.append((t, d)),
        marker_items=RECIPE.marker_items(),
    )
    results: list[dict] = []
    worker.add_listener(results.append)
    worker._analyse(Frame(id=1, jpeg=jpeg.tobytes()), worker.config)

    objects = results[0]["objects"]
    assert sorted(o["label"] for o in objects) == ["carrot", "carrot", "red onion"]
    assert all(o["score"] == 1.0 and len(o["polygon"]) == 4 for o in objects)

    t = SceneTracker(RECIPE, window=1)
    t.set_manual_zone("prep", [[0, 0], [1, 0], [1, 1], [0, 1]])
    assert t.update(results[0]).zones["prep"] == {"carrot": 2, "red onion": 1}


def test_marker_ids_must_be_unique():
    data = RECIPE.model_dump()
    data["ingredients"][0]["marker"] = 1  # = the PREP zone's marker
    with pytest.raises(ValueError, match="marker ids"):
        type(RECIPE).model_validate(data)


# -- drawn zones --------------------------------------------------------------------------


def frame_result(*items, frame_id=1, markers=None):
    return {
        "frame_id": frame_id,
        "width": 1000,
        "height": 500,
        "objects": list(items),
        "markers": markers or [],
    }


def test_drawn_zone_polygon_assigns_items_by_centre(tmp_path):
    t = SceneTracker(RECIPE, window=1, calibration_file=tmp_path / "zones.json")
    # A tilted quad for PREP over the left half (normalized coords).
    t.set_manual_zone("prep", [[0.05, 0.1], [0.45, 0.05], [0.5, 0.9], [0.1, 0.95]])
    s = t.update(
        frame_result(
            det("carrot", (200, 200, 300, 260)),  # centre (250, 230): inside
            det("tomato", (700, 200, 760, 260)),  # right half: elsewhere
        )
    )
    assert s.zones["prep"] == {"carrot": 1} and s.elsewhere == {"tomato": 1}
    assert s.zone_sources["prep"] == "manual"
    assert s.zone_polygons["prep"][0] == [50.0, 50.0]  # scaled to the 1000×500 frame


def test_smallest_overlapping_zone_wins(tmp_path):
    t = SceneTracker(RECIPE, window=1)
    t.set_manual_zone("prep", [[0, 0], [1, 0], [1, 1], [0, 1]])  # whole frame
    t.set_manual_zone("cook", [[0.4, 0.4], [0.6, 0.4], [0.6, 0.6], [0.4, 0.6]])  # a burner
    s = t.update(frame_result(det("carrot", (480, 230, 520, 270)), det("lemon", (10, 10, 50, 50))))
    assert s.zones["cook"] == {"carrot": 1} and s.zones["prep"] == {"lemon": 1}


def test_drawn_zone_beats_marker_and_persists(tmp_path):
    import json as _json

    path = tmp_path / "zones.json"
    t = SceneTracker(RECIPE, window=1, calibration_file=path)
    t.set_manual_zone("cook", [[0.1, 0.1], [0.2, 0.1], [0.2, 0.2]])
    marker = {"id": 2, "corners": [[600, 100], [640, 100], [640, 140], [600, 140]]}
    s = t.update(frame_result(markers=[marker]))
    assert s.zone_sources["cook"] == "manual"
    assert _json.loads(path.read_text())["zones"]["cook"][0] == [0.1, 0.1]

    reloaded = SceneTracker(RECIPE, window=1, calibration_file=path)
    assert reloaded.manual_zones() == {"cook": [[0.1, 0.1], [0.2, 0.1], [0.2, 0.2]]}
    reloaded.clear_manual_zone("cook")
    s = reloaded.update(frame_result(markers=[marker]))
    assert s.zone_sources["cook"] == "marker"  # back to automatic
    assert _json.loads(path.read_text())["zones"] == {}


def test_drawn_zone_validation():
    t = SceneTracker(RECIPE)
    with pytest.raises(ValueError):
        t.set_manual_zone("prep", [[0, 0], [1, 1]])  # too few points
    with pytest.raises(ValueError):
        t.set_manual_zone("prep", [[0, 0], [2, 0], [0, 1]])  # not normalized
    with pytest.raises(KeyError):
        t.set_manual_zone("stove", [[0, 0], [1, 0], [0, 1]])
