import json

import cv2
import numpy as np
import pytest

from cooking_assistant.session import images
from cooking_assistant.session.server import BadTime, Session, fmt_t, parse_when
from cooking_assistant.session.timeline import ReplayTimeline


def test_parse_when():
    assert parse_when("now", 600) == 600
    assert parse_when("-90", 600) == 510
    assert parse_when("-1:30", 600) == 510
    assert parse_when("12:34", 600) == 754
    assert parse_when("1:02:03", 600) == 3723
    assert parse_when(-30, 600) == 570
    with pytest.raises(BadTime):
        parse_when("soon", 600)


def test_fmt_t():
    assert fmt_t(0) == "0:00"
    assert fmt_t(754.4) == "12:34"
    assert fmt_t(3723) == "1:02:03"


def test_crop_fit_sheet():
    img = np.zeros((720, 1280, 3), np.uint8)
    c = images.crop(img, images.parse_box("0.5,0,1,0.5"))
    assert c.shape[:2] == (360, 640)
    assert images.fit(c, 320).shape[:2] == (180, 320)
    assert images.fit(c, 2000).shape[:2] == (360, 640)  # never enlarges
    sheet = images.contact_sheet([c] * 5, cols=3, gap=4)
    assert sheet.shape[:2] == (2 * 360 + 4, 3 * 640 + 8)
    with pytest.raises(ValueError):
        images.parse_box("0.5,0,0.4,1")


@pytest.fixture
def clip(tmp_path):
    """10 s @ 10 fps; each frame's brightness encodes its index."""
    path = tmp_path / "clip.mp4"
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), 10, (64, 48))
    for i in range(100):
        writer.write(np.full((48, 64, 3), i * 2, np.uint8))
    writer.release()
    (tmp_path / "clip.json").write_text(json.dumps({"started_at_unix": 1_000_000.0}))
    return path


def test_replay_timeline_clock_and_lookback(clip):
    tl = ReplayTimeline(clip, start_s=5.0, speed=1.0)
    tl.start()
    assert tl.duration == pytest.approx(10.0)
    assert 5.0 <= tl.now() < 5.5
    assert tl.started_at == 1_000_000.0  # from the recorder's sidecar
    f = tl.frame_at(2.0)
    assert f.t == pytest.approx(2.0)
    assert abs(int(f.image.mean()) - 40) <= 3  # frame 20
    assert tl.frame_at(9.0).t <= tl.now()  # never the future
    tl.stop()


def test_session_journal_notes_and_images_persist(clip, tmp_path):
    tl = ReplayTimeline(clip, start_s=3.0)
    tl.start()
    s = Session(tl, tmp_path, crop=None)
    note = s.add_note("onions in")
    assert note["at"] == "0:03"
    seen = s.log("get_frame", "frame at 0:03", jpeg=b"\xff\xd8fake")
    assert (tmp_path / seen["image"]).read_bytes() == b"\xff\xd8fake"
    again = Session(tl, tmp_path, crop=None)  # e.g. server restarted
    assert again.notes_text() == "0:03  onions in"
    assert [e["kind"] for e in again.journal] == ["note", "get_frame"]
    tl.stop()


def test_state_versions_and_timers(clip, tmp_path):
    tl = ReplayTimeline(clip, start_s=2.0)
    tl.start()
    s = Session(tl, tmp_path, crop=None)
    assert "## Dish" in s.state_text()  # template before the first update
    s.update_state("## Dish\nbolognese\n", reason="cook told me")
    s.timers.set("onions", 120)
    entry = s.update_state("## Dish\nbolognese for 6\n", reason="portions")
    assert entry["version"] == 2 and entry["reason"] == "portions"
    assert (tmp_path / "state.md").read_text() == "## Dish\nbolognese for 6\n"
    assert len(list((tmp_path / "state").glob("*.md"))) == 2
    text = s.state_text()
    assert "bolognese for 6" in text and "onions: 2:00 left" in text
    tl.stop()


def test_say_without_voice_and_heard_events(clip, tmp_path):
    tl = ReplayTimeline(clip)
    tl.start()
    s = Session(tl, tmp_path, crop=None)
    assert "no voice" in s.say("hello", reason="greeting")
    s.heard("how long for the pasta?", mode="wake")
    (event,) = s.events.take()
    assert event["kind"] == "heard" and event["text"] == "how long for the pasta?"
    kinds = [(e["kind"], e.get("reason") or e.get("mode")) for e in s.journal]
    assert kinds == [("say", "greeting"), ("heard", "wake")]
    tl.stop()


def test_http_tell_wait_and_activity(clip, tmp_path):
    from starlette.testclient import TestClient

    from cooking_assistant.session.server import build_server

    tl = ReplayTimeline(clip)
    tl.start()
    s = Session(tl, tmp_path, crop=None)
    with TestClient(build_server(s).streamable_http_app()) as client:
        assert client.post("/tell", json={"text": "is it done?"}).json()["ok"]
        waited = client.get("/events/wait", params={"timeout": "5"}).json()
        assert waited["events"][0]["text"] == "is it done?"
        items = client.get("/activity").json()["items"]
        assert [i["kind"] for i in items] == ["heard", "wake"]
        assert "## Dish" in client.get("/state").text
    tl.stop()


def test_stove_area_persists_and_is_drawn(clip, tmp_path):
    tl = ReplayTimeline(clip)
    tl.start()
    s = Session(tl, tmp_path, crop=(0.0, 0.0, 0.5, 1.0))
    assert s.stove is None and s.stove_watcher is None
    s.set_stove((0.5, 0.1, 0.9, 0.6))
    again = Session(tl, tmp_path, crop=None)  # e.g. server restarted
    assert again.stove == (0.5, 0.1, 0.9, 0.6) and again.stove_watcher is not None
    f = tl.frame_at(tl.now())
    assert s.areas_view(f, max_side=64, grid=True).shape[:2] == (48, 64)
    assert s.stove_view(f).size > 0
    tl.stop()


def test_http_wait_reports_stove_events_and_area(clip, tmp_path):
    from starlette.testclient import TestClient

    from cooking_assistant.session.server import build_server
    from cooking_assistant.session.stove import StoveChange

    tl = ReplayTimeline(clip)
    tl.start()
    s = Session(tl, tmp_path, crop=None)
    with TestClient(build_server(s).streamable_http_app()) as client:
        assert client.get("/status").json()["stove_area"] is None
        s.set_stove((0.5, 0.1, 0.9, 0.6))
        s._stove_changed(StoveChange(t=0.5, since_t=0.0, change=0.31), tl.frame_at(0.5))
        waited = client.get("/events/wait", params={"timeout": "5"}).json()
        (event,) = waited["events"]
        assert event["kind"] == "stove" and event["since"] == "0:00"
        assert waited["stove_area"] == [0.5, 0.1, 0.9, 0.6]
        kinds = [i["kind"] for i in client.get("/activity").json()["items"]]
        assert kinds == ["stove", "wake"]
    tl.stop()
