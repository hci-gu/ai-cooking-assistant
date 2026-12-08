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


def test_session_notes_persist(clip, tmp_path):
    tl = ReplayTimeline(clip, start_s=3.0)
    tl.start()
    s = Session(tl, tmp_path, crop=None)
    note = s.add_note("onions in")
    assert note["at"] == "0:03"
    again = Session(tl, tmp_path, crop=None)  # e.g. server restarted
    assert [n["text"] for n in again.notes] == ["onions in"]
    tl.stop()
