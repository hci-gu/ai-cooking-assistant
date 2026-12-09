import json
import threading
from http.server import ThreadingHTTPServer

import httpx
import pytest

from cooking_assistant.session.viewer import (
    Viewer,
    _timers,
    find_sessions,
    load_session,
    make_handler,
)


def _entry(i, kind, t, text="", **extra):
    return {"id": i, "kind": kind, "t": t, "at": "", "wall": 1000 + t, "text": text, **extra}


def test_timers_from_old_text_entries():
    journal = [
        _entry(1, "set_timer", 415.9, "⏲ pasta water 8:00, counting from 6:04"),
        _entry(2, "set_timer", 461.6, "⏲ onion 2:30, counting from 7:25"),
        _entry(3, "timer", 595.4, "⏰ onion (2:30) rang"),
        _entry(4, "cancel_timer", 781.7, "✕ pasta water"),
        _entry(5, "set_timer", 800, "⏲ sauce 5:00"),
        _entry(6, "set_timer", 830, "⏲ sauce 10:00 (replaced the running one, 4:30 left)"),
        _entry(7, "note", 900, "still going"),
    ]
    water, onion, sauce, sauce2 = _timers(journal)
    assert (water["label"], water["start_t"], water["due_t"]) == ("pasta water", 364, 844)
    assert (water["end"], water["end_t"]) == ("cancelled", 781.7)
    assert (onion["start_t"], onion["end"], onion["end_t"]) == (445, "rang", 595.4)
    assert (sauce["start_t"], sauce["end"], sauce["end_t"]) == (800, "replaced", 830)
    # still running when the journal stops: the bar ends at the last entry
    assert (sauce2["due_t"], sauce2["end"], sauce2["end_t"]) == (1430, "running", 900)


def test_timers_from_structured_entries():
    journal = [
        _entry(
            1,
            "set_timer",
            10,
            "⏲ x",
            timer_id=1,
            label="Pasta (big pot)",
            duration_s=60,
            started_t=5,
            due_t=65,
        ),
        _entry(2, "timer", 65, "⏰ x", timer_id=1, label="Pasta (big pot)"),
    ]
    (tm,) = _timers(journal)
    assert (tm["label"], tm["start_t"], tm["due_t"], tm["end"]) == (
        "Pasta (big pot)",
        5,
        65,
        "rang",
    )


@pytest.fixture
def session(tmp_path):
    d = tmp_path / "sessions" / "20261208-120000-replay"
    (d / "state").mkdir(parents=True)
    (d / "images").mkdir()
    (d / "images" / "0003-0m30s-get_frame.jpg").write_bytes(b"\xff\xd8fake")
    (d / "state" / "0001-0m40s.md").write_text("## Dish\npasta\n")
    (d / "state" / "0002-1m40s.md").write_text("## Dish\nspaghetti bolognese\n")
    (d / "session.json").write_text(json.dumps({"mode": "replay", "speed": 2.0}))
    journal = [
        _entry(1, "session_status", 28, "checked"),
        _entry(2, "say", 35, "Hi, I'm watching.", source="claude"),
        _entry(3, "get_frame", 30, "frame", image="images/0003-0m30s-get_frame.jpg"),
        _entry(4, "state", 40, "state v1", version=1, file="state/0001-0m40s.md"),
        _entry(5, "stove", 90, "the hob looks different"),
        _entry(6, "wake", 90, "woke: the hob changed"),
        _entry(7, "say", 95, "Onions in, nice.", source="claude"),
        _entry(8, "state", 100, "state v2", version=2, file="state/0002-1m40s.md"),
        _entry(9, "heard", 120, "how long?", mode="wake"),
        _entry(10, "say", 121, "About ten minutes.", source="claude"),
    ]
    (d / "journal.jsonl").write_text("".join(json.dumps(e) + "\n" for e in journal))
    (tmp_path / "sessions" / "not-a-session").mkdir()
    return d


def test_load_session_groups_turns_and_diffs_memory(session):
    m = load_session(session, transcript=False)
    groups = [(e["group"], e["kind"]) for e in m["entries"]]
    # start; the hob change + wake open turn 1; the cook speaking opens turn 2
    assert [g for g, k in groups if k in ("stove", "wake")] == [1, 1]
    assert [g for g, k in groups if k == "heard"] == [2]
    assert [e["trigger"] for e in m["entries"] if e["kind"] == "say"] == [False, False, False]
    v2 = next(e for e in m["entries"] if e.get("version") == 2)
    assert v2["diff"] == [["-", "pasta"], ["+", "spaghetti bolognese"]]
    assert [s["version"] for s in m["states"]] == [1, 2]
    assert m["counts"]["said"] == 3 and m["counts"]["heard"] == 1
    assert m["has_room"] is False


def test_find_sessions(session):
    assert find_sessions(session) == (session.parent.resolve(), session.name)
    assert find_sessions(session.parent) == (session.parent.resolve(), session.name)
    with pytest.raises(SystemExit):
        find_sessions(session.parent / "not-a-session")


def test_http(session):
    root, default = find_sessions(session.parent)
    httpd = ThreadingHTTPServer(("127.0.0.1", 0), make_handler(Viewer(root, default, False)))
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    base = f"http://127.0.0.1:{httpd.server_address[1]}"
    try:
        assert "Cooking session" in httpx.get(base + "/").text
        assert httpx.get(base + "/api/sessions").json() == [
            {"name": session.name, "mode": "replay", "default": True}
        ]
        model = httpx.get(base + "/api/session").json()
        assert model["name"] == session.name and len(model["entries"]) == 10
        img = httpx.get(f"{base}/files/{session.name}/images/0003-0m30s-get_frame.jpg")
        assert img.status_code == 200 and img.headers["content-type"] == "image/jpeg"
        # nothing outside the session folder, and no unknown sessions
        assert httpx.get(f"{base}/files/{session.name}/..%2F..%2Fx").status_code == 404
        assert httpx.get(f"{base}/api/session?s=..").status_code == 404
        assert httpx.get(f"{base}/api/session?s=not-a-session").status_code == 404
        # no video for this session
        assert httpx.get(f"{base}/room.jpg?s={session.name}&t=10").status_code == 404
        assert httpx.get(f"{base}/room.jpg?s={session.name}&t=soon").status_code == 400
    finally:
        httpd.shutdown()
        httpd.server_close()
