import pytest

from cooking_assistant.session.timers import EventQueue, TimerBoard, parse_duration


@pytest.mark.parametrize(
    "text, seconds",
    [
        ("2:00", 120),
        ("1:30", 90),
        ("90", 90),
        ("90s", 90),
        ("2m", 120),
        ("1m30s", 90),
        ("1.5 min", 90),
        ("1h", 3600),
        (45, 45),
    ],
)
def test_parse_duration(text, seconds):
    assert parse_duration(text) == seconds


@pytest.mark.parametrize("text", ["soon", "0", "-5", "m"])
def test_parse_duration_rejects(text):
    with pytest.raises(ValueError):
        parse_duration(text)


class Clock:
    def __init__(self):
        self.t = 100.0

    def __call__(self):
        return self.t


def test_timer_fires_once_on_the_session_clock():
    clock, fired = Clock(), []
    board = TimerBoard(clock, fired.append)
    timer, replaced = board.set("onions", 120, "check colour")
    assert replaced is None and timer.due_t == 220
    clock.t = 219.9
    assert board.check() == [] and fired == []
    clock.t = 220
    assert [t.label for t in board.check()] == ["onions"]
    clock.t = 300
    assert board.check() == []  # fires only once
    assert fired[0].reminder == "check colour"
    assert board.active() == []


def test_same_label_replaces_and_cancel_by_label_or_id():
    clock, fired = Clock(), []
    board = TimerBoard(clock, fired.append)
    first, _ = board.set("pasta", 600)
    second, replaced = board.set("Pasta", 300)
    assert replaced is first and first.cancelled
    assert [t.id for t in board.active()] == [second.id]
    noodles, _ = board.set("sauce", 900)
    assert board.cancel("pasta") is second
    assert board.cancel(str(noodles.id)) is noodles
    assert board.cancel("nothing") is None
    clock.t = 10_000
    assert board.check() == [] and fired == []


def test_event_queue_delivers_each_event_once():
    q = EventQueue()
    q.push("timer", label="onions")
    q.push("timer", label="pasta")
    assert len(q) == 2
    assert [e["label"] for e in q.take()] == ["onions", "pasta"]
    assert q.take() == []
