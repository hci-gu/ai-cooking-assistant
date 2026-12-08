from cooking_assistant.session.listener import Conversation, is_noise, is_stop, parse_wake


def test_parse_wake_variants():
    assert parse_wake("Hey Claude, how long does the pasta need?") == (
        True,
        "how long does the pasta need?",
    )
    assert parse_wake("hey cloud set a timer") == (True, "set a timer")
    assert parse_wake("Claude! Is it done?") == (True, "Is it done?")
    assert parse_wake("Hey Claude.") == (True, "")
    assert parse_wake("I think the claude is fine")[0] is False
    assert parse_wake("Should I add the garlic?") == (False, "Should I add the garlic?")


def test_stop_and_noise():
    assert is_stop("stop") and is_stop("Please stop.") and is_stop("that's enough")
    assert not is_stop("stop the timer for the pasta")
    assert is_noise("Thank you.") and is_noise("") and not is_noise("salt?")


def test_wake_with_question_goes_straight_to_claude():
    c = Conversation()
    (a,) = c.on_turn("Hey Claude, how long for the pasta?", now=0)
    assert (a.kind, a.text, a.mode) == ("heard", "how long for the pasta?", "wake")
    assert c.state == "idle"


def test_bare_wake_acks_then_takes_next_turn():
    c = Conversation()
    assert [a.kind for a in c.on_turn("Hey Claude.", now=0)] == ["ack"]
    assert c.state == "active"
    # Started talking over our "Yes?": the echo is stripped, the question kept.
    (a,) = c.on_turn("Yes? Should I salt the water?", now=2, while_speaking=True)
    assert (a.kind, a.text, a.mode) == ("heard", "Should I salt the water?", "after_wake")


def test_active_window_expires():
    c = Conversation(active_window_s=5)
    c.on_turn("hey claude", now=0)
    assert c.on_turn("so anyway, the weather", now=10) == []


def test_ignores_talk_not_addressed_to_claude():
    c = Conversation()
    assert c.on_turn("Can you pass me the salt?", now=0) == []
    assert c.on_turn("thank you", now=1) == []


def test_followup_answer_without_wake_word():
    c = Conversation(followup_window_s=8)
    c.open_followup(now=0)
    (a,) = c.on_turn("Yes please, ten minutes.", now=3)
    assert (a.kind, a.mode) == ("heard", "followup")
    assert c.on_turn("and another thing", now=4) == []  # window used up


def test_while_speaking_only_stop_counts():
    c = Conversation()
    assert c.on_turn("Hey Claude, how long?", now=0, while_speaking=True) == []
    (a,) = c.on_turn("the onions are soft. Hey Claude, stop", now=1, while_speaking=True)
    assert a.kind == "stop"
    (b,) = c.on_turn("Hey Claude, be quiet", now=5)
    assert b.kind == "stop"
