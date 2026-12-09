import numpy as np

from cooking_assistant.session.stove import StoveWatcher

BOX = (0.25, 0.25, 0.75, 0.75)  # the middle of a 200x200 frame: pixels 50-150


def hob(pan: bool = False, hand: bool = False) -> np.ndarray:
    img = np.full((200, 200, 3), 40, np.uint8)  # dark hob
    if pan:
        img[70:130, 60:140] = 200  # a big bright pan in the stove area
    if hand:
        img[50:150, 50:120] = 160  # an arm reaching across
    return img


def run(watcher, frames, t0=0.0, dt=0.5):
    """Feed (count, image) pairs at `dt` steps; return (time, change) of what fired."""
    fired, t = [], t0
    for count, image in frames:
        for _ in range(count):
            change = watcher.feed(t, image)
            if change is not None:
                fired.append((t, change))
            t += dt
    return fired, t


def test_quiet_hob_never_fires():
    fired, _ = run(StoveWatcher(BOX), [(120, hob())])
    assert fired == []


def test_pan_going_on_fires_once_after_the_hold():
    w = StoveWatcher(BOX, hold_s=3, cooldown_s=30, window_s=2)
    fired, _ = run(w, [(10, hob()), (60, hob(pan=True))])
    assert len(fired) == 1
    t, change = fired[0]
    # in at 5.0 s; the 2 s median needs ~1 s to flip, then a 3 s hold
    assert 8.0 <= t <= 10.5
    assert change.since_t == 0.0 and change.change > 0.2
    # the pan is now the reference: leaving it there doesn't fire again
    assert w.feed(100.0, hob(pan=True)) is None


def test_a_passing_hand_is_ignored():
    w = StoveWatcher(BOX, hold_s=3, window_s=3)
    fired, _ = run(w, [(10, hob()), (2, hob(hand=True)), (40, hob())])
    assert fired == []


def test_cooldown_then_pan_coming_off_fires_too():
    w = StoveWatcher(BOX, hold_s=2, cooldown_s=30, window_s=1)
    fired, t = run(w, [(4, hob()), (8, hob(pan=True))])
    assert len(fired) == 1
    # taken off again right away: held back by the cooldown, then reported
    more, _ = run(w, [(100, hob())], t0=t)
    assert len(more) == 1
    assert more[0][0] >= fired[0][0] + 30
    assert more[0][1].since_t == fired[0][0]
