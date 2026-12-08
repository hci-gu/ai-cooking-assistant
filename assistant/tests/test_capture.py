import threading
import time

import numpy as np

from cooking_assistant.capture import Frame, LatestFrameBuffer, MjpegHttpSource
from cooking_assistant.devtools.fake_camera import PatternSource, make_server


def test_buffer_returns_newest_and_drops_stale():
    buf = LatestFrameBuffer()
    img = np.zeros((4, 4, 3), np.uint8)
    for i in range(1, 4):
        buf.publish(Frame.from_image(i, img))
    assert buf.wait_next(after_id=0, timeout=0.1).id == 3  # skips 1 and 2
    assert buf.wait_next(after_id=3, timeout=0.05) is None


def test_buffer_wait_next_wakes_on_publish():
    buf = LatestFrameBuffer()
    img = np.zeros((4, 4, 3), np.uint8)
    threading.Timer(0.05, lambda: buf.publish(Frame.from_image(1, img))).start()
    frame = buf.wait_next(timeout=2)
    assert frame is not None and frame.id == 1


def test_frame_decodes_lazily():
    img = np.full((10, 20, 3), 128, np.uint8)
    f = Frame.from_image(1, img)
    g = Frame(id=2, jpeg=f.jpeg)
    assert g._image is None
    assert g.size == (20, 10)
    assert g.image.shape == (10, 20, 3)


def test_mjpeg_source_against_fake_camera_with_reconnect():
    """End-to-end over real HTTP: fake camera → MjpegHttpSource; then kill + restart server."""
    cam_buf = LatestFrameBuffer()
    pattern = PatternSource(cam_buf, width=320, height=240, fps=30)
    pattern.start()
    server = make_server(pattern, host="127.0.0.1", port=0)
    port = server.server_address[1]
    threading.Thread(target=server.serve_forever, daemon=True).start()

    states: list[bool] = []
    buf = LatestFrameBuffer()
    src = MjpegHttpSource(
        f"http://127.0.0.1:{port}/stream", buf, on_state=lambda c, e: states.append(c)
    )
    src.start()
    try:
        first = buf.wait_next(timeout=5)
        assert first is not None
        assert first.size == (320, 240)
        later = buf.wait_next(first.id, timeout=2)
        assert later is not None and later.id > first.id
        assert src.stats.connected and states == [True]

        # Camera goes away: end the active stream and stop accepting connections.
        server.closing.set()
        server.shutdown()
        server.server_close()
        deadline = time.monotonic() + 5
        while src.stats.connected and time.monotonic() < deadline:
            time.sleep(0.05)
        assert not src.stats.connected
        assert states == [True, False]
        last_before_outage = buf.latest.id

        # Camera comes back on the same port → source reconnects by itself.
        server2 = make_server(pattern, host="127.0.0.1", port=port)
        threading.Thread(target=server2.serve_forever, daemon=True).start()
        try:
            after = buf.wait_next(last_before_outage, timeout=10)
            assert after is not None
            assert states == [True, False, True]
            assert src.stats.reconnects >= 1
        finally:
            server2.closing.set()
            server2.shutdown()
            server2.server_close()
    finally:
        src.stop()
        pattern.stop()


def test_stats_fps_uses_sliding_window():
    from cooking_assistant.capture import SourceStats

    s = SourceStats()
    now = time.monotonic()
    # 10 frames at 20 fps, delivered in one burst at the end must not read as thousands of fps.
    for i in range(10):
        s.record_frame(now - 0.45 + i * 0.05)
    assert 19 < s.fps < 21
    s.record_frame(now + 0.0001)
    assert s.fps < 25


def test_source_drops_corrupt_jpegs():
    buffer = LatestFrameBuffer()
    source = MjpegHttpSource("http://unused.invalid/stream", buffer)
    good = Frame.from_image(0, np.zeros((8, 8, 3), np.uint8)).jpeg

    source._emit_jpeg(good[: len(good) // 2])  # truncated: no end-of-image marker
    source._emit_jpeg(b"garbage" + good)  # no start-of-image marker
    assert buffer.latest is None
    assert source.stats.bad_frames == 2

    source._emit_jpeg(good + b"\r\n")  # trailing padding is fine
    assert buffer.latest is not None
    assert buffer.latest.size == (8, 8)
