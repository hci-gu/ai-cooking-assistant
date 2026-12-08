import cv2
import numpy as np
import pytest

from cooking_assistant.capture.mjpeg import MultipartJpegParser, boundary_from_content_type


def jpeg(value: int = 0) -> bytes:
    img = np.full((8, 8, 3), value, np.uint8)
    return cv2.imencode(".jpg", img)[1].tobytes()


def part(body: bytes, boundary: str = "--frame", content_length: bool = True) -> bytes:
    headers = "Content-Type: image/jpeg\r\n"
    if content_length:
        headers += f"Content-Length: {len(body)}\r\n"
    return f"{boundary}\r\n{headers}\r\n".encode() + body + b"\r\n"


@pytest.mark.parametrize(
    "header,expected",
    [
        ("multipart/x-mixed-replace;boundary=boundarydonotcross", b"--boundarydonotcross"),
        ('multipart/x-mixed-replace; boundary="frame"', b"--frame"),
        ("multipart/x-mixed-replace; boundary=--myboundary", b"--myboundary"),
        ("image/jpeg", None),
    ],
)
def test_boundary_from_content_type(header, expected):
    assert boundary_from_content_type(header) == expected


@pytest.mark.parametrize("content_length", [True, False])
def test_parses_frames_split_across_arbitrary_chunks(content_length):
    frames = [jpeg(i * 40) for i in range(5)]
    stream = b"".join(part(f, content_length=content_length) for f in frames)
    # Without Content-Length a frame is only complete once the next boundary arrives.
    stream += b"--frame\r\n"

    parser = MultipartJpegParser(b"--frame")
    out = []
    for i in range(0, len(stream), 7):  # tiny, misaligned chunks
        out += parser.feed(stream[i : i + 7])
    assert out == frames


def test_skips_non_jpeg_parts():
    parser = MultipartJpegParser(b"--frame")
    good = jpeg()
    out = parser.feed(part(b"not a jpeg") + part(good))
    assert out == [good]
