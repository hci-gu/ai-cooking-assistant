import asyncio
import json
import threading
import time
from pathlib import Path

import httpx
import pytest
import uvicorn
import websockets

from cooking_assistant.capture import LatestFrameBuffer
from cooking_assistant.capture.mjpeg import MultipartJpegParser, boundary_from_content_type
from cooking_assistant.devtools.fake_camera import PatternSource, make_server
from cooking_assistant.perception.blobs import BlobPerceiver
from cooking_assistant.perception.worker import PerceptionConfig
from cooking_assistant.recipes import load_recipe
from cooking_assistant.runtime import Runtime
from cooking_assistant.server import create_app


@pytest.fixture
def fake_camera_url():
    buf = LatestFrameBuffer()
    pattern = PatternSource(buf, width=320, height=240, fps=30)
    pattern.start()
    server = make_server(pattern, host="127.0.0.1", port=0)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{server.server_address[1]}/stream"
    server.closing.set()
    server.shutdown()
    server.server_close()
    pattern.stop()


@pytest.fixture
def assistant_url(fake_camera_url):
    recipe = load_recipe(Path(__file__).parent.parent / "recipes" / "tomato-pasta.yaml")
    config = PerceptionConfig(interval_s=0.2, confidence=0.5)
    app = create_app(Runtime(fake_camera_url, recipe, BlobPerceiver(), config))
    config = uvicorn.Config(app, host="127.0.0.1", port=0, log_level="warning")
    server = uvicorn.Server(config)
    thread = threading.Thread(target=server.run, daemon=True)
    thread.start()
    deadline = time.monotonic() + 10
    while not server.started and time.monotonic() < deadline:
        time.sleep(0.01)
    port = server.servers[0].sockets[0].getsockname()[1]
    yield f"http://127.0.0.1:{port}"
    server.should_exit = True
    thread.join(5)


def read_frames(url: str, n: int) -> list[bytes]:
    frames: list[bytes] = []
    with httpx.stream("GET", url, timeout=5) as resp:
        parser = MultipartJpegParser(boundary_from_content_type(resp.headers["content-type"]))
        for chunk in resp.iter_raw():
            frames += parser.feed(chunk)
            if len(frames) >= n:
                return frames
    return frames


def test_status_and_recipe(assistant_url):
    assert httpx.get(f"{assistant_url}/api/recipe").json()["title"] == "Quick tomato pasta"
    status = httpx.get(f"{assistant_url}/api/status").json()
    assert status["source"]["spec"].endswith("/stream")


@pytest.mark.parametrize("path", ["/stream.mjpg", "/annotated.mjpg"])
def test_streams_serve_jpegs(assistant_url, path):
    frames = read_frames(assistant_url + path, 3)
    assert len(frames) == 3
    assert all(f.startswith(b"\xff\xd8") for f in frames)


async def test_websocket_hello_and_events(assistant_url):
    async with websockets.connect(assistant_url.replace("http", "ws", 1) + "/ws") as ws:
        hello = json.loads(await ws.recv())
        assert hello["type"] == "hello"
        assert hello["data"]["recipe"]["title"] == "Quick tomato pasta"
        types = {e["type"] for e in hello["data"]["history"]}
        for _ in range(5):
            types.add(json.loads(await asyncio.wait_for(ws.recv(), 3))["type"])
        assert {"status", "recipe.loaded", "source.connected"} <= types


def test_perception_api_and_synced_frames(assistant_url):
    # Vocabulary comes from the recipe + base items; blobs finds onion/tomato(es)/basil.
    state = httpx.get(f"{assistant_url}/api/perception").json()
    assert "onion" in state["config"]["vocabulary"] and "knife" in state["config"]["vocabulary"]

    deadline = time.monotonic() + 5
    while (latest := httpx.get(f"{assistant_url}/api/perception").json()["latest"]) is None:
        assert time.monotonic() < deadline, "no detections"
        time.sleep(0.1)
    assert {o["label"] for o in latest["objects"]} == {"onion", "tomato", "basil"}

    frame = httpx.get(f"{assistant_url}/frames/{latest['frame_id']}.jpg")
    assert frame.status_code == 200 and frame.content.startswith(b"\xff\xd8")
    assert httpx.get(f"{assistant_url}/frames/999999.jpg").status_code == 404

    r = httpx.put(
        f"{assistant_url}/api/perception", json={"vocabulary": ["basil"], "interval_s": 0.1}
    )
    assert r.status_code == 200 and r.json()["config"]["vocabulary"] == ["basil"]
    assert httpx.put(f"{assistant_url}/api/perception", json={"interval_s": 0}).status_code == 422


async def test_websocket_streams_detections(assistant_url):
    async with websockets.connect(assistant_url.replace("http", "ws", 1) + "/ws") as ws:
        hello = json.loads(await ws.recv())
        assert hello["data"]["perception"]["config"]["interval_s"] == 0.2
        for _ in range(30):
            event = json.loads(await asyncio.wait_for(ws.recv(), 3))
            if event["type"] == "detections":
                assert event["data"]["perceiver"] == "blobs"
                assert len(event["data"]["objects"]) == 3
                return
        raise AssertionError("no detections event")


@pytest.fixture
def zones_assistant_url(fake_camera_url, tmp_path):
    from cooking_assistant.reasoning import create_reasoner
    from cooking_assistant.reasoning.worker import ReasoningConfig

    recipe = load_recipe(Path(__file__).parent.parent / "recipes" / "debug-zones.yaml")
    runtime = Runtime(
        fake_camera_url,
        recipe,
        BlobPerceiver(),
        PerceptionConfig(interval_s=0.2),
        create_reasoner("rules"),
        ReasoningConfig(use_image=False),
        zones_file=tmp_path / "zones.json",
    )
    config = uvicorn.Config(create_app(runtime), host="127.0.0.1", port=0, log_level="warning")
    server = uvicorn.Server(config)
    thread = threading.Thread(target=server.run, daemon=True)
    thread.start()
    deadline = time.monotonic() + 10
    while not server.started and time.monotonic() < deadline:
        time.sleep(0.01)
    yield f"http://127.0.0.1:{server.servers[0].sockets[0].getsockname()[1]}", tmp_path
    server.should_exit = True
    thread.join(5)


def test_zones_api(zones_assistant_url):
    url, tmp = zones_assistant_url
    zones = httpx.get(f"{url}/api/zones").json()
    assert [z["id"] for z in zones["zones"]] == ["prep", "cook", "done"]
    assert all(z["drawn"] is None for z in zones["zones"])

    poly = [[0.1, 0.1], [0.3, 0.1], [0.3, 0.5], [0.1, 0.5]]
    r = httpx.put(f"{url}/api/zones/cook", json={"polygon": poly})
    assert r.status_code == 200
    cook = next(z for z in r.json()["zones"] if z["id"] == "cook")
    assert cook["drawn"] == poly
    assert (tmp / "zones.json").exists()

    assert httpx.put(f"{url}/api/zones/cook", json={"polygon": poly[:2]}).status_code == 422
    assert httpx.put(f"{url}/api/zones/stove", json={"polygon": poly}).status_code == 404
    r = httpx.delete(f"{url}/api/zones/cook")
    assert next(z for z in r.json()["zones"] if z["id"] == "cook")["drawn"] is None


def test_session_api(zones_assistant_url):
    url, _ = zones_assistant_url
    assert httpx.get(f"{url}/api/session").json()["state"] == "idle"
    assert httpx.post(f"{url}/api/session/start").json() == {"ok": True}
    deadline = time.monotonic() + 3
    while httpx.get(f"{url}/api/session").json()["state"] != "cooking":
        assert time.monotonic() < deadline, "session did not start"
        time.sleep(0.05)
    session = httpx.get(f"{url}/api/session").json()
    assert session["current_step"] == "prep-roots"
    assert [p["status"] for p in session["plan"]][0] == "current"
    httpx.post(f"{url}/api/session/stop")
    deadline = time.monotonic() + 3
    while httpx.get(f"{url}/api/session").json()["state"] != "idle":
        assert time.monotonic() < deadline, "session did not stop"
        time.sleep(0.05)
