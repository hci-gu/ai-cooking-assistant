"""HTTP/WebSocket API consumed by the visualizer.

GET  /api/status        source + pipeline status
GET  /api/recipe        active recipe (404 if none)
GET  /stream.mjpg       raw camera feed, re-served (passthrough, no re-encode)
GET  /annotated.mjpg    feed with server-side overlay (debug; what the VLM will see)
GET  /snapshot.jpg      latest frame
GET  /frames/{id}.jpg   a recently *analysed* frame (synced debug view)
GET  /api/perception    perception config + stats + latest detections
PUT  /api/perception    change config live: {enabled, interval_s, confidence, vocabulary}
GET  /api/reasoning     reasoning config + stats + latest answer + scene + debug (prompt/raw)
PUT  /api/reasoning     change config live: {enabled, interval_s, min_interval_s, use_image}
POST /api/reasoning/run re-assess now
GET  /api/zones         recipe zones: drawn polygon (normalized 0-1), how each is located
PUT  /api/zones/{id}    draw a zone: {polygon: [[x, y], ...]} normalized, ≥ 3 points
DELETE /api/zones/{id}  remove the drawn zone (back to marker / detection)
GET  /api/session       cooking session: state, plan (re-baselined schedule), timers, ...
POST /api/session/start start cooking: back to step 1, the coach starts talking
POST /api/session/stop  stop cooking
GET  /api/coach         the coach's voice: config (llm / templates, image, ...) + stats
PUT  /api/coach         change it live: {mode, use_image, watch_s, idle_s, min_gap_s, timeout_s}
WS   /ws                event stream (see events.py)
"""

from __future__ import annotations

import asyncio
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

import cv2
from fastapi import FastAPI, HTTPException, Response, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse
from pydantic import BaseModel

from .annotate import draw_detections, draw_hud
from .capture import Frame
from .events import EventType
from .perception import Detection
from .perception.worker import PerceptionConfigPatch, PerceptionWorker
from .narrator import NarratorConfigPatch
from .reasoning.worker import ReasoningConfigPatch, ReasoningWorker
from .runtime import Runtime

BOUNDARY = "frame"


class ZonePolygon(BaseModel):
    #: ≥ 3 points in normalized image coordinates (0-1, origin top-left).
    polygon: list[list[float]]


def _part(jpeg: bytes) -> bytes:
    return (
        f"--{BOUNDARY}\r\nContent-Type: image/jpeg\r\nContent-Length: {len(jpeg)}\r\n\r\n".encode()
        + jpeg
        + b"\r\n"
    )


def create_app(runtime: Runtime) -> FastAPI:
    @asynccontextmanager
    async def lifespan(app: FastAPI):
        await runtime.start()
        try:
            yield
        finally:
            await runtime.stop()

    app = FastAPI(title="Cooking assistant", lifespan=lifespan)
    # The visualizer dev server proxies to us, but allow direct access too (it's a LAN tool).
    app.add_middleware(
        CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"]
    )

    @app.get("/api/status")
    def status() -> dict:
        return runtime.status()

    @app.get("/api/recipe")
    def recipe() -> dict:
        if runtime.recipe is None:
            raise HTTPException(404, "no recipe loaded")
        return runtime.recipe.model_dump()

    @app.get("/snapshot.jpg")
    def snapshot() -> Response:
        frame = runtime.buffer.latest
        if frame is None:
            raise HTTPException(503, "no frame yet")
        return Response(frame.jpeg, media_type="image/jpeg", headers={"Cache-Control": "no-store"})

    def perception() -> PerceptionWorker:
        if runtime.perception is None:
            raise HTTPException(404, "perception disabled (start with --perceiver ...)")
        return runtime.perception

    def perception_state() -> dict:
        worker = perception()
        return {
            "config": worker.config.model_dump(),
            "stats": worker.stats(),
            "latest": worker.latest,
        }

    @app.get("/api/perception")
    def get_perception() -> dict:
        return perception_state()

    @app.put("/api/perception")
    def put_perception(patch: PerceptionConfigPatch) -> dict:
        config = perception().update_config(patch)
        changed = ", ".join(f"{k}={v}" for k, v in patch.model_dump(exclude_none=True).items())
        runtime.bus.publish(EventType.LOG, {"level": "info", "message": f"perception: {changed}"})
        runtime.bus.publish(EventType.PERCEPTION_CONFIG, config.model_dump())
        return perception_state()

    @app.get("/frames/{frame_id}.jpg")
    def analysed_frame(frame_id: int) -> Response:
        frame = perception().analysed_frame(frame_id)
        if frame is None:
            raise HTTPException(404, "frame not in history")
        # Immutable: a frame id always refers to the same image.
        headers = {"Cache-Control": "public, max-age=3600, immutable"}
        return Response(frame.jpeg, media_type="image/jpeg", headers=headers)

    def reasoning() -> ReasoningWorker:
        if runtime.reasoning is None:
            raise HTTPException(404, "reasoning disabled (start with --reasoner ...)")
        return runtime.reasoning

    def reasoning_state() -> dict:
        worker = reasoning()
        return {
            "config": worker.config.model_dump(),
            "stats": worker.stats(),
            "latest": worker.latest,
            "scene": worker.scene.state.as_dict(),
            "debug": worker.debug(),
        }

    @app.get("/api/reasoning")
    def get_reasoning() -> dict:
        return reasoning_state()

    @app.put("/api/reasoning")
    def put_reasoning(patch: ReasoningConfigPatch) -> dict:
        config = reasoning().update_config(patch)
        changed = ", ".join(f"{k}={v}" for k, v in patch.model_dump(exclude_none=True).items())
        runtime.bus.publish(EventType.LOG, {"level": "info", "message": f"reasoning: {changed}"})
        runtime.bus.publish(EventType.REASONING_CONFIG, config.model_dump())
        return reasoning_state()

    @app.post("/api/reasoning/run")
    def run_reasoning() -> dict:
        reasoning().run_now()
        return {"ok": True}

    @app.get("/api/session")
    def get_session() -> dict:
        return reasoning().session()

    @app.post("/api/session/start")
    def start_session() -> dict:
        reasoning().start_session()
        return {"ok": True}

    @app.post("/api/session/stop")
    def stop_session() -> dict:
        reasoning().stop_session()
        return {"ok": True}

    def coach_state() -> dict:
        narrator = reasoning().narrator
        return {
            "config": narrator.config.model_dump(),
            "stats": narrator.stats(),
            "last_prompt": narrator.last_prompt,
        }

    @app.get("/api/coach")
    def get_coach() -> dict:
        return coach_state()

    @app.put("/api/coach")
    def put_coach(patch: NarratorConfigPatch) -> dict:
        config = reasoning().narrator.update_config(patch)
        changed = ", ".join(f"{k}={v}" for k, v in patch.model_dump(exclude_none=True).items())
        runtime.bus.publish(EventType.LOG, {"level": "info", "message": f"coach: {changed}"})
        runtime.bus.publish(EventType.COACH_CONFIG, config.model_dump())
        return coach_state()

    def zones_state() -> dict:
        worker = reasoning()
        manual = worker.scene.manual_zones()
        state = worker.scene.state
        return {
            "file": str(worker.scene.calibration_file) if worker.scene.calibration_file else None,
            "zones": [
                {
                    "id": z.id,
                    "name": z.name,
                    "description": z.description,
                    "drawn": manual.get(z.id),
                    "source": state.zone_sources.get(z.id),
                }
                for z in worker.recipe.zones
            ],
        }

    @app.get("/api/zones")
    def get_zones() -> dict:
        return zones_state()

    @app.put("/api/zones/{zone_id}")
    def put_zone(zone_id: str, body: ZonePolygon) -> dict:
        try:
            reasoning().scene.set_manual_zone(zone_id, body.polygon)
        except KeyError:
            raise HTTPException(404, f"no zone {zone_id!r} in this recipe") from None
        except ValueError as e:
            raise HTTPException(422, str(e)) from None
        runtime.bus.publish(EventType.LOG, {"level": "info", "message": f"zone {zone_id} drawn"})
        runtime.bus.publish(EventType.SCENE, reasoning().scene.state.as_dict())
        return zones_state()

    @app.delete("/api/zones/{zone_id}")
    def delete_zone(zone_id: str) -> dict:
        try:
            reasoning().scene.clear_manual_zone(zone_id)
        except KeyError:
            raise HTTPException(404, f"no zone {zone_id!r} in this recipe") from None
        message = f"zone {zone_id}: drawing removed"
        runtime.bus.publish(EventType.LOG, {"level": "info", "message": message})
        runtime.bus.publish(EventType.SCENE, reasoning().scene.state.as_dict())
        return zones_state()

    async def mjpeg(render) -> AsyncIterator[bytes]:
        last_id = -1
        while (frame := await runtime.next_frame(last_id)) is not None:
            last_id = frame.id
            yield _part(await render(frame))

    async def raw(frame: Frame) -> bytes:
        return frame.jpeg

    async def annotated(frame: Frame) -> bytes:
        def work() -> bytes:
            img = frame.image.copy()
            stats = runtime.source.stats
            lines = [f"frame {frame.id}", f"{stats.fps:.1f} fps"]
            latest = runtime.perception.latest if runtime.perception else None
            if latest:
                age = frame.id - latest["frame_id"]
                lines.append(f"detections from frame {latest['frame_id']} ({age} frames old)")
                draw_detections(img, [Detection(**o) for o in latest["objects"]])
            draw_hud(img, lines)
            ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 80])
            return buf.tobytes() if ok else frame.jpeg

        return await asyncio.to_thread(work)

    headers = {"Cache-Control": "no-store", "X-Accel-Buffering": "no"}
    media_type = f"multipart/x-mixed-replace; boundary={BOUNDARY}"

    @app.get("/stream.mjpg")
    def stream() -> StreamingResponse:
        return StreamingResponse(mjpeg(raw), media_type=media_type, headers=headers)

    @app.get("/annotated.mjpg")
    def annotated_stream() -> StreamingResponse:
        return StreamingResponse(mjpeg(annotated), media_type=media_type, headers=headers)

    @app.websocket("/ws")
    async def ws(websocket: WebSocket) -> None:
        await websocket.accept()
        queue = runtime.bus.subscribe()
        try:
            await websocket.send_json(
                {
                    "id": 0,
                    "ts": 0,
                    "type": EventType.HELLO,
                    "data": {
                        "recipe": runtime.recipe.model_dump() if runtime.recipe else None,
                        "perception": perception_state() if runtime.perception else None,
                        "reasoning": reasoning_state() if runtime.reasoning else None,
                        "session": runtime.reasoning.session() if runtime.reasoning else None,
                        "coach": coach_state() if runtime.reasoning else None,
                        "status": runtime.status(),
                        "history": [e.model_dump() for e in runtime.bus.history],
                    },
                }
            )
            while True:
                event = await queue.get()
                await websocket.send_text(event.model_dump_json())
        except WebSocketDisconnect:
            pass
        finally:
            runtime.bus.unsubscribe(queue)

    return app
