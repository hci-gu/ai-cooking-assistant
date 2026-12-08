"""Runs a Reasoner every `interval_s`, or sooner when the scene changes, and the coach
(coach.py) a few times a second on top of its answers."""

from __future__ import annotations

import logging
import threading
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

import cv2
from pydantic import BaseModel, Field

from ..annotate import draw_detections, draw_zones
from ..coach import Coach, Feedback
from ..narrator import Narrator, NarratorConfig, NarratorContext
from ..events import EventType
from ..perception import Detection
from ..perception.worker import PerceptionWorker
from ..recipes import Recipe
from ..scene import SceneTracker
from . import Assessment, Reasoner, ReasoningContext

log = logging.getLogger(__name__)

Publish = Callable[[str, dict[str, Any]], None]


class ReasoningConfig(BaseModel):
    enabled: bool = True
    #: Re-assess at least this often, even if nothing changed.
    interval_s: float = Field(5.0, ge=0.5, le=600)
    #: When the scene changes, re-assess right away, but not more often than this.
    min_interval_s: float = Field(1.5, ge=0.0, le=600)
    #: Send the camera image to the model (vision models only).
    use_image: bool = True


class ReasoningConfigPatch(BaseModel):
    enabled: bool | None = None
    interval_s: float | None = Field(None, ge=0.5, le=600)
    min_interval_s: float | None = Field(None, ge=0.0, le=600)
    use_image: bool | None = None


class ReasoningWorker:
    def __init__(
        self,
        reasoner: Reasoner,
        recipe: Recipe,
        perception: PerceptionWorker,
        publish: Publish,
        config: ReasoningConfig | None = None,
        zones_file: Path | None = None,
        narrator_config: NarratorConfig | None = None,
        narrator_url: str = "http://localhost:1234/v1",
        narrator_model: str = "qwen/qwen3.5-9b",
        narrator_transport: Any = None,
    ) -> None:
        self.reasoner = reasoner
        self.recipe = recipe
        self.perception = perception
        self.scene = SceneTracker(recipe, calibration_file=zones_file)
        self._publish = publish
        self._config = config or ReasoningConfig()
        self._lock = threading.Lock()
        self._stop = threading.Event()
        self._wake = threading.Event()
        self._thread: threading.Thread | None = None
        self._scene_changed = False
        self._run_now = False
        self._last_signature: tuple | None = None
        self.coach = Coach(recipe)
        #: Writes and publishes everything the coach says (an LLM, or the templates).
        self.narrator = Narrator(
            recipe,
            publish,
            context=self._narrator_context,
            still_valid=self.coach.still_valid,
            upcoming=self.coach.upcoming,
            url=narrator_url,
            model=narrator_model,
            # Library default: no network. The CLI defaults to the LLM.
            config=narrator_config or NarratorConfig(mode="templates"),
            transport=narrator_transport,
        )
        self._session_cmd: str | None = None  # "start" | "stop", handled on the loop thread
        self._session_version = -1

        self.state = "idle"  # idle | waiting | thinking | disabled | error
        self.assessments = 0
        self.errors = 0
        self.last_error: str | None = None
        self.last_latency_ms: float | None = None
        self.latest: dict[str, Any] | None = None
        self._assessment: Assessment | None = None
        self._step_since: float | None = None

        perception.add_listener(self._on_detections)

    # -- control --------------------------------------------------------------------------

    @property
    def config(self) -> ReasoningConfig:
        with self._lock:
            return self._config.model_copy()

    def update_config(self, patch: ReasoningConfigPatch) -> ReasoningConfig:
        with self._lock:
            self._config = self._config.model_copy(update=patch.model_dump(exclude_none=True))
        self._wake.set()
        return self.config

    def run_now(self) -> None:
        self._run_now = True
        self._wake.set()

    def start_session(self) -> None:
        """Start cooking: back to step 1, start the clock, the coach starts talking."""
        self._session_cmd = "start"
        self._wake.set()

    def stop_session(self) -> None:
        self._session_cmd = "stop"
        self._wake.set()

    def session(self) -> dict[str, Any]:
        return self.coach.snapshot(time.time())

    def start(self) -> None:
        if self._thread is None:
            self._thread = threading.Thread(target=self._run, name="reasoning", daemon=True)
            self._thread.start()
            self.narrator.start()

    def stop(self, timeout: float = 5.0) -> None:
        self._stop.set()
        self._wake.set()
        if self._thread is not None:
            self._thread.join(timeout)
            self._thread = None
        self.narrator.stop(timeout)

    def stats(self) -> dict[str, Any]:
        return {
            "reasoner": self.reasoner.name,
            "model": getattr(self.reasoner, "model", None),
            "state": self.state,
            "assessments": self.assessments,
            "errors": self.errors,
            "last_error": self.last_error,
            "last_latency_ms": self.last_latency_ms,
        }

    def debug(self) -> dict[str, Any]:
        return self.reasoner.debug()

    # -- inputs ---------------------------------------------------------------------------

    def _on_detections(self, result: dict[str, Any]) -> None:
        # Perception thread: update the scene, wake the loop if the layout changed.
        state = self.scene.update(result)
        self._publish(EventType.SCENE, state.as_dict())
        self.narrator.observe(state, time.time())
        signature = state.signature()
        if signature != self._last_signature:
            self._last_signature = signature
            self._scene_changed = True
            self._wake.set()

    # -- loop -----------------------------------------------------------------------------

    def _run(self) -> None:
        last_run = 0.0
        while not self._stop.is_set():
            self._handle_session()
            self._coach_tick()
            cfg = self.config
            since = time.monotonic() - last_run
            if not cfg.enabled:
                self.state = "disabled"
                trigger = None
            elif self.scene.state.frame_id is None:
                self.state = "waiting"  # no perception result yet
                trigger = None
            elif self._run_now:
                trigger = "manual"
            elif self._scene_changed and since >= cfg.min_interval_s:
                trigger = "scene change"
            elif since >= cfg.interval_s:
                trigger = "interval"
            else:
                trigger = None

            if trigger:
                self._run_now = self._scene_changed = False
                last_run = time.monotonic()
                self._assess(trigger, cfg)
                continue
            self._wake.wait(0.25)
            self._wake.clear()

    # -- session / coach (loop thread only) ------------------------------------------------

    def _handle_session(self) -> None:
        cmd, self._session_cmd = self._session_cmd, None
        if cmd == "start":
            # Forget progress: the reasoner starts again from step 1 (it's forward-only from
            # its previous answer), and re-assesses right away.
            self._assessment = None
            self._step_since = None
            self._run_now = True
            self.narrator.reset()
            self._say(self.coach.start(time.time()))
            self._publish(EventType.LOG, {"level": "info", "message": "cooking started"})
        elif cmd == "stop":
            self._say(self.coach.stop(time.time()))
            self._publish(EventType.LOG, {"level": "info", "message": "cooking stopped"})

    def _coach_tick(self) -> None:
        current = self._assessment.current_step if self._assessment else None
        try:
            self._say(self.coach.update(time.time(), self.scene.state, current))
        except Exception:
            log.exception("coach failed")
        if self.coach.version != self._session_version:
            self._session_version = self.coach.version
            self._publish(EventType.SESSION, self.session())

    def _say(self, feedback: list[Feedback]) -> None:
        self.narrator.submit(feedback)  # it phrases (LLM) and publishes them

    def _narrator_context(self, with_image: bool) -> NarratorContext:
        scene = self.scene.state
        image = self._annotated_frame(scene.frame_id) if with_image else None
        session = self.coach.snapshot(time.time(), scene)  # with "what's still missing"
        return NarratorContext(session=session, scene=scene, image_jpeg=image)

    def _assess(self, trigger: str, cfg: ReasoningConfig) -> None:
        self.state = "thinking"
        scene = self.scene.state
        ctx = ReasoningContext(
            recipe=self.recipe,
            scene=scene,
            image_jpeg=self._annotated_frame(scene.frame_id) if cfg.use_image else None,
            previous=self._assessment,
            seconds_on_step=(time.monotonic() - self._step_since) if self._step_since else None,
        )
        t0 = time.perf_counter()
        try:
            assessment = self.reasoner.assess(ctx)
        except Exception as e:
            self.errors += 1
            self.state = "error"
            message = f"{type(e).__name__}: {e}"
            if message != self.last_error:
                log.exception("reasoning failed")
                self._publish(EventType.LOG, {"level": "error", "message": f"reasoning: {message}"})
            self.last_error = message
            return
        latency = round((time.perf_counter() - t0) * 1000)
        self.assessments += 1
        self.last_latency_ms = latency
        self.last_error = None
        self.state = "idle"

        previous = self._assessment
        self._assessment = assessment
        payload = {
            **assessment.model_dump(),
            "reasoner": self.reasoner.name,
            "model": getattr(self.reasoner, "model", None),
            "latency_ms": latency,
            "trigger": trigger,
            "frame_id": scene.frame_id,
            "image": ctx.image_jpeg is not None,
        }
        self.latest = payload
        self._publish(EventType.REASONING, payload)

        if previous is None or previous.current_step != assessment.current_step:
            self._step_since = time.monotonic()
            self._publish(
                EventType.RECIPE_PROGRESS,
                {
                    "current_step": assessment.current_step,
                    "previous_step": previous.current_step if previous else None,
                    "completed": assessment.completed_steps,
                    "confidence": assessment.confidence,
                    "reasoning": assessment.observation,
                },
            )
        if assessment.feedback and (previous is None or previous.feedback != assessment.feedback):
            self._publish(
                EventType.FEEDBACK,
                {"message": assessment.feedback, "step_id": assessment.current_step},
            )

    def _annotated_frame(self, frame_id: int | None) -> bytes | None:
        """The analysed frame with zones and detections drawn: what a vision model sees."""
        if frame_id is None:
            return None
        frame = self.perception.analysed_frame(frame_id)
        latest = self.perception.latest
        if frame is None:
            return None
        img = frame.image.copy()
        names = {z.id: z.name for z in self.recipe.zones}
        draw_zones(img, [(names[z], b) for z, b in self.scene.state.zone_polygons.items() if b])
        if latest and latest["frame_id"] == frame_id:
            dets = [Detection(**o) for o in latest["objects"]]
            dets = [d for d in dets if not self.recipe.zone_for_label(d.label)]
            draw_detections(img, dets)
        ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 85])
        return buf.tobytes() if ok else frame.jpeg
