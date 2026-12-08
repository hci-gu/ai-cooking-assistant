"""Always-on, local "Hey Claude" listening.

    mic (16 kHz) → Silero VAD (speech turns) → Parakeet speech-to-text, per turn
      → starts with "Hey Claude"? ─ no ─→ dropped (never stored, never sent)
                                 └ yes ─→ rest of the sentence → "cook said" event → Claude
                                          (just "Hey Claude": say "Yes?" and take the next turn)

Everything runs on this machine; only the sentence addressed to Claude becomes an event (in
the journal and to Claude). No audio is written to disk.

Conversation states (`Conversation`, pure logic, unit-tested):

    idle      only turns starting with the wake phrase count
    active    after a bare "Hey Claude" → "Yes?": the next turn is the question
    followup  after Claude asks something (a spoken line ending in "?"): the next turn is the
              answer, no wake phrase needed

While we are talking, the mic hears us; turns that overlap our own speech are ignored except
"Hey Claude, stop" (cuts us off).
"""

from __future__ import annotations

import contextlib
import logging
import queue
import re
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass, field

import numpy as np

log = logging.getLogger(__name__)

SAMPLE_RATE = 16000
DEFAULT_STT = "mlx-community/parakeet-tdt-0.6b-v3"
DEFAULT_VAD = "mlx-community/silero-vad"

#: Ways speech-to-text writes "Hey Claude".
_WAKE = re.compile(
    r"^\W*(?:(?:hey|hi|hay|hej|heh|eh|a|ok|okay|yo|oi)\W+)?"
    r"(?:claude|claud|cloud|clod|clawed|clode|klaud|klod|claudia|clyde|clout)\b[\s,.!?:;-]*",
    re.IGNORECASE,
)
_STOP = re.compile(
    r"^\W*(?:please\W+)?(?:stop|stop talking|quiet|be quiet|shush|shut up|enough|"
    r"that'?s enough|cancel|never ?mind)\W*$",
    re.IGNORECASE,
)
#: What speech-to-text tends to produce from noise; never a real request on its own.
_NOISE = {
    "",
    "you",
    "thank you",
    "thanks",
    "thank you very much",
    "bye",
    "okay",
    "ok",
    "um",
    "uh",
    "hmm",
    "mm",
    "yeah",
    "oh",
    "thanks for watching",
}


def parse_wake(text: str) -> tuple[bool, str]:
    """("Hey Claude, how long for pasta?") → (True, "how long for pasta?")."""
    m = _WAKE.match(text)
    if not m:
        return False, text.strip()
    return True, text[m.end() :].strip()


def is_stop(text: str) -> bool:
    return bool(_STOP.match(text))


def is_noise(text: str) -> bool:
    return re.sub(r"[^\w' ]", "", text).strip().lower() in _NOISE


@dataclass
class Action:
    kind: str  # "heard" | "ack" | "stop"
    text: str = ""
    mode: str = ""


@dataclass
class Conversation:
    """Decides what a transcribed turn means. Times are monotonic seconds."""

    active_window_s: float = 7.0
    followup_window_s: float = 8.0
    state: str = "idle"
    until: float = 0.0
    log: list[str] = field(default_factory=list)

    def open_followup(self, now: float) -> None:
        if self.state != "active":
            self.state, self.until = "followup", now + self.followup_window_s

    def expire(self, now: float) -> None:
        if self.state != "idle" and now > self.until:
            self.state = "idle"

    def on_turn(self, text: str, now: float, while_speaking: bool = False) -> list[Action]:
        self.expire(now)
        text = text.strip()
        if while_speaking and self.state == "active":
            # They started the question while our "Yes?" was still playing: keep it, minus
            # the echo.
            text = re.sub(r"^\W*yes\W*", "", text, flags=re.IGNORECASE)
            while_speaking = False
        woke, rest = parse_wake(text)
        if while_speaking:
            # Mostly our own voice through the mic. Only "Hey Claude, stop" counts (anywhere,
            # since the turn may start with our own words).
            m = re.search(r"(?:hey\W+)?(?:claude|cloud|clod|clawed)\W+(.*)$", text, re.I)
            if m and is_stop(m.group(1)):
                self.state = "idle"
                return [Action("stop", m.group(1).strip(), "stop")]
            return []
        if woke:
            if not rest or is_noise(rest):
                self.state, self.until = "active", now + self.active_window_s
                return [Action("ack")]
            self.state = "idle"
            if is_stop(rest):
                return [Action("stop", rest, "stop")]
            return [Action("heard", rest, "wake")]
        if self.state in ("active", "followup") and not is_noise(text):
            mode = "after_wake" if self.state == "active" else "followup"
            self.state = "idle"
            if is_stop(text):
                return [Action("stop", text, "stop")]
            return [Action("heard", text, mode)]
        return []


class Listener:
    """Mic → VAD → STT → `Conversation` → session events. Runs on its own threads."""

    def __init__(
        self,
        on_heard: Callable[[str, str], None],
        on_ack: Callable[[], None],
        on_stop: Callable[[], bool],
        is_quiet: Callable[[float], bool],
        stt_model: str = DEFAULT_STT,
        vad_model: str = DEFAULT_VAD,
        device: str | int | None = None,
        vad_threshold: float = 0.5,
        silence_ms: int = 700,
    ) -> None:
        self.on_heard, self.on_ack, self.on_stop, self.is_quiet = (
            on_heard,
            on_ack,
            on_stop,
            is_quiet,
        )
        self.stt_model_id, self.vad_model_id = stt_model, vad_model
        self.device = device
        self.vad_threshold, self.silence_ms = vad_threshold, silence_ms
        self.conv = Conversation()
        self.ready = threading.Event()
        self.error: str | None = None
        self.last_heard: str | None = None
        self.turns_ignored = 0
        self.level_db = -120.0
        self.input_rate = SAMPLE_RATE
        self._blocks: queue.Queue[np.ndarray] = queue.Queue(maxsize=400)
        self._turns: queue.Queue[tuple[np.ndarray, bool]] = queue.Queue(maxsize=8)
        self._stop = threading.Event()
        self._lock = threading.Lock()

    # -- public ------------------------------------------------------------------------

    def start(self) -> None:
        threading.Thread(target=self._run, name="Listener", daemon=True).start()

    def stop(self) -> None:
        self._stop.set()

    def open_followup(self) -> None:
        """Called when Claude finished asking the cook something out loud."""
        with self._lock:
            self.conv.open_followup(time.monotonic())

    def status(self) -> dict:
        with self._lock:
            self.conv.expire(time.monotonic())
            state = self.conv.state
        if self.error:
            state = "error"
        elif not self.ready.is_set():
            state = "loading"
        return {
            "state": state,
            "error": self.error,
            "last_heard": self.last_heard,
            "turns_ignored": self.turns_ignored,
            "mic_level_db": round(self.level_db, 1),
            "stt": self.stt_model_id,
            "device": self.device,
        }

    # -- internals ---------------------------------------------------------------------

    def _run(self) -> None:
        try:
            self._load()
            stream = self._open_stream()
        except Exception as e:
            self.error = f"{type(e).__name__}: {e}"
            log.exception("listener could not start")
            return
        threading.Thread(target=self._transcribe_loop, name="STT", daemon=True).start()
        self.ready.set()
        log.info(
            "listening for 'Hey Claude' on %s (%s)", self.device or "default mic", self.stt_model_id
        )
        with stream:
            self._segment_loop()

    def _load(self) -> None:
        import mlx.core as mx
        from mlx_audio.realtime_vad import ServerVadConfig, StreamingVad
        from mlx_audio.stt.utils import load_model as load_stt
        from mlx_audio.vad.utils import load_model as load_vad

        t = time.monotonic()
        self._stt = load_stt(self.stt_model_id)
        self._stt.generate(mx.zeros(SAMPLE_RATE, dtype=mx.float32))  # warm-up
        vad = load_vad(self.vad_model_id)
        self._vad = StreamingVad(
            vad,
            ServerVadConfig(
                threshold=self.vad_threshold,
                prefix_padding_ms=300,
                silence_duration_ms=self.silence_ms,
            ),
        )
        log.info("listener models loaded in %.1fs", time.monotonic() - t)

    def _open_stream(self):
        import sounddevice as sd

        def callback(indata, frames, time_info, status):
            with contextlib.suppress(queue.Full):  # STT can't keep up: drop audio, not crash
                self._blocks.put_nowait(indata[:, 0].copy())

        try:
            return sd.InputStream(
                samplerate=SAMPLE_RATE,
                channels=1,
                dtype="float32",
                blocksize=512,
                device=self.device,
                callback=callback,
            )
        except Exception:
            # Device can't do 16 kHz: record at its own rate and resample.
            rate = int(sd.query_devices(self.device, "input")["default_samplerate"])
            self.input_rate = rate
            return sd.InputStream(
                samplerate=rate,
                channels=1,
                dtype="float32",
                blocksize=int(512 * rate / SAMPLE_RATE),
                device=self.device,
                callback=callback,
            )

    def _resample(self, block: np.ndarray) -> np.ndarray:
        if self.input_rate == SAMPLE_RATE:
            return block
        n = int(round(len(block) * SAMPLE_RATE / self.input_rate))
        return np.interp(np.linspace(0, len(block) - 1, n), np.arange(len(block)), block).astype(
            np.float32
        )

    def _segment_loop(self) -> None:
        """Feed the VAD; cut speech turns out of a rolling buffer; hand them to STT."""
        from mlx_audio.realtime_vad import TurnEventKind

        keep = 30 * SAMPLE_RATE  # rolling buffer, 30 s
        buf = np.zeros(0, np.float32)
        buf_start = 0  # absolute sample index of buf[0]
        total = 0  # samples fed so far
        turn_start: int | None = None
        overlapped = False  # did our own voice play during this turn?
        max_turn = 15 * SAMPLE_RATE
        while not self._stop.is_set():
            try:
                block = self._resample(self._blocks.get(timeout=0.5))
            except queue.Empty:
                continue
            rms = float(np.sqrt(np.mean(block**2)) + 1e-9)
            self.level_db = 0.9 * self.level_db + 0.1 * 20 * np.log10(rms)
            buf = np.concatenate([buf, block])
            total += len(block)
            if len(buf) > keep:
                drop = len(buf) - keep
                buf, buf_start = buf[drop:], buf_start + drop
            speaking = not self.is_quiet(0.35)
            for ev in self._vad.process(block):
                at = int(ev.audio_ms * SAMPLE_RATE / 1000)
                if ev.kind == TurnEventKind.SPEECH_STARTED:
                    turn_start, overlapped = at, speaking
                elif turn_start is not None:
                    self._emit(buf, buf_start, turn_start, at, overlapped)
                    turn_start = None
            if turn_start is not None:
                overlapped = overlapped or speaking
                if total - turn_start > max_turn:  # someone talking for ages: cut here
                    self._emit(buf, buf_start, turn_start, total, overlapped)
                    self._vad.reset_turn()
                    turn_start = None

    def _emit(self, buf, buf_start, start, end, overlapped) -> None:
        a, b = max(0, start - buf_start), max(0, end - buf_start)
        clip = buf[a:b]
        if len(clip) < 0.3 * SAMPLE_RATE:
            return
        try:
            self._turns.put_nowait((clip.copy(), overlapped))
        except queue.Full:
            log.warning("speech-to-text is behind; dropping a turn")

    def _transcribe_loop(self) -> None:
        import mlx.core as mx

        while not self._stop.is_set():
            try:
                clip, overlapped = self._turns.get(timeout=0.5)
            except queue.Empty:
                with self._lock:
                    self.conv.expire(time.monotonic())
                continue
            try:
                text = self._stt.generate(mx.array(clip)).text.strip()
            except Exception:
                log.exception("speech-to-text failed")
                continue
            with self._lock:
                actions = self.conv.on_turn(text, time.monotonic(), while_speaking=overlapped)
            if not actions:
                self.turns_ignored += 1  # not for us: the text is dropped here
                continue
            for act in actions:
                if act.kind == "ack":
                    self.on_ack()
                elif act.kind == "stop":
                    self.on_stop()
                    self.last_heard = act.text
                    self.on_heard(act.text, "stop")
                else:
                    self.last_heard = act.text
                    self.on_heard(act.text, act.mode)
