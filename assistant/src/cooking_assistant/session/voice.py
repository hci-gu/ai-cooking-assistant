"""Local text-to-speech for the session: Claude talks to the cook through the speakers.

Runs a TTS model in-process with mlx-audio (Apple Silicon). Lines are queued: a generator
thread turns text into audio chunks and a player thread plays them, so playback starts
after the first chunk and the `say` tool returns immediately.

Engines (pick with `cooking-assistant session --voice-engine ...`):

    kokoro   Kokoro-82M. Small and very fast. Neutral delivery; no style control.
    qwen3    Qwen3-TTS CustomVoice. `style` is a natural-language instruction
             ("calm and warm", "urgent").
    orpheus  Orpheus 3B. Very natural and conversational. Emotion tags inline in the text:
             <laugh> <chuckle> <sigh> <cough> <sniffle> <groan> <yawn> <gasp>.
"""

from __future__ import annotations

import logging
import queue
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass

import numpy as np

log = logging.getLogger(__name__)


@dataclass(frozen=True)
class Engine:
    model: str
    voice: str
    #: What `say` can do beyond plain text; shown to Claude in the tool description.
    hint: str


ENGINES: dict[str, Engine] = {
    "kokoro": Engine(
        "mlx-community/Kokoro-82M-bf16",
        "bm_george",  # British male
        "Plain text only; `style` is ignored.",
    ),
    "qwen3": Engine(
        "mlx-community/Qwen3-TTS-12Hz-1.7B-CustomVoice-bf16",
        "ryan",
        'Set `style` to a short delivery instruction, e.g. "calm and warm" or "urgent".',
    ),
    "orpheus": Engine(
        "mlx-community/orpheus-3b-0.1-ft-4bit",
        "tara",
        "Emotion tags may go inline in the text: <laugh> <chuckle> <sigh> <gasp> <groan>."
        " Use them rarely. `style` is ignored.",
    ),
}

DEFAULT_STYLE = "Warm, calm and friendly, like a helpful friend in the kitchen."


@dataclass
class _End:
    """End-of-line marker in the audio queue."""

    epoch: int
    on_done: Callable[[], None] | None


class Speaker:
    """Queued text-to-speech playback.

    `interrupt()` drops everything queued and cuts the current line within ~0.1 s (lines and
    audio chunks are tagged with an *epoch*; interrupting bumps it and stale items are
    skipped). `audible_until` tells the listener when the speakers go quiet, so it can ignore
    the mic while we're talking (we'd hear ourselves).
    """

    #: Playback writes this much audio at a time, so an interrupt takes effect quickly.
    SLICE_S = 0.1

    def __init__(
        self,
        engine: str,
        voice: str | None = None,
        model: str | None = None,
        device: str | int | None = None,
    ) -> None:
        if engine not in ENGINES:
            raise ValueError(f"unknown voice engine {engine!r}; choose from {sorted(ENGINES)}")
        self.engine = engine
        spec = ENGINES[engine]
        self.model_id = model or spec.model
        self.voice = voice or spec.voice
        self.hint = spec.hint
        self.device = device
        self._model = None
        self.sample_rate = 24000
        self.ready = threading.Event()
        self._settled = threading.Event()  # loaded or failed
        self.error: str | None = None
        self._texts: queue.Queue = queue.Queue()
        self._audio: queue.Queue = queue.Queue(maxsize=8)
        self._epoch = 0
        self._busy = 0  # lines queued or playing
        self._lock = threading.Lock()
        self._threads: list[threading.Thread] = []
        #: monotonic time until which audio we wrote is still coming out of the speakers
        self.audible_until = 0.0

    # -- public ------------------------------------------------------------------------

    def start(self) -> None:
        """Load the model (in the background) and start the generator and player threads."""
        for target, name in ((self._generate_loop, "TTS"), (self._play_loop, "Playback")):
            t = threading.Thread(target=target, name=name, daemon=True)
            t.start()
            self._threads.append(t)

    def say(
        self, text: str, style: str | None = None, on_done: Callable[[], None] | None = None
    ) -> None:
        """Queue a line. `on_done` runs once it has been played (not if interrupted)."""
        text = text.strip()
        if not text:
            return
        with self._lock:
            self._busy += 1
            epoch = self._epoch
        self._texts.put((epoch, text, style, on_done))

    def interrupt(self) -> bool:
        """Stop talking now and drop queued lines. True if anything was playing/queued."""
        with self._lock:
            was = self._busy > 0
            self._epoch += 1
        return was

    @property
    def speaking(self) -> bool:
        return self._busy > 0

    def quiet_for(self, seconds: float) -> bool:
        """Nothing queued or playing, and the speakers have been silent for `seconds`."""
        return not self.speaking and time.monotonic() - self.audible_until >= seconds

    def stop(self) -> None:
        self._texts.put(None)

    def describe(self) -> str:
        if self.ready.is_set():
            state = "ready"
        else:
            state = f"failed: {self.error}" if self.error else "loading"
        return f"{self.engine} ({self.model_id}, voice {self.voice}) · {state}"

    # -- internals ---------------------------------------------------------------------

    def _load(self) -> None:
        from mlx_audio.tts.utils import load_model

        t = time.monotonic()
        self._model = load_model(self.model_id)
        self.sample_rate = int(getattr(self._model, "sample_rate", 24000))
        # Warm-up: the first generation compiles kernels and is several times slower.
        for _ in self._chunks("Ready.", None):
            pass
        log.info("voice %s/%s loaded in %.1fs", self.engine, self.voice, time.monotonic() - t)

    def _chunks(self, text: str, style: str | None):
        m = self._model
        if self.engine == "kokoro":
            lang = self.voice[0] if self.voice[0] in "ab" else "a"
            results = m.generate(text=text, voice=self.voice, speed=1.0, lang_code=lang)
        elif self.engine == "qwen3":
            results = m.generate_custom_voice(
                text=text, speaker=self.voice, language="English", instruct=style or DEFAULT_STYLE
            )
        else:
            results = m.generate(text=text, voice=self.voice)
        for r in results:
            yield np.asarray(r.audio, dtype=np.float32).reshape(-1)

    def _stale(self, epoch: int) -> bool:
        return epoch != self._epoch

    def _generate_loop(self) -> None:
        try:
            self._load()
            self.ready.set()
        except Exception as e:  # keep the session running without a voice
            self.error = f"{type(e).__name__}: {e}"
            log.exception("could not load voice %s", self.model_id)
        self._settled.set()
        while (item := self._texts.get()) is not None:
            epoch, text, style, on_done = item
            try:
                if self.error:
                    raise RuntimeError(self.error)
                if not self._stale(epoch):
                    for chunk in self._chunks(text, style):
                        if self._stale(epoch):
                            break
                        self._audio.put((epoch, chunk))
            except Exception:
                log.exception("speech failed for %r", text)
            pause = np.zeros(int(0.25 * self.sample_rate), np.float32)
            self._audio.put((epoch, pause))
            self._audio.put(_End(epoch, on_done))
        self._audio.put(None)

    def _play_loop(self) -> None:
        import sounddevice as sd

        self._settled.wait()
        stream = None
        if self.ready.is_set():
            stream = sd.OutputStream(
                samplerate=self.sample_rate, channels=1, dtype="float32", device=self.device
            )
            stream.start()
        step = int(self.SLICE_S * self.sample_rate)
        try:
            while (item := self._audio.get()) is not None:
                if isinstance(item, _End):
                    with self._lock:
                        self._busy = max(0, self._busy - 1)
                    if item.on_done and not self._stale(item.epoch):
                        try:
                            item.on_done()
                        except Exception:
                            log.exception("on_done callback failed")
                    continue
                epoch, chunk = item
                if stream is None:
                    continue
                chunk = np.clip(chunk, -1, 1).reshape(-1, 1)
                for i in range(0, len(chunk), step):
                    if self._stale(epoch):
                        break
                    stream.write(chunk[i : i + step])
                    self.audible_until = time.monotonic() + (stream.latency or 0.1) + 0.1
        finally:
            if stream is not None:
                stream.stop()
                stream.close()
