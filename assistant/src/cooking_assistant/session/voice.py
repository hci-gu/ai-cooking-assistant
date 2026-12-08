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


class Speaker:
    def __init__(self, engine: str, voice: str | None = None, model: str | None = None) -> None:
        if engine not in ENGINES:
            raise ValueError(f"unknown voice engine {engine!r}; choose from {sorted(ENGINES)}")
        self.engine = engine
        spec = ENGINES[engine]
        self.model_id = model or spec.model
        self.voice = voice or spec.voice
        self.hint = spec.hint
        self._model = None
        self.sample_rate = 24000
        self.ready = threading.Event()
        self._settled = threading.Event()  # loaded or failed
        self.error: str | None = None
        self._texts: queue.Queue[tuple[str, str | None] | None] = queue.Queue()
        self._audio: queue.Queue[np.ndarray | None] = queue.Queue(maxsize=8)
        self._busy = 0  # lines queued or playing
        self._lock = threading.Lock()
        self._threads: list[threading.Thread] = []

    # -- public ------------------------------------------------------------------------

    def start(self) -> None:
        """Load the model (in the background) and start the generator and player threads."""
        for target, name in ((self._generate_loop, "TTS"), (self._play_loop, "Playback")):
            t = threading.Thread(target=target, name=name, daemon=True)
            t.start()
            self._threads.append(t)

    def say(self, text: str, style: str | None = None) -> None:
        text = text.strip()
        if not text:
            return
        with self._lock:
            self._busy += 1
        self._texts.put((text, style))

    @property
    def speaking(self) -> bool:
        return self._busy > 0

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

    def _generate_loop(self) -> None:
        try:
            self._load()
            self.ready.set()
        except Exception as e:  # keep the session running without a voice
            self.error = f"{type(e).__name__}: {e}"
            log.exception("could not load voice %s", self.model_id)
        self._settled.set()
        while (item := self._texts.get()) is not None:
            text, style = item
            try:
                if self.error:
                    raise RuntimeError(self.error)
                for chunk in self._chunks(text, style):
                    self._audio.put(chunk)
            except Exception:
                log.exception("speech failed for %r", text)
            self._audio.put(np.zeros(int(0.25 * self.sample_rate), np.float32))  # pause
            self._audio.put(None)  # end of line
        self._audio.put(None)

    def _play_loop(self) -> None:
        import sounddevice as sd

        self._settled.wait()
        stream = None
        if self.ready.is_set():
            stream = sd.OutputStream(samplerate=self.sample_rate, channels=1, dtype="float32")
            stream.start()
        try:
            while True:
                chunk = self._audio.get()
                if chunk is None:
                    with self._lock:
                        self._busy = max(0, self._busy - 1)
                elif stream is not None:
                    stream.write(np.clip(chunk, -1, 1).reshape(-1, 1))
        finally:
            if stream is not None:
                stream.stop()
                stream.close()
