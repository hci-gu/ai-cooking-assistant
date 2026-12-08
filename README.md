# AI Cooking Assistant

An assistant that watches an overhead camera feed of people cooking, knows the
recipe they are following, and gives realtime feedback ("you're on step 4",
"the onions have been in for 8 minutes, add the garlic now", "you skipped the salt").

## Components

```
┌──────────────────┐   MJPEG over HTTP    ┌─────────────────────────────────────────────┐   WebSocket (JSON events)   ┌──────────────────┐
│  rpi-camera      │  :8080/stream        │  assistant  (Python, runs on the GPU box)   │  + MJPEG :8000/stream.mjpg  │  visualizer      │
│  Raspberry Pi +  │ ───────────────────▶ │                                             │ ──────────────────────────▶ │  (browser UI)    │
│  USB webcam,     │                      │  capture ─▶ perception ─▶ reasoning ─▶ events│                             │  feed + overlay, │
│  ustreamer       │                      │  (fast loop)  (fast loop)  (slow loop)       │                             │  event log,      │
└──────────────────┘                      └─────────────────────────────────────────────┘                             │  recipe progress │
                                                                                                                       └──────────────────┘
```

| Folder | What it is | Status |
| --- | --- | --- |
| [`rpi-camera/`](rpi-camera/) | Setup scripts that turn a Pi + USB webcam into a network MJPEG camera (`http://cookcam.local:8080/stream`). No custom code on the Pi; it runs [ustreamer](https://github.com/pikvm/ustreamer) as a systemd service. | Step 1 ✅ |
| [`assistant/`](assistant/) | Python service: reads the feed, runs the perception and reasoning loops, and serves the feed and an event stream to the UI. | Capture ✅, object detection ✅, reasoning TODO |
| [`visualizer/`](visualizer/) | Vite + React + TypeScript UI: feed with detection overlay (live/synced), detection list, perception controls, event log, recipe. | Debug UI ✅ |
| [`debug-kit/`](debug-kit/) | Printable paper zones + ingredients and a simulator, for testing with a known-answer recipe. | ✅ |

## Quick start

```bash
# 1. Camera (see rpi-camera/README.md for flashing the Pi)
cd rpi-camera && ./deploy.sh pi@cookcam.local

# 2. Assistant
cd assistant
uv sync
uv run cooking-assistant serve --source http://cookcam.local:8080/stream --recipe recipes/tomato-pasta.yaml

# 3. Visualizer
cd visualizer && npm install && npm run dev   # http://localhost:5173
```

**No Pi yet?** Any source works. Use the laptop webcam (`--source 0`) or a recorded video
(`--source clip.mp4`). You can also pretend to be the Pi with
`uv run cooking-assistant fake-camera --source 0`, which serves the webcam at
`http://localhost:8080/stream` the same way ustreamer does.

### macOS: allow Local Network access for your terminal
On macOS 15+, apps need the **Local Network** permission to connect to devices on your LAN.
Without it, Python/Homebrew/Anaconda tools fail with `[Errno 65] No route to host` even though
`ping` and `ssh` work (Apple's own tools are exempt). Fix: **System Settings → Privacy &
Security → Local Network →** turn on your terminal (iTerm, Terminal, VS Code, …), then restart it.

## Design notes

### Transport: MJPEG over HTTP
- Most USB webcams output MJPEG in hardware, so the Pi only forwards bytes. It does no
  encoding, needs very little CPU and adds almost no latency. This works the same on a Pi 3, 4 or 5 (the Pi 5 has no
  H.264 encoder).
- Each frame is a standalone JPEG. The assistant always takes the *latest* frame and
  drops stale ones, so nothing builds up a queue (unlike RTSP/H.264 buffering in OpenCV).
- Cost: bandwidth. Measured with a Logitech BRIO at 720p30: ~43 Mbit/s. Fine on decent Wi-Fi;
  drop to 15 fps to halve it. If
  it becomes a problem, switch the Pi to MediaMTX + H.264 (RTSP/WebRTC) without touching
  anything downstream of `capture/`.

### Assistant: two loops
Cooking is slow, so nothing needs to run on every frame. The work is split:

1. **Perception loop (~1 Hz)**: open-vocabulary detection, segmentation and tracking of the
   ingredients and tools the recipe mentions (the recipe tells us what to look for).
   Output: `detections` events (track id, label, bbox, mask outline) tagged with the frame id.
   Current backend: **YOLOE-26** (Ultralytics), 25–45 ms per frame on an M1 Max, so model size
   is purely an accuracy choice. SAM 3 is the heavier alternative if it's ever needed, but it is
   CUDA-centric and not practical on Apple Silicon yet.
2. **Slow loop (reasoning, every ~2–5 s or on significant scene change)**: an annotated
   keyframe (set-of-marks: numbered boxes) + a compact text summary of the tracked world
   state + the recipe and current progress go to a local VLM (e.g. Qwen-VL family or Gemma
   via Ollama / llama.cpp / vLLM). It returns structured JSON: current step, confidence,
   completed steps, and optional feedback. A text-only LLM can be split off later to handle
   conversation and tone.

A small **world state** (tracked objects, recipe progress state machine, timers) sits
between the loops. The reasoning model updates it, and it doesn't re-derive everything from
pixels each time. This keeps the step estimate stable and makes "you forgot X" possible.

### Overlays are drawn in the browser
The assistant sends detections as structured data and the visualizer draws them on a canvas
over the raw feed. The video stays smooth even when the models are slow, and you can
toggle layers in the UI. `/annotated.mjpg` is a server-side rendered version for debugging,
and it is the same kind of image the VLM gets.

### Event protocol (assistant → visualizer)
One WebSocket at `/ws`. Every message is
`{"id": int, "ts": unix_seconds, "type": str, "data": {...}}`. On connect the server sends
`hello` (current recipe, perception state and recent event history), then live events.
Types so far: `hello`, `status` (1 Hz, not kept in history), `source.connected`,
`source.disconnected`, `recipe.loaded`, `log`, `detections` (one per analysis, with frame id,
timings and objects), `perception.config`, `scene` (items per zone), `reasoning` (every
answer), `recipe.progress` (step changes), `reasoning.config`. Planned: `feedback`.
The Python models are in `assistant/src/cooking_assistant/events.py` and are mirrored in
`visualizer/src/types.ts`.

## Roadmap

1. **Camera + ingest** ✅ Pi streams, assistant ingests with reconnects, serves the feed,
   UI shows it. `record` command to capture real cooking sessions as test footage.
2. **Record a dataset.** Record a few real cooking sessions from the overhead position.
   Every model experiment after this runs offline against these clips.
3. **Perception loop** ✅ YOLOE-26 (text-prompted segmentation + tracking) at 1 Hz on the
   M1 Max, with live vocabulary and threshold controls and a synced debug view in the UI.
   Next: tune on real kitchen footage.
4. **Reasoning loop** ✅ Scene tracker (items per zone, from ArUco zone markers) and a
   forward-only step state machine judged by the [Kev](https://github.com/jaredpalmer/kev)
   decision model (10/10 on the simulated debug session, ~0.6 s). The paper
   [debug kit](debug-kit/) gives a recipe with known answers. Next: real camera runs.
5. **Feedback** ✅ A coach for a cooking session (▶ start in the UI): says each step, cooking
   timers, warnings when the scene goes off-recipe (too soon, moved too early, missing) and
   reminders past each step's expected time, re-planned from every completed step. Spoken
   with the browser's text-to-speech. Every line is written by a local LLM (Qwen3.5-9B in
   LM Studio) from the whole situation, with open "anything worth saying?" checks that see
   the camera; templates are the fallback. Next: real cooking runs; a faster model.
6. **Claude as the cook's helper** ✅ `cooking-assistant session` gives Claude (in Claude
   Code) the camera, a local voice, kitchen timers and a working memory over MCP, and
   listens for "Hey Claude" on the mic (local speech-to-text; no audio stored). Every session
   leaves a journal and a `report` HTML for reviewing its decisions. See
   [assistant/README.md](assistant/README.md#claude-as-the-cooking-assistant-session) and
   [AGENTS.md](AGENTS.md).
7. **Evaluation harness.** Replay recorded clips with hand-labelled step timestamps and
   score step accuracy and latency.

## Open questions
- Which machine runs the assistant (Apple Silicon vs NVIDIA GPU)? This decides which model runtimes we can use
  (MLX/Ollama vs CUDA/vLLM/TensorRT).
- Camera mount height and lens. A wide-angle webcam ~80–100 cm above the counter is
  probably the sweet spot. Test this early, because it affects every model.
- Recipe source format: hand-written YAML for now (`assistant/recipes/`). Import from URLs later?
