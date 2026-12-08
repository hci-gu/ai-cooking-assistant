# assistant

Python service that reads the camera feed, runs object detection on it (and later
recipe reasoning), and serves the feed and an event stream to the visualizer. See the [top-level README](../README.md)
for the architecture.

## Setup

```bash
uv sync                 # .venv with Python 3.12 + deps, incl. PyTorch/Ultralytics (~1 GB)
uv sync --no-group perception   # lighter install without the models
uv run pytest           # tests (spin up a fake camera over real HTTP)
```

## Commands

```bash
# Run the assistant (API on :8000) against the Pi, with object detection once a second
uv run cooking-assistant serve --source http://cookcam.local:8080/stream \
    --recipe recipes/tomato-pasta.yaml --perceiver yoloe

# ...or against the laptop webcam / a recorded clip
uv run cooking-assistant serve --source 0
uv run cooking-assistant serve --source recordings/20261201-183000.mp4

# Check a camera: fps, resolution, stalls, reconnects
uv run cooking-assistant probe --source http://cookcam.local:8080/stream

# Record test footage (real time, default 15 fps → recordings/<timestamp>.mp4)
# + <timestamp>.json: wall-clock start, reconnects, and stalls (video-time spans where the
#   feed froze and the last frame was repeated). Ctrl-C, kill or closing the terminal all
#   finish the file cleanly.
uv run cooking-assistant record --source http://cookcam.local:8080/stream

# Pretend to be the Pi (serves http://localhost:8080/stream, same as ustreamer)
uv run cooking-assistant fake-camera               # synthetic test pattern
uv run cooking-assistant fake-camera --source 0    # laptop webcam
```

`--source` defaults to `$COOKCAM_SOURCE`, then `http://cookcam.local:8080/stream`.

## Claude as the cooking assistant (`session`)

In this mode Claude does the watching and talking, in the Claude Code CLI. Only small
voice models run locally (text-to-speech, and speech-to-text for "Hey Claude").
`cooking-assistant session` owns the camera, speakers and mic and gives Claude tools over MCP.
The repo's [`.mcp.json`](../.mcp.json) registers it as `cookcam` at
`http://127.0.0.1:8790/mcp`.

```bash
# Live: the Pi feed, recorded to sessions/<stamp>-live/video.mp4 (+ 1 fps JPEGs for lookback)
uv run cooking-assistant session --source http://cookcam.local:8080/stream

# Debug session: replay a recording on a virtual clock. Session time == video time
uv run cooking-assistant session --source recordings/20261207-191323.mp4
uv run cooking-assistant session --source recordings/20261207-191323.mp4 --start 6:00 --speed 4
```

Start the session first, then Claude Code in the repo root. If Claude Code is already
running, use `/mcp` to reconnect. Claude Code asks once to approve the project's MCP server.

**Watch page:** http://127.0.0.1:8790/ shows the feed as the session clock plays it, at the
replay speed. The work area (Claude's default view) is outlined. Next to it are Claude's
working memory (`state.md`), whether the mic is listening, and a running list of what
happened: each `get_frame` / `get_frames` with the exact image Claude received, what it said
(and why), what the cook said, timers, and wake-ups.

| Tool | Returns |
| --- | --- |
| `get_frame(at="now", full=False)` | One frame, cropped to the work area (~400 tokens) or the full room |
| `get_frames(start, end="now", count=6)` | Evenly spaced frames as **one** labelled contact sheet (~1000 tokens for 6) |
| `session_status()` | Clock, source health, recording, voice, mic, timers. Text only |
| `get_state()` / `update_state(markdown, reason)` | Claude's working memory: dish, steps, what's on the heat, next, watch-outs, what the cook said. Every version is kept |
| `say(text, style="", reason="")` | Speaks through the speakers with a local TTS model; returns immediately. A line ending in "?" lets the cook answer without "Hey Claude" |
| `set_timer(label, duration, reminder, reason)` / `list_timers()` / `cancel_timer(timer)` | Kitchen timers on the session clock. When one rings, the server says it out loud and queues a wake-up event with the reminder |
| `add_note(text)` / `get_notes()` | Timestamped log of what happened. Survives context compaction and server restarts |

- **Times:** `"now"`, relative `"-90"` / `"-1:30"`, or absolute session time `"12:34"`.
  Replay never shows frames from after the virtual "now".
- **Voice:** `--voice-engine kokoro` (default, voice `bm_george`, ~25× faster than real
  time), `qwen3` (instruction-styled, ~2×) or `orpheus` (emotion tags, ~1.1×), or `none`.
  Pick another speaker with `--voice`. The model loads in the background at startup (first run
  downloads it). See `session/voice.py`.
- **"Hey Claude":** the mic is always on (`--no-listen` to turn it off, `--mic` to pick
  one; `cooking-assistant mics` lists devices, and `--audio-out` picks the speaker). Silero
  VAD cuts speech into sentences and Parakeet (`--stt-model`, ~50 ms a sentence on an M1
  Max) transcribes each one on this machine. Only sentences starting with "Hey Claude" are
  kept: they become a "cook said" event for Claude and a journal entry. Everything else is
  dropped, and **no audio is ever written to disk**. A bare "Hey Claude" gets a spoken "Yes?"
  and the next sentence is the request. After Claude asks something, the next ~8 s need no
  wake phrase. "Hey Claude, stop" cuts Claude off mid-sentence. See `session/listener.py`.
  Without a mic: `cooking-assistant tell "how long does the pasta need?"`.
- **Waking Claude:** `cooking-assistant wait --timeout 3m` blocks until a timer rings, the
  cook speaks, or the timeout (session time) runs out, then prints what happened. Claude keeps one running in
  the background between check-ins (see [`AGENTS.md`](../AGENTS.md)).
- **Work-area crop:** set by `--crop x0,y0,x1,y1` (normalized), otherwise read from
  `calibration/crop.json` (camera-specific, git-ignored). Use `--crop none` for full frames.
- **For humans and scripts:** `GET /status`, `GET /frame.jpg?at=-1:00&full=1`,
  `GET /stream.mjpg`, `GET /activity`, `GET /state` and `POST /tell`.
- **Files:** each session writes `sessions/<stamp>-<live|replay>/`:
  `journal.jsonl` (everything Claude looked at, said, set and decided, with its `reason`s,
  plus what the cook said and every wake-up), `images/` (each image Claude was given),
  `state.md` + `state/` (every version of its working memory), `session.json`, and for live
  sessions `video.mp4` + `video.json` + `frames/`. A live `video.mp4` can be replayed later
  as a debug session.
- **Looking back:** `cooking-assistant report sessions/<folder> --open` writes
  `report.html`: one timeline with what Claude saw, said and heard and why, a thumbnail of
  the room at each moment, the memory versions, and Claude Code's own replies and tool
  calls (found in `~/.claude/projects` by time, or `--claude-transcript`).
- **Stopping:** Ctrl-C, kill or closing the terminal all finalize the recording.

## Object detection

`--perceiver` picks the backend: `none` (default for `serve`), `blobs` (finds the fake camera's
coloured discs; no ML, known answers, for testing the pipeline) or `yoloe` (Ultralytics
YOLOE-26, open-vocabulary instance segmentation from text prompts).

- **What it looks for**: the recipe's ingredients, aliases and tools, plus base kitchen items
  (`perception/__init__.py`). An ingredient's `detect:` list replaces its name + aliases as
  prompts. An ingredient with a `marker:` (ArUco id on a card, as in the debug kit) is found
  by its marker instead (confidence 1.0) and left out of the detector's vocabulary.
  Override with `--vocab "onion, knife"`, or edit live in the UI.
- **How often**: `--interval 1.0` (seconds). It always analyses the newest frame and never
  queues.
- **Tracking**: ByteTrack with thresholds tuned for open-vocabulary scores
  (`perception/tracker.yaml`). Ultralytics' default tracker never starts a track below
  0.7 confidence, so with YOLOE it never produced IDs. IDs are never reused, even after
  a vocabulary change.
- **Weights**: download on first use to `models/` (git-ignored): `yoloe-26*-seg.pt` and the
  242 MB `mobileclip2_b.ts` text encoder.

```bash
# Speed on this machine (any --source works; recorded clips give repeatable numbers)
uv run cooking-assistant bench --source recordings/clip.mp4 --model yoloe-26m-seg.pt

# Run over a recording: analysis/<clip>-yoloe/detections.jsonl + annotated.mp4 + summary
uv run cooking-assistant analyze recordings/clip.mp4 --recipe recipes/tomato-pasta.yaml
```

Measured on an M1 Max (MPS), 1280×720 BRIO frames: n 25 ms · s 32 ms · m 41 ms · l 43 ms
per frame; ~1 s to set a new vocabulary. All sizes fit easily in a 1 Hz budget, so the
choice is about accuracy. Check on real kitchen footage.

## Step tracking (reasoning)

`--reasoner` estimates which recipe step the cook is on, from what perception sees. It needs
`--perceiver` and `--recipe`.

```bash
# Kev decision model server (once per session; in a checkout of github.com/jaredpalmer/kev)
uv run --extra serve python -m kev.serve --run jaredpalmer/kev-4b --port 8009

# Assistant on the paper debug kit (or --source recordings/sim-session.mp4, see debug-kit/)
uv run cooking-assistant serve --recipe recipes/debug-zones.yaml --perceiver yoloe --reasoner kev
```

How it works:
1. **Scene** (`scene.py`): each perception result becomes "which recipe items are in which
   zone" (an item is in the zone containing the centre of its box). Zones are polygons,
   located by, in order of preference: **drawn** in the visualizer (✎ zones; saved to
   `calibration/<recipe>.zones.json`, the real-world path), an **ArUco marker**
   (`perception/markers.py`), or **detecting** the zone's object. Counts are the median of the last 3 analyses, so one missed frame
   doesn't count as a change.
2. **Reasoner**, every `--reason-every` seconds, or as soon as the scene changes:
   - `kev`: [Kev](https://github.com/jaredpalmer/kev) decision model. It gives a yes/no
     probability per step ("is this step's `done_when` true now?") in one pass, ~0.6 s on an
     M1 Max with Kev-4B. Default.
   - `rules`: checks each step's `expect` against the scene. No model. This is the ground
     truth for the debug recipe: when it's wrong, perception is wrong.
   - `llm`: a local chat model via an OpenAI-compatible API (LM Studio etc.), optionally with
     the image.
3. **Progress is ours, not the model's**: a forward-only state machine. The model only judges
   the current step (and the next one, to catch a quick double move: that needs P ≥ 0.7).

What we measured on a 10-scene session of the debug recipe (scene → correct step):

| Backend | Correct | Time per assessment |
| --- | --- | --- |
| `rules` | 10/10 (by definition) | <1 ms |
| `kev` (Kev-4B, MLX) | **10/10** | 0.6 s mean, 1.8 s max |
| `llm` Qwen3.5-9B, thinking off | 2–5/10 (varies run to run) | ~4 s |
| `llm` Qwen3.5-9B, thinking on | timed out (137 s, 4,000 tokens, no answer) | – |

Lessons that shaped this:
- **Don't ask a model which step is current.** Qwen read "current" as "whatever the hands are
  doing", and it marked earlier steps as undone once their items had moved on.
- **Give steps a `done_when` sentence.** Checking a fact ("two carrots are in the frying pan")
  is far easier than working out what an instruction implies. Kev's per-step accuracy went
  from ~70% with instructions to 19/19 with `done_when` on the judgements that matter.

## Cooking session (the coach)

Press **▶ start cooking** in the visualizer (or `POST /api/session/start`): progress goes back
to step 1, and the coach (`coach.py`) follows the cook, out loud. The visualizer speaks its
feedback with the browser's text-to-speech (🔊, voice picker).

| It says | When |
| --- | --- |
| "Next: <instruction>" | A step is done (from the step tracker). "Next, in 20 seconds: …" if a timer holds it up |
| "Not yet: the tomato is not supposed to go on the plate until later." | An item is in a zone the recipe doesn't put it in yet. The current and next steps' moves are allowed, so being ahead of the tracker is fine |
| "Put the carrots back in the frying pan: 12 more seconds." | Items moved on before their step's `duration_s` timer is up |
| "The carrot should still be on the cutting board." | Something a done step placed has gone missing |
| "Still waiting for one more carrot and the red onion on the cutting board." | The step is over its `expected_s` (then every 30 s), and says what's missing |
| "Time's up: 20 seconds for the carrots and the red onion." / "Time's up. Now: …" | A timer ends |

Warnings must last 4 s before they're said (hands cover cards, cards are carried across), and
aren't repeated within 20 s. Reminders wait while a warning is active.

### The coach's voice: a language model (`narrator.py`)

The table above is *what* triggers a line; with `--coach llm` (the default) a local chat
model (LM Studio, `--coach-url`, `--coach-model`, default Qwen3.5-9B) writes *every* line,
given the whole situation: recipe, progress, schedule, timers, where everything is, what
moved recently, and what it already said. The template text above is passed as the facts to
cover, and is spoken as-is if the model is down, declines, or takes over 8 s.

- **Prepared lines**: the next step's announcement is written while the cook is still on the
  current step, and said instantly when it's done.
- **Open checks**: when the scene changes without a rule firing (at most every 30 s), or after
  45 s of silence, the model is asked whether anything is worth saying, *with the camera
  image* (448 px). It can react to things no rule covers, and usually stays silent. Only
  with the image: as text, it knows nothing the rules don't.
- **Grounded**: every prompt has a "by the recipe, right now" section from the coach: what's
  still missing for this step, what's already done, what's allowed already (next step,
  optional), what must stay put (timers), what comes later, and the actual problems. The
  model may only ask for those moves. (Without it, it invented rules: "keep the broccoli on
  the table" when putting it on the board was the next step.)
- **No repeats**: a line too similar to anything said in the last 90 s is replaced by the
  template (signals) or dropped (remarks).
- **Stale lines are dropped**: a warning that fixed itself while the model was writing, or a
  step announcement overtaken by the next.
- One request at a time; signals go before open checks.

Measured on the M1 Max next to YOLOE and Kev: a line takes 2–5 s (reading the ~800-token
prompt is most of it: Qwen3.5's hybrid attention isn't prefix-cached by LM Studio); an image
adds ~4 s at 448 px, ~12 s at 1280 px. On the simulated session at a realistic pace (15 s
per scene), 13 of 13 lines came from the model, the prepared ones with no delay.

Switch live in the Cooking panel (language model / templates, "sees the camera"), or
`PUT /api/coach`. `GET /api/coach` shows the last prompt.

**The schedule re-baselines on every step.** The plan (`GET /api/session` → `plan`) is
re-computed each time a step is done: every remaining step is expected `expected_s` after the
previous one, or after the timer it has to wait for. Being slow on one step doesn't make the
coach nag about the next; each is judged from when it became the cook's turn.

Recipe fields: `expected_s` (time to *do* the step; default 60 s) and `duration_s` (time to
leave the result alone: a timer) per step, and `spoken` per zone ("in the frying pan").

## API

| Endpoint | |
| --- | --- |
| `GET /stream.mjpg` | Raw camera feed, re-served without re-encoding |
| `GET /annotated.mjpg` | Feed with server-side overlay (debug view, and what the VLM will see) |
| `GET /snapshot.jpg` | Latest frame |
| `GET /frames/{id}.jpg` | One of the last 30 *analysed* frames (synced debug view) |
| `GET /api/perception` | Perception config, stats and latest detections |
| `PUT /api/perception` | Change live: `{enabled, interval_s, confidence, vocabulary}` |
| `GET /api/reasoning` | Reasoning config, stats, latest answer, scene, debug (state/prompt, per-step P) |
| `PUT /api/reasoning` | Change live: `{enabled, interval_s, min_interval_s, use_image}` |
| `POST /api/reasoning/run` | Re-assess now |
| `GET /api/zones` | Recipe zones: drawn polygon (normalized 0–1) and how each is located |
| `PUT /api/zones/{id}` | Draw a zone: `{polygon: [[x, y], …]}`, normalized, ≥ 3 points |
| `DELETE /api/zones/{id}` | Remove the drawing (back to marker / detection) |
| `GET /api/session` | Cooking session: state, re-baselined plan, timers, active deviations |
| `POST /api/session/start` | Start cooking: back to step 1, the coach starts talking |
| `POST /api/session/stop` | Stop cooking |
| `GET /api/coach` | The coach's voice: config (llm / templates, image, timings), stats, last prompt |
| `PUT /api/coach` | Change it live: `{mode, use_image, image_width, watch_s, idle_s, min_gap_s, timeout_s}` |
| `GET /api/status` | Source stats (fps, resolution, reconnects) + pipeline status |
| `GET /api/recipe` | Active recipe |
| `WS /ws` | Event stream. `hello` first, then live events (see `events.py`) |

## Layout

```
src/cooking_assistant/
  capture/        frame sources (MJPEG/HTTP, webcam, file) → LatestFrameBuffer
    mjpeg.py        multipart parser (no OpenCV buffering → low latency)
    sources.py      capture threads with reconnect + stats
    buffer.py       newest-frame-only handoff (drop, never queue)
  perception/     object detection: Detection model, Perceiver protocol, backends
    markers.py      ArUco zone markers
    worker.py       runs a perceiver on the newest frame every interval_s
    blobs.py        test-pattern detector (known ground truth)
    yoloe.py        YOLOE-26 backend (+ tracker.yaml)
    tools.py        analyze / bench
  reasoning/      step tracking: Assessment, Reasoner protocol, backends
    worker.py       runs a reasoner every interval_s / on scene change; publishes progress
    kev.py          Kev decision model backend
    rules.py        ground truth from the recipe's `expect`
    llm.py          OpenAI-compatible chat model backend
  scene.py        perception results → items per zone (markers, smoothing)
  coach.py        cooking session: instructions, timers, deviations, reminders
  narrator.py     the coach's voice: an LLM writes every line (templates as fallback)
  recipes.py      recipe schema (steps with ingredients/tools/visual cues/durations)
  events.py       event protocol + in-process async event bus
  runtime.py      wires source → buffer → loops → bus
  server.py       FastAPI app (streams, REST, WebSocket)
  annotate.py     server-side drawing (debug stream, set-of-marks keyframes)
  devtools/       fake camera
recipes/          example recipes (YAML)
```

## Adding another detection backend
Implement the `Perceiver` protocol (`load`, `set_vocabulary`, `process`) in a new
`perception/<name>.py`, register it in `create_perceiver`, and add its dependencies to the
`perception` group in `pyproject.toml`. The worker, API, `analyze`/`bench` and the visualizer
then work with it unchanged.
