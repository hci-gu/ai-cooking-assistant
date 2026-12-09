"""Command line entry point: `cooking-assistant <command> ...` (see --help)."""

from __future__ import annotations

import argparse
import logging
import os
import sys
import time
from pathlib import Path

DEFAULT_SOURCE = os.environ.get("COOKCAM_SOURCE", "http://cookcam.local:8080/stream")
SOURCE_HELP = (
    f"MJPEG URL, webcam index (0) or video file. Default: $COOKCAM_SOURCE or {DEFAULT_SOURCE}"
)


def _perceiver(args: argparse.Namespace):
    from .perception import create_perceiver

    options = {}
    if args.perceiver == "yoloe":
        options = {
            "model": args.model,
            "device": args.device,
            "imgsz": args.imgsz,
            "agnostic_nms": not args.per_label_nms,
        }
    return create_perceiver(args.perceiver, **options)


def _vocabulary(args: argparse.Namespace) -> list[str]:
    """--vocab "a, b, c" wins; otherwise recipe vocabulary + base kitchen items."""
    from .perception import default_vocabulary
    from .recipes import load_recipe

    if args.vocab:
        return [v.strip() for v in args.vocab.split(",") if v.strip()]
    recipe = load_recipe(args.recipe) if args.recipe else None
    return default_vocabulary(recipe.detection_vocabulary() if recipe else None)


def cmd_serve(args: argparse.Namespace) -> None:
    import uvicorn

    from .perception.worker import PerceptionConfig
    from .reasoning import create_reasoner
    from .reasoning.worker import ReasoningConfig
    from .recipes import load_recipe
    from .runtime import Runtime
    from .server import create_app

    recipe = load_recipe(args.recipe) if args.recipe else None
    perceiver = None if args.perceiver == "none" else _perceiver(args)
    reasoner = None
    if args.reasoner != "none":
        options = {}
        if args.reasoner == "llm":
            options = {"url": args.llm_url, "model": args.llm_model}
        elif args.reasoner == "kev":
            options = {"url": args.kev_url}
        reasoner = create_reasoner(args.reasoner, **options)
    reasoning_config = ReasoningConfig(interval_s=args.reason_every, use_image=not args.no_image)
    config = PerceptionConfig(
        interval_s=args.interval,
        confidence=args.confidence,
        vocabulary=_vocabulary(args) if args.vocab else [],  # empty → runtime derives it
    )
    zones_file = None
    if args.recipe:
        zones_file = Path(args.zones_file or f"calibration/{Path(args.recipe).stem}.zones.json")
    from .narrator import NarratorConfig

    narrator = {
        "config": NarratorConfig(mode=args.coach, use_image=not args.coach_no_image),
        "url": args.coach_url,
        "model": args.coach_model,
    }
    runtime = Runtime(
        args.source,
        recipe,
        perceiver,
        config,
        reasoner,
        reasoning_config,
        zones_file=zones_file,
        narrator=narrator,
    )

    class Server(uvicorn.Server):
        def handle_exit(self, sig, frame):
            # MJPEG streams never end on their own, and uvicorn waits for open connections
            # before shutting down. Tell the runtime so the streams finish.
            runtime.request_shutdown()
            super().handle_exit(sig, frame)

    config = uvicorn.Config(
        create_app(runtime),
        host=args.host,
        port=args.port,
        log_level=args.log_level,
        timeout_graceful_shutdown=3,  # backstop
    )
    print(f"assistant: http://localhost:{args.port}  (stream: /stream.mjpg, events: /ws)")
    Server(config).run()


def cmd_probe(args: argparse.Namespace) -> None:
    """Connect to a source and print fps / resolution / gaps once per second."""
    from .capture import LatestFrameBuffer, open_source

    buffer = LatestFrameBuffer()
    source = open_source(args.source, buffer)
    source.start()
    print(f"probing {source.description} for {args.seconds}s ...")
    deadline = time.monotonic() + args.seconds
    last_id, max_gap, last_mono = -1, 0.0, None
    window_start, window_frames = time.monotonic(), 0
    try:
        while time.monotonic() < deadline:
            frame = buffer.wait_next(last_id, timeout=1.0)
            if frame is not None:
                if last_mono is not None:
                    max_gap = max(max_gap, frame.mono - last_mono)
                last_id, last_mono = frame.id, frame.mono
                window_frames += 1
            if time.monotonic() - window_start >= 1.0:
                s = source.stats
                res = f"{s.width}x{s.height}" if s.width else "-"
                size_kb = len(frame.jpeg) / 1024 if frame else 0
                status = "connected" if s.connected else f"DISCONNECTED ({s.last_error})"
                fps = window_frames / (time.monotonic() - window_start)
                print(
                    f"{status:>12}  {res:>9}  {fps:5.1f} fps"
                    f"  max gap {max_gap * 1000:5.0f} ms  ~{size_kb:4.0f} KB/frame"
                    f"  reconnects {s.reconnects}"
                )
                window_start, window_frames, max_gap = time.monotonic(), 0, 0.0
    except KeyboardInterrupt:
        pass
    finally:
        source.stop()


def _finish_on_signals() -> None:
    """Make SIGTERM/SIGHUP (kill, closing the terminal) raise KeyboardInterrupt like Ctrl-C,
    so recordings get finalized. Once stopping, further signals (a second Ctrl-C, `uv run`
    forwarding the same one) are ignored so they can't interrupt the cleanup."""
    import signal

    stop_signals = (signal.SIGINT, signal.SIGTERM, signal.SIGHUP)

    def _interrupt(signum, frame):
        for sig in stop_signals:
            signal.signal(sig, signal.SIG_IGN)
        raise KeyboardInterrupt

    for sig in stop_signals:
        signal.signal(sig, _interrupt)


def cmd_record(args: argparse.Namespace) -> None:
    """Record a source to an .mp4 in real time (+ <name>.json, see capture/recorder.py)."""
    from .capture import LatestFrameBuffer, Recorder, open_source

    _finish_on_signals()
    buffer = LatestFrameBuffer()
    source = open_source(args.source, buffer)
    source.start()
    out = Path(args.out or f"recordings/{time.strftime('%Y%m%d-%H%M%S')}.mp4")

    first = buffer.wait_next(timeout=10)
    if first is None:
        source.stop()
        sys.exit(f"no frames from {source.description}: {source.stats.last_error}")
    recorder = Recorder(buffer, source, out, fps=args.fps, on_message=lambda m: print(f"  {m}"))
    recorder.start(first)
    w, h = first.size
    print(f"recording {source.description} → {out} at {args.fps:g} fps, {w}x{h} (Ctrl-C to stop)")

    start = last_status = time.monotonic()
    try:
        while args.seconds is None or time.monotonic() - start < args.seconds:
            time.sleep(0.2)
            if time.monotonic() - last_status >= args.status_every:
                last_status = time.monotonic()
                st, s = recorder.status(), source.stats
                mins, secs = divmod(int(st["video_s"]), 60)
                print(
                    f"  {mins:3d}:{secs:02d}  source {s.fps:4.1f} fps  reconnects {s.reconnects}"
                    f"  stalls {st['stalls']}  bad {st['bad_frames']}  {st['size_mb']:6.0f} MB"
                )
                recorder.write_meta()
    except KeyboardInterrupt:
        pass
    finally:
        recorder.stop()
        source.stop()
        print(
            f"wrote {recorder.written} frames ({recorder.video_s:.1f}s) to {out}"
            f" (+ {recorder.meta_path.name})"
        )


def cmd_session(args: argparse.Namespace) -> None:
    """Cooking session for Claude Code: camera timeline + MCP frame tools over HTTP."""
    import json

    from .session import images
    from .session.server import Session, build_server, fmt_t, parse_seconds
    from .session.timeline import LiveTimeline, ReplayTimeline

    crop = None
    if args.crop and args.crop.lower() != "none":
        crop = images.parse_box(args.crop)
    elif args.crop is None and Path(args.crop_file).exists():
        crop = tuple(json.loads(Path(args.crop_file).read_text())["crop"])

    replay = not args.source.startswith(("http://", "https://")) and not args.source.isdigit()
    stamp = time.strftime("%Y%m%d-%H%M%S")
    session_dir = Path(args.sessions_dir) / f"{stamp}-{'replay' if replay else 'live'}"
    session_dir.mkdir(parents=True, exist_ok=True)

    if replay:
        if not Path(args.source).exists():
            sys.exit(f"no such recording: {args.source}")
        timeline = ReplayTimeline(args.source, parse_seconds(args.start), args.speed)
    else:
        timeline = LiveTimeline(args.source, session_dir, record=not args.no_record)
    (session_dir / "session.json").write_text(
        json.dumps(
            {
                "mode": timeline.mode,
                "source": str(Path(args.source).resolve()) if replay else args.source,
                "start": args.start,
                "speed": args.speed,
                "crop": crop,
                "created": stamp,
            },
            indent=2,
        )
        + "\n"
    )

    # uvicorn handles SIGINT/SIGTERM during serving, then re-raises the signal once it has shut
    # down, which with the default SIGTERM handler kills the process before the recording is
    # finalized. With these handlers the re-raise becomes a KeyboardInterrupt instead, and
    # SIGHUP (terminal closed) does the same.
    _finish_on_signals()

    try:
        timeline.start()
    except ConnectionError as e:
        hint = f"Is the camera on? Check with: cooking-assistant probe --source {args.source}"
        sys.exit(f"{e}\n{hint}")
    try:
        speaker = None
        if args.voice_engine != "none":
            from .session.voice import Speaker

            speaker = Speaker(
                args.voice_engine,
                voice=args.voice,
                model=args.voice_model,
                device=_audio_device(args.audio_out),
            )
            speaker.start()  # loads in the background; `say` works once it's ready
        session = Session(timeline, session_dir, crop, speaker)
        session.start()  # timers
        listener = None
        if args.listen:
            from .session.listener import Listener

            listener = Listener(
                on_heard=session.heard,
                on_ack=lambda: session.say("Yes?", source="listener"),
                on_stop=speaker.interrupt if speaker else (lambda: False),
                is_quiet=speaker.quiet_for if speaker else (lambda s: True),
                stt_model=args.stt_model,
                device=_audio_device(args.mic),
            )
            session.listener = listener
            listener.start()  # loads in the background
        mcp = build_server(session)
        what = (
            f"replaying {args.source} from {fmt_t(timeline.now())} at {args.speed:g}x"
            if replay
            else f"live from {args.source}"
            + ("" if args.no_record else f", recording to {session_dir}/video.mp4")
        )
        print(f"cooking session: {what}")
        print(f"  work-area crop: {crop or 'none (full frame)'}")
        print(f"  files: {session_dir}/  (journal.jsonl, state.md, images/)")
        print(f"  voice: {speaker.describe() if speaker else 'none'}")
        print(
            f"  mic:   {'listening for “Hey Claude” on ' + (args.mic or 'the default mic')}"
            if listener
            else "  mic:   off (--no-listen)"
        )
        base = f"http://{args.host}:{args.port}"
        print(f"  watch: {base}/   (what Claude sees, as the session clock plays it)")
        print(f"  MCP:   {base}/mcp   (Ctrl-C to end the session)")
        # Our own uvicorn instead of mcp.run(): the watch page keeps /stream.mjpg open forever,
        # and without a graceful-shutdown timeout uvicorn would wait for it on Ctrl-C. No
        # access log: the watch page polls /activity every second.
        import uvicorn

        app = mcp.streamable_http_app(host=args.host)
        config = uvicorn.Config(
            app, host=args.host, port=args.port, access_log=False, timeout_graceful_shutdown=2
        )
        uvicorn.Server(config).run()
    except KeyboardInterrupt:
        pass
    finally:
        timeline.stop()
        print(f"session ended at {fmt_t(timeline.now())}; files in {session_dir}")
        print(f"browse it:  cooking-assistant view {session_dir} --open")
        print(f"or a report: cooking-assistant report {session_dir} --open")


def _audio_device(spec: str | None) -> str | int | None:
    """--mic / --audio-out: a device index, or part of its name ("USB", "Jabra")."""
    if spec is None or spec == "":
        return None
    return int(spec) if spec.isdigit() else spec


def cmd_mics(args: argparse.Namespace) -> None:
    """List audio devices, for --mic and --audio-out."""
    import sounddevice as sd

    default_in, default_out = sd.default.device
    for i, d in enumerate(sd.query_devices()):
        kinds = []
        if d["max_input_channels"]:
            kinds.append("in" + (" (default)" if i == default_in else ""))
        if d["max_output_channels"]:
            kinds.append("out" + (" (default)" if i == default_out else ""))
        print(f"{i:3d}  {d['name']:<40s} {', '.join(kinds):<28s} {d['default_samplerate']:.0f} Hz")
    print("\nuse: cooking-assistant session --mic <index or part of the name> --audio-out ...")


def cmd_tell(args: argparse.Namespace) -> None:
    """Tell Claude something as if the cook had said it (testing without a mic)."""
    import httpx

    logging.getLogger("httpx").setLevel(logging.WARNING)
    text = " ".join(args.text)
    try:
        r = httpx.post(f"{args.url.rstrip('/')}/tell", json={"text": text}, timeout=5)
        r.raise_for_status()
    except httpx.HTTPError as e:
        sys.exit(f"session server not reachable at {args.url} ({e})")
    print(f"told Claude at {r.json()['at']}: {text}")


def cmd_report(args: argparse.Namespace) -> None:
    """Write report.html for a finished (or running) session folder."""
    from .session.report import write_report

    out = write_report(Path(args.session_dir), claude_transcript=args.claude_transcript)
    print(f"wrote {out}")
    if args.open:
        import webbrowser

        webbrowser.open(out.resolve().as_uri())


def cmd_view(args: argparse.Namespace) -> None:
    """Serve a page to scroll through a session (or any session in a sessions/ folder)."""
    from .session.viewer import serve

    def ready(url: str) -> None:
        print(f"session viewer at {url}  (Ctrl-C to stop)")
        if args.open:
            import webbrowser

            webbrowser.open(url)

    serve(
        Path(args.session_dir),
        host=args.host,
        port=args.port,
        transcript=not args.no_transcript,
        on_ready=ready,
    )


def cmd_wait(args: argparse.Namespace) -> None:
    """Block until the session has an event (a timer rang, the cook spoke, the hob changed)
    or `--timeout` session seconds pass, then print what happened and exit. Claude runs this
    in the background between check-ins: when it exits, Claude is re-invoked with this
    output."""
    import httpx

    logging.getLogger("httpx").setLevel(logging.WARNING)  # this output is read by Claude
    url = f"{args.url.rstrip('/')}/events/wait"
    try:
        r = httpx.get(url, params={"timeout": args.timeout}, timeout=httpx.Timeout(10, read=None))
        r.raise_for_status()
    except httpx.HTTPError as e:
        sys.exit(f"session server not reachable at {args.url} ({e}); is the session running?")
    data = r.json()
    events = data["events"]
    if not events:
        print(f"check-in: no events (session time {data['now']})")
    for e in events:
        if e["kind"] == "timer":
            line = (
                f"⏰ TIMER '{e['label']}' rang at {e['rang_at']}"
                f" (set {e['started_at']} for {e['duration']})"
                + ("; already announced out loud" if e.get("announced") else "; NOT announced")
            )
            if e.get("reminder"):
                line += f"\n   reminder: {e['reminder']}"
            print(line)
        elif e["kind"] == "heard":
            how = {
                "wake": "said “Hey Claude, …”",
                "after_wake": "answered your “Yes?”",
                "followup": "answered your question (no wake word)",
                "typed": "typed (cooking-assistant tell)",
                "stop": "told you to STOP — you were cut off",
            }.get(e.get("mode", ""), e.get("mode", ""))
            print(f"🗣 COOK SAID at {e['at']} ({how}): {e['text']}")
        elif e["kind"] == "stove":
            times = f" ({e['count']} changes)" if e.get("count", 1) > 1 else ""
            print(
                f"🔥 STOVE: the hob looks different at {e['at']} than at {e['since']}{times}."
                " Look: did something go on or come off the heat?"
            )
        elif e["kind"] == "replay_ended":
            print(f"■ the replay reached the end of the recording ({e['at']})")
        else:
            print(f"event: {e}")
    for t in data.get("timers", []):
        mins, secs = divmod(int(t["remaining_s"]), 60)
        line = f"   still running: '{t['label']}' {mins}:{secs:02d} left"
        if t.get("reminder"):
            line += f" (for: {t['reminder']})"
        print(line)
    if data.get("timers"):
        print("   Still needed? If that food is done or off the heat, ask the cook to cancel.")
    if "stove_area" in data and not data["stove_area"]:
        print("⚠ no stove area set: not watching the hob. get_frame(grid=True), set_stove_area.")


def cmd_analyze(args: argparse.Namespace) -> None:
    from .perception.tools import analyze

    clip = Path(args.clip)
    out = Path(args.out or f"analysis/{clip.stem}-{args.perceiver}")
    analyze(clip, _perceiver(args), _vocabulary(args), args.confidence, args.every, out)


def cmd_bench(args: argparse.Namespace) -> None:
    from .perception.tools import bench

    bench(args.source, _perceiver(args), _vocabulary(args), args.confidence, args.runs)


def cmd_fake_camera(args: argparse.Namespace) -> None:
    from .devtools.fake_camera import serve_fake_camera

    w, h = (int(v) for v in args.size.lower().split("x"))
    serve_fake_camera(args.source, args.host, args.port, w, h, args.fps)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="cooking-assistant", description=__doc__)
    parser.add_argument("-v", "--verbose", action="store_true", help="debug logging")
    sub = parser.add_subparsers(dest="command", required=True)

    def perception_args(p: argparse.ArgumentParser, default: str) -> None:
        from .perception import PERCEIVERS

        g = p.add_argument_group("perception")
        g.add_argument("--perceiver", choices=PERCEIVERS, default=default)
        g.add_argument("--recipe", help="recipe YAML; its ingredients/tools become the vocabulary")
        g.add_argument(
            "--vocab", help='comma-separated labels, overrides the recipe: "onion, knife"'
        )
        g.add_argument("--confidence", type=float, default=0.25)
        g.add_argument("--model", default="yoloe-26s-seg.pt", help="yoloe: weights (n/s/m/l/x)")
        g.add_argument("--device", default=None, help="yoloe: mps / cuda / cpu (default: auto)")
        g.add_argument("--imgsz", type=int, default=640, help="yoloe: inference size")
        g.add_argument(
            "--per-label-nms",
            action="store_true",
            help="yoloe: allow overlapping boxes with different labels (default: best label wins)",
        )

    p = sub.add_parser("serve", help="run the assistant + API for the visualizer")
    p.add_argument("--source", default=DEFAULT_SOURCE, help=SOURCE_HELP)
    p.add_argument("--host", default="0.0.0.0")
    p.add_argument("--port", type=int, default=8000)
    p.add_argument("--log-level", default="info")
    perception_args(p, default="none")
    p.add_argument("--interval", type=float, default=1.0, help="seconds between analyses")
    from .reasoning import REASONERS
    from .reasoning.llm import DEFAULT_MODEL, DEFAULT_URL

    g = p.add_argument_group("reasoning (needs --perceiver and --recipe)")
    g.add_argument(
        "--reasoner",
        choices=REASONERS,
        default="none",
        help="rules = check the recipe's expectations (no model); kev = Kev decision model; "
        "llm = ask a chat model",
    )
    g.add_argument("--kev-url", default="http://127.0.0.1:8009", help="kev: Kev server")
    g.add_argument(
        "--zones-file",
        help="where zones drawn in the UI are saved (default calibration/<recipe>.zones.json)",
    )
    g.add_argument(
        "--llm-url", default=DEFAULT_URL, help="OpenAI-compatible API (LM Studio default)"
    )
    g.add_argument("--llm-model", default=DEFAULT_MODEL)
    g.add_argument("--no-image", action="store_true", help="llm: send only the text scene summary")
    g.add_argument(
        "--reason-every",
        type=float,
        default=5.0,
        help="seconds between assessments (scene changes trigger one sooner)",
    )
    g = p.add_argument_group("coach voice (cooking sessions, ▶ start in the UI)")
    g.add_argument(
        "--coach",
        choices=["llm", "templates"],
        default="llm",
        help="llm = a chat model writes every line (templates if it's down); "
        "templates = fixed sentences",
    )
    g.add_argument("--coach-url", default=DEFAULT_URL, help="OpenAI-compatible API (LM Studio)")
    g.add_argument("--coach-model", default=DEFAULT_MODEL)
    g.add_argument(
        "--coach-no-image", action="store_true", help="don't send the camera image (faster)"
    )
    p.set_defaults(func=cmd_serve)

    p = sub.add_parser("analyze", help="run perception over a recorded clip → jsonl + video")
    p.add_argument("clip", help="video file, e.g. recordings/2026....mp4")
    p.add_argument("--every", type=float, default=1.0, help="analyse one frame per N seconds")
    p.add_argument("--out", help="output dir (default analysis/<clip>-<perceiver>)")
    perception_args(p, default="yoloe")
    p.set_defaults(func=cmd_analyze)

    p = sub.add_parser("bench", help="time a perceiver on frames from a source")
    p.add_argument("--source", default=DEFAULT_SOURCE, help=SOURCE_HELP)
    p.add_argument("--runs", type=int, default=20)
    perception_args(p, default="yoloe")
    p.set_defaults(func=cmd_bench)

    p = sub.add_parser("probe", help="check a camera source: fps, resolution, stalls")
    p.add_argument("--source", default=DEFAULT_SOURCE, help=SOURCE_HELP)
    p.add_argument("--seconds", type=float, default=10)
    p.set_defaults(func=cmd_probe)

    p = sub.add_parser("record", help="record a source to mp4 (test footage for model work)")
    p.add_argument("--source", default=DEFAULT_SOURCE, help=SOURCE_HELP)
    p.add_argument("--out", help="output path (default recordings/<timestamp>.mp4)")
    p.add_argument("--fps", type=float, default=15)
    p.add_argument("--seconds", type=float, default=None, help="stop after N seconds")
    p.add_argument("--status-every", type=float, default=30, help="status line every N seconds")
    p.set_defaults(func=cmd_record)

    p = sub.add_parser(
        "session",
        help="cooking session for Claude Code: MCP frame tools on a live feed or a recording",
    )
    p.add_argument(
        "--source",
        default=DEFAULT_SOURCE,
        help=f"camera URL / webcam index (live, recorded) or an .mp4 (replay). {SOURCE_HELP}",
    )
    p.add_argument("--start", default="0", help="replay: start at this video time, e.g. 6:00")
    p.add_argument("--speed", type=float, default=1.0, help="replay: clock speed, e.g. 4")
    p.add_argument(
        "--crop",
        default=None,
        help="work area x0,y0,x1,y1 (normalized 0-1); 'none' for full frames."
        " Default: --crop-file if it exists",
    )
    p.add_argument("--crop-file", default="calibration/crop.json")
    p.add_argument("--no-record", action="store_true", help="live: don't record video.mp4")
    p.add_argument(
        "--voice-engine",
        choices=["kokoro", "qwen3", "orpheus", "none"],
        default="kokoro",
        help="local TTS for the `say` tool (see session/voice.py); none = no voice",
    )
    p.add_argument("--voice", default=None, help="speaker, e.g. bm_george / ryan / tara")
    p.add_argument("--audio-out", default=None, help="output device (see `mics`); default: system")
    p.add_argument(
        "--listen",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="listen for 'Hey Claude' on the mic (default on; --no-listen to turn off)",
    )
    p.add_argument("--mic", default=None, help="input device index or name part (see `mics`)")
    p.add_argument(
        "--stt-model",
        default="mlx-community/parakeet-tdt-0.6b-v3",
        help="speech-to-text model (mlx-audio)",
    )
    p.add_argument("--voice-model", default=None, help="override the engine's HF model id")
    p.add_argument("--sessions-dir", default="sessions")
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=8790)
    p.set_defaults(func=cmd_session)

    p = sub.add_parser(
        "wait",
        help="(for Claude) block until a session event (timer, cook speaking, the hob"
        " changing) or a check-in timeout",
    )
    p.add_argument(
        "--timeout", default="180", help="session seconds (or 3m, 2:30) before a plain check-in"
    )
    p.add_argument("--url", default="http://127.0.0.1:8790")
    p.set_defaults(func=cmd_wait)

    p = sub.add_parser("tell", help="tell Claude something as if spoken (test without a mic)")
    p.add_argument("text", nargs="+")
    p.add_argument("--url", default="http://127.0.0.1:8790")
    p.set_defaults(func=cmd_tell)

    p = sub.add_parser("mics", help="list audio input/output devices")
    p.set_defaults(func=cmd_mics)

    p = sub.add_parser("report", help="write report.html for a session folder")
    p.add_argument("session_dir")
    p.add_argument(
        "--claude-transcript",
        default=None,
        help="Claude Code transcript .jsonl to merge in (default: auto-detect by time)",
    )
    p.add_argument("--open", action="store_true", help="open it in the browser")
    p.set_defaults(func=cmd_report)

    p = sub.add_parser("view", help="browse a session: scrollable timeline in the browser")
    p.add_argument(
        "session_dir",
        nargs="?",
        default="sessions",
        help="a session folder, or a folder of them (default: sessions/, newest first)",
    )
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=8791)
    p.add_argument("--open", action="store_true", help="open it in the browser")
    p.add_argument(
        "--no-transcript", action="store_true", help="don't merge Claude Code's transcript"
    )
    p.set_defaults(func=cmd_view)

    p = sub.add_parser("fake-camera", help="pretend to be the Pi: serve MJPEG at :8080/stream")
    p.add_argument(
        "--source", default=None, help="webcam index or video file (default: test pattern)"
    )
    p.add_argument("--host", default="0.0.0.0")
    p.add_argument("--port", type=int, default=8080)
    p.add_argument("--size", default="1280x720", help="test pattern size")
    p.add_argument("--fps", type=float, default=15, help="test pattern fps")
    p.set_defaults(func=cmd_fake_camera)

    args = parser.parse_args(argv)
    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(asctime)s %(levelname)-7s %(name)s: %(message)s",
        datefmt="%H:%M:%S",
    )
    args.func(args)


if __name__ == "__main__":
    main()
