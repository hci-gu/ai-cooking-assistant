# visualizer

Browser UI for the assistant: live camera feed with an overlay, event log, and the active
recipe with progress. Vite + React + TypeScript, no UI framework.

```bash
npm install
npm run dev          # http://localhost:5173, proxies to the assistant on :8000
ASSISTANT_URL=http://gpu-box.local:8000 npm run dev   # assistant on another machine
npm run typecheck
```

The dev server proxies `/api`, `/ws`, `/stream.mjpg`, `/annotated.mjpg` and `/snapshot.jpg` to
the assistant, so the app only uses same-origin URLs.

## How it works
- `hooks/useAssistant.ts`: one WebSocket to `/ws` (auto-reconnect). The `hello` message
  seeds the state (recipe, status, event history), then live events are applied in a reducer.
- `components/CameraView.tsx`: `<img src="/stream.mjpg">` plus an SVG overlay whose
  `viewBox` is the source resolution, so detections are drawn in source-pixel coordinates.
  The browser's stream goes to the assistant (not the Pi), so it keeps working while the
  camera reconnects.
- `types.ts`: mirrors the Python event and recipe models. Keep the two in sync.

## Debugging detections
- **Camera → synced** (default): each analysed frame with exactly its own detections. Use
  this to judge accuracy. **Freeze** holds the current frame. **Live** draws the latest
  boxes over the moving feed. They lag by up to one analysis interval, so check
  alignment in synced mode instead.
- **Detections**: grouped by label, with track ID and score. Hover to highlight on the
  image, untick a label to hide it. "Not seen" lists vocabulary with no hits.
- **Perception**: on/off, interval, confidence threshold and the vocabulary, all applied on
  the server immediately (⌘↵ applies vocabulary edits). The chart shows inference time and
  capture→result latency for the last 60 analyses.
