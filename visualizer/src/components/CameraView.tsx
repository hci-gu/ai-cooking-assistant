import { useCallback, useEffect, useRef, useState } from "react";
import type { DetectionsData, SourceStatus } from "../types";
import { clearZone, colorFor, detectionKey, drawZone } from "../util";

type Mode = "synced" | "live" | "annotated";
type Point = [number, number];

export interface ZoneView {
  id: string;
  name: string;
  /** In frame pixels; null = not located yet. */
  polygon: Point[] | null;
  /** "manual" (drawn), "marker", a detector label, or undefined. */
  source?: string;
}

interface Props {
  assistantConnected: boolean;
  source: SourceStatus | null;
  detections: DetectionsData | null;
  hidden: Set<string>;
  hovered: string | null;
  onHover: (key: string | null) => void;
  zones: ZoneView[];
}

const MODE_HELP: Record<Mode, string> = {
  synced: "Each analysed frame with exactly its own detections. Use this to judge accuracy.",
  live: "Live feed with the latest detections on top. Boxes lag by up to one analysis interval.",
  annotated: "Server-rendered overlay: what a downstream model would be shown.",
};

/**
 * Camera feed + SVG overlay. Image and SVG both use "contain" scaling in the same box, so
 * overlay coordinates are source-pixel coordinates (viewBox).
 */
export function CameraView({
  assistantConnected,
  source,
  detections,
  hidden,
  hovered,
  onHover,
  zones,
}: Props) {
  const [mode, setMode] = useState<Mode>("synced");
  const [frozen, setFrozen] = useState(false);
  // In synced mode: the detections currently on screen, whose frame has finished loading.
  const [shown, setShown] = useState<DetectionsData | null>(null);
  const [frameError, setFrameError] = useState<string | null>(null);
  // Zone editing
  const [editing, setEditing] = useState(false);
  const [drawingZone, setDrawingZone] = useState<string | null>(null);
  const [editError, setEditError] = useState<string | null>(null);

  useEffect(() => {
    if (mode !== "synced" || frozen || !detections) return;
    // Preload, then swap image and boxes together so they never disagree.
    let cancelled = false;
    const img = new Image();
    img.onload = () => {
      if (cancelled) return;
      setShown(detections);
      setFrameError(null);
    };
    img.onerror = () => !cancelled && setFrameError(`could not load frame ${detections.frame_id}`);
    img.src = `/frames/${detections.frame_id}.jpg`;
    return () => {
      cancelled = true;
    };
  }, [mode, frozen, detections]);

  const overlayData = mode === "synced" ? shown : mode === "live" ? detections : null;
  const width = overlayData?.width ?? detections?.width ?? source?.width ?? 1280;
  const height = overlayData?.height ?? detections?.height ?? source?.height ?? 720;

  const cancelDrawing = useCallback(() => {
    setDrawingZone(null);
    setFrozen(false);
  }, []);

  /** A rectangle was dragged out: save it as the zone (a 4-corner polygon). */
  const saveRect = useCallback(
    async ([ax, ay]: Point, [bx, by]: Point) => {
      if (!drawingZone) return;
      const [x1, x2] = [Math.min(ax, bx) / width, Math.max(ax, bx) / width];
      const [y1, y2] = [Math.min(ay, by) / height, Math.max(ay, by) / height];
      if (x2 - x1 < 0.01 || y2 - y1 < 0.01) {
        setEditError("That was a click, not a drag: press, drag across the area, release.");
        return;
      }
      try {
        await drawZone(drawingZone, [
          [x1, y1],
          [x2, y1],
          [x2, y2],
          [x1, y2],
        ]);
        setEditError(null);
        cancelDrawing();
      } catch (e) {
        setEditError((e as Error).message);
      }
    },
    [drawingZone, width, height, cancelDrawing],
  );

  useEffect(() => {
    if (!drawingZone) return;
    const onKey = (e: KeyboardEvent) => e.key === "Escape" && cancelDrawing();
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, [drawingZone, cancelDrawing]);

  let image: React.ReactNode = null;
  if (!assistantConnected) {
    image = <div className="placeholder">assistant offline</div>;
  } else if (mode === "synced") {
    image = shown ? (
      <img src={`/frames/${shown.frame_id}.jpg`} alt={`analysed frame ${shown.frame_id}`} />
    ) : (
      <div className="placeholder">
        {detections === null
          ? "waiting for the first analysis… (is a perceiver running?)"
          : (frameError ?? "loading frame…")}
      </div>
    );
  } else {
    const src = mode === "live" ? "/stream.mjpg" : "/annotated.mjpg";
    image = <img key={src} src={src} alt="camera feed" />;
  }

  const drawingName = zones.find((z) => z.id === drawingZone)?.name;

  return (
    <section className="panel camera">
      <header>
        <h2>Camera</h2>
        <div className="controls">
          {zones.length > 0 && (
            <button
              className={editing ? "active" : ""}
              onClick={() => {
                setEditing(!editing);
                cancelDrawing();
              }}
            >
              ✎ zones
            </button>
          )}
          {mode === "synced" && (
            <button className={frozen ? "active" : ""} onClick={() => setFrozen(!frozen)}>
              {frozen ? "▶ resume" : "❚❚ freeze"}
            </button>
          )}
          <select value={mode} onChange={(e) => setMode(e.target.value as Mode)}>
            <option value="synced">synced (analysed frames)</option>
            <option value="live">live feed + latest boxes</option>
            <option value="annotated">server-annotated</option>
          </select>
        </div>
      </header>

      {editing && (
        <div className="zone-editor">
          {zones.map((z) => (
            <span key={z.id} className={`zone-chip ${drawingZone === z.id ? "active" : ""}`}>
              <button
                onClick={() => {
                  setDrawingZone(z.id);
                  setEditError(null);
                  setFrozen(true); // hold the image still while drawing
                }}
              >
                {z.source === "manual" ? "redraw" : "draw"} {z.name}
              </button>
              <span className="muted">{sourceLabel(z.source)}</span>
              {z.source === "manual" && (
                <button
                  title="remove the drawing (back to marker / detection)"
                  onClick={() => clearZone(z.id).catch((e: Error) => setEditError(e.message))}
                >
                  ✕
                </button>
              )}
            </span>
          ))}
          {/* Fixed height: nothing may move under the cursor while drawing. */}
          <div className="zone-help">
            <button
              onClick={cancelDrawing}
              style={{ visibility: drawingZone ? "visible" : "hidden" }}
            >
              cancel
            </button>
            {/* Errors go here too, not below: a new line would shift the image mid-drag. */}
            <span className={editError ? "error small" : "muted small"}>
              {editError ??
                (drawingZone
                  ? `Drag a rectangle over ${drawingName} on the image: it saves when you let go. Esc cancels.`
                  : "Pick a zone to draw. Drawn zones are saved and used until you redraw or remove them.")}
            </span>
          </div>
        </div>
      )}

      <div className="viewport" style={{ aspectRatio: `${width} / ${height}` }}>
        {image}
        {assistantConnected && source && !source.connected && (
          <div className="placeholder overlay-msg">
            camera disconnected{source.last_error ? `: ${source.last_error}` : ""}
          </div>
        )}
        {(overlayData || zones.length > 0 || drawingZone) && (
          <Overlay
            width={width}
            height={height}
            data={drawingZone ? null : overlayData}
            hidden={hidden}
            hovered={hovered}
            onHover={onHover}
            zones={zones}
            drawing={drawingZone !== null}
            onRect={saveRect}
          />
        )}
      </div>
      <footer className="camera-footer muted">
        <span>{MODE_HELP[mode]}</span>
        {overlayData && (
          <span className="stat">
            frame {overlayData.frame_id} · {overlayData.objects.length} objects ·{" "}
            {overlayData.inference_ms.toFixed(0)} ms inference · ready{" "}
            {overlayData.latency_ms.toFixed(0)} ms after capture
            {frozen && mode === "synced" ? " · FROZEN" : ""}
          </span>
        )}
      </footer>
    </section>
  );
}

function sourceLabel(source?: string): string {
  if (!source) return "not located";
  if (source === "manual") return "drawn";
  if (source === "marker") return "from marker";
  return `detected (${source})`;
}

function Overlay({
  width,
  height,
  data,
  hidden,
  hovered,
  onHover,
  zones,
  drawing,
  onRect,
}: {
  width: number;
  height: number;
  data: DetectionsData | null;
  hidden: Set<string>;
  hovered: string | null;
  onHover: (key: string | null) => void;
  zones: ZoneView[];
  drawing: boolean;
  onRect: (a: Point, b: Point) => void;
}) {
  const svgRef = useRef<SVGSVGElement>(null);
  // The rectangle being dragged: [start corner, current corner].
  const [draft, setDraft] = useState<[Point, Point] | null>(null);
  useEffect(() => {
    if (!drawing) setDraft(null);
  }, [drawing]);
  const fontSize = Math.max(14, height / 36);

  const toImage = (e: React.PointerEvent): Point | null => {
    const svg = svgRef.current;
    const ctm = svg?.getScreenCTM();
    if (!svg || !ctm) return null;
    const pt = new DOMPoint(e.clientX, e.clientY).matrixTransform(ctm.inverse());
    return [
      Math.round(Math.min(Math.max(pt.x, 0), width)),
      Math.round(Math.min(Math.max(pt.y, 0), height)),
    ];
  };

  return (
    <svg
      ref={svgRef}
      viewBox={`0 0 ${width} ${height}`}
      preserveAspectRatio="xMidYMid meet"
      className={drawing ? "drawing" : ""}
    >
      {zones.map(
        ({ id, name, polygon, source }) =>
          polygon && (
            <g key={id} className={`zone ${source === "manual" ? "manual" : ""}`}>
              <polygon points={polygon.map((p) => p.join(",")).join(" ")} />
              <text
                x={Math.min(...polygon.map((p) => p[0])) + 8}
                y={Math.max(...polygon.map((p) => p[1])) - 10}
                fontSize={fontSize * 1.4}
              >
                {name}
              </text>
            </g>
          ),
      )}

      {data?.objects.map((d, i) => {
        if (hidden.has(d.label)) return null;
        const key = detectionKey(d, i);
        const [x1, y1, x2, y2] = d.bbox;
        const color = colorFor(d);
        const dim = hovered !== null && hovered !== key;
        const text = `${d.track_id != null ? `#${d.track_id} ` : ""}${d.label} ${d.score.toFixed(2)}`;
        return (
          <g
            key={key}
            className="det"
            opacity={dim ? 0.25 : 1}
            onMouseEnter={() => onHover(key)}
            onMouseLeave={() => onHover(null)}
          >
            {d.polygon && (
              <polygon
                points={d.polygon.map((p) => p.join(",")).join(" ")}
                fill={color}
                fillOpacity={hovered === key ? 0.4 : 0.18}
                stroke={color}
                strokeWidth={2}
              />
            )}
            <rect
              x={x1}
              y={y1}
              width={x2 - x1}
              height={y2 - y1}
              fill="transparent"
              stroke={color}
              strokeWidth={hovered === key ? 5 : 3}
            />
            <text x={x1 + 4} y={Math.max(fontSize, y1 - 6)} fill={color} fontSize={fontSize}>
              {text}
            </text>
          </g>
        );
      })}

      {drawing && (
        <g className="draft">
          {/* Catches the drag anywhere on the image. Pointer capture keeps the drag going
              even if the cursor leaves the image. */}
          <rect
            x={0}
            y={0}
            width={width}
            height={height}
            fill="transparent"
            onPointerDown={(e) => {
              if (e.button !== 0) return;
              const p = toImage(e);
              if (!p) return;
              e.currentTarget.setPointerCapture(e.pointerId);
              e.preventDefault();
              setDraft([p, p]);
            }}
            onPointerMove={(e) => {
              if (!draft) return;
              const p = toImage(e);
              if (p) setDraft([draft[0], p]);
            }}
            onPointerUp={(e) => {
              if (!draft) return;
              const p = toImage(e) ?? draft[1];
              setDraft(null);
              onRect(draft[0], p);
            }}
            onPointerCancel={() => setDraft(null)}
          />
          {draft && (
            <rect
              className="box"
              x={Math.min(draft[0][0], draft[1][0])}
              y={Math.min(draft[0][1], draft[1][1])}
              width={Math.abs(draft[1][0] - draft[0][0])}
              height={Math.abs(draft[1][1] - draft[0][1])}
            />
          )}
        </g>
      )}
    </svg>
  );
}
