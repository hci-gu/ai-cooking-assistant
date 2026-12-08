import type { Detection, PerceptionConfig } from "./types";

const GOLDEN_ANGLE = 137.508;

/** Stable colour per track (or label when untracked). Same in overlay and lists. */
export function colorFor(d: Pick<Detection, "track_id" | "label">): string {
  // Track ids are small sequential ints: golden-angle steps keep neighbours far apart in hue.
  // Labels: FNV-1a hash first, then the same spread.
  let n = d.track_id ?? 0;
  if (d.track_id == null) {
    n = 2166136261;
    for (const c of d.label) n = Math.imul(n ^ c.charCodeAt(0), 16777619) >>> 0;
  }
  return `hsl(${Math.floor((n * GOLDEN_ANGLE) % 360)} 85% 60%)`;
}

/** Identifies one detection across components (for hover highlighting). */
export function detectionKey(d: Detection, index: number): string {
  return d.track_id != null ? `t${d.track_id}` : `i${index}`;
}

export async function updatePerception(patch: Partial<PerceptionConfig>): Promise<void> {
  const res = await fetch("/api/perception", {
    method: "PUT",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(patch),
  });
  if (!res.ok) throw new Error(`${res.status}: ${await res.text()}`);
}

export async function updateReasoning(patch: Record<string, unknown>): Promise<void> {
  const res = await fetch("/api/reasoning", {
    method: "PUT",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(patch),
  });
  if (!res.ok) throw new Error(`${res.status}: ${await res.text()}`);
}

export async function runReasoningNow(): Promise<void> {
  const res = await fetch("/api/reasoning/run", { method: "POST" });
  if (!res.ok) throw new Error(`${res.status}: ${await res.text()}`);
}

/** Draw a zone: polygon in normalized (0-1) image coordinates. */
export async function drawZone(zoneId: string, polygon: number[][]): Promise<void> {
  const res = await fetch(`/api/zones/${encodeURIComponent(zoneId)}`, {
    method: "PUT",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ polygon }),
  });
  if (!res.ok) throw new Error(`${res.status}: ${await res.text()}`);
}

export async function clearZone(zoneId: string): Promise<void> {
  const res = await fetch(`/api/zones/${encodeURIComponent(zoneId)}`, { method: "DELETE" });
  if (!res.ok) throw new Error(`${res.status}: ${await res.text()}`);
}

/** Start cooking: progress back to step 1, the coach starts talking. */
export async function startSession(): Promise<void> {
  const res = await fetch("/api/session/start", { method: "POST" });
  if (!res.ok) throw new Error(`${res.status}: ${await res.text()}`);
}

export async function stopSession(): Promise<void> {
  const res = await fetch("/api/session/stop", { method: "POST" });
  if (!res.ok) throw new Error(`${res.status}: ${await res.text()}`);
}

/** Change how the coach's lines are written: {mode: "llm" | "templates", use_image, ...}. */
export async function updateCoach(patch: Record<string, unknown>): Promise<void> {
  const res = await fetch("/api/coach", {
    method: "PUT",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(patch),
  });
  if (!res.ok) throw new Error(`${res.status}: ${await res.text()}`);
}
