import type { Status } from "../types";

export function StatusBar({ connected, status }: { connected: boolean; status: Status | null }) {
  const s = status?.source;
  return (
    <header className="statusbar">
      <h1>Cooking assistant</h1>
      <Pill ok={connected} label={connected ? "assistant" : "assistant offline"} />
      {s && (
        <>
          <Pill ok={s.connected} label={s.connected ? "camera" : "camera offline"} />
          <span className="stat">{s.fps.toFixed(1)} fps</span>
          {s.width && (
            <span className="stat">
              {s.width}×{s.height}
            </span>
          )}
          {s.last_frame_age !== null && (
            <span className="stat">frame age {(s.last_frame_age * 1000).toFixed(0)} ms</span>
          )}
          <span className="stat muted" title={s.spec}>
            {s.spec}
          </span>
        </>
      )}
    </header>
  );
}

function Pill({ ok, label }: { ok: boolean; label: string }) {
  return <span className={`pill ${ok ? "ok" : "bad"}`}>{label}</span>;
}
