import { useEffect, useRef, useState } from "react";
import type { Timing } from "../hooks/useAssistant";
import type { PerceptionConfig, PerceptionStats } from "../types";
import { updatePerception } from "../util";

interface Props {
  config: PerceptionConfig | null;
  stats: PerceptionStats | null;
  timings: Timing[];
}

/** Live perception controls (applied on the server immediately) + timing chart. */
export function PerceptionPanel({ config, stats, timings }: Props) {
  const [error, setError] = useState<string | null>(null);
  const [vocabDraft, setVocabDraft] = useState("");
  const [vocabDirty, setVocabDirty] = useState(false);
  const [confidence, setConfidence] = useState(0.25);
  const confTimer = useRef<ReturnType<typeof setTimeout>>(undefined);

  // Follow server-side changes unless the user is mid-edit.
  useEffect(() => {
    if (!config) return;
    if (!vocabDirty) setVocabDraft(config.vocabulary.join("\n"));
    setConfidence(config.confidence);
  }, [config]);

  if (!config) {
    return (
      <section className="panel perception">
        <header>
          <h2>Perception</h2>
        </header>
        <p className="muted">
          Off. Start the assistant with <code>--perceiver yoloe</code> (or <code>blobs</code> for the
          test pattern).
        </p>
      </section>
    );
  }

  const send = (patch: Partial<PerceptionConfig>) =>
    updatePerception(patch).then(
      () => setError(null),
      (e: Error) => setError(e.message),
    );

  const applyVocab = () => {
    const vocabulary = vocabDraft
      .split(/[\n,]/)
      .map((v) => v.trim())
      .filter(Boolean);
    send({ vocabulary }).then(() => setVocabDirty(false));
  };

  return (
    <section className="panel perception">
      <header>
        <h2>Perception</h2>
        {stats && (
          <span className={`pill ${stats.state === "running" ? "ok" : stats.state === "error" ? "bad" : ""}`}>
            {stats.perceiver} · {stats.state}
          </span>
        )}
      </header>

      {stats && (
        <div className="kv">
          <span>avg inference</span>
          <span className="stat">{stats.avg_inference_ms?.toFixed(0) ?? "–"} ms</span>
          <span>analysed</span>
          <span className="stat">
            {stats.processed} frames{stats.errors ? `, ${stats.errors} errors` : ""}
          </span>
          {stats.load_ms != null && (
            <>
              <span>model load</span>
              <span className="stat">{(stats.load_ms / 1000).toFixed(1)} s</span>
            </>
          )}
        </div>
      )}
      {stats?.last_error && <p className="error">{stats.last_error}</p>}

      <TimingChart timings={timings} />

      <div className="controls-grid">
        <label>
          <input type="checkbox" checked={config.enabled} onChange={(e) => send({ enabled: e.target.checked })} />
          enabled
        </label>
        <label>
          every
          <select value={config.interval_s} onChange={(e) => send({ interval_s: Number(e.target.value) })}>
            {[0.25, 0.5, 1, 2, 5].map((s) => (
              <option key={s} value={s}>
                {s} s
              </option>
            ))}
          </select>
        </label>
        <label className="wide">
          confidence ≥ <span className="stat">{confidence.toFixed(2)}</span>
          <input
            type="range"
            min={0.05}
            max={0.95}
            step={0.05}
            value={confidence}
            onChange={(e) => {
              const v = Number(e.target.value);
              setConfidence(v);
              clearTimeout(confTimer.current);
              confTimer.current = setTimeout(() => send({ confidence: v }), 250);
            }}
          />
        </label>
      </div>

      <label className="vocab">
        <span>
          vocabulary <span className="muted">(one per line; what the model looks for)</span>
        </span>
        <textarea
          rows={8}
          value={vocabDraft}
          spellCheck={false}
          onChange={(e) => {
            setVocabDraft(e.target.value);
            setVocabDirty(true);
          }}
          onKeyDown={(e) => {
            if (e.key === "Enter" && (e.metaKey || e.ctrlKey)) applyVocab();
          }}
        />
      </label>
      <div className="row">
        <button disabled={!vocabDirty} onClick={applyVocab}>
          apply (⌘↵)
        </button>
        <button
          disabled={!vocabDirty}
          onClick={() => {
            setVocabDraft(config.vocabulary.join("\n"));
            setVocabDirty(false);
          }}
        >
          revert
        </button>
      </div>
      {error && <p className="error">{error}</p>}
    </section>
  );
}

/** Inference time and capture→result latency for the last N analyses. */
function TimingChart({ timings }: { timings: Timing[] }) {
  if (timings.length < 2) return null;
  const W = 300;
  const H = 60;
  const max = Math.max(...timings.map((t) => Math.max(t.inference_ms, t.latency_ms)), 1);
  const line = (key: "inference_ms" | "latency_ms") =>
    timings
      .map((t, i) => `${(i / (timings.length - 1)) * W},${H - (t[key] / max) * (H - 4) - 2}`)
      .join(" ");
  const last = timings[timings.length - 1];
  return (
    <figure className="timing">
      <svg viewBox={`0 0 ${W} ${H}`} preserveAspectRatio="none">
        <polyline points={line("latency_ms")} className="latency" />
        <polyline points={line("inference_ms")} className="inference" />
      </svg>
      <figcaption>
        <span className="legend inference">inference {last.inference_ms.toFixed(0)} ms</span>
        <span className="legend latency">capture → ready {last.latency_ms.toFixed(0)} ms</span>
        <span className="muted">max {max.toFixed(0)} ms</span>
      </figcaption>
    </figure>
  );
}
