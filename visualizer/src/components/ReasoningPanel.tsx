import { useEffect, useState } from "react";
import type {
  ReasoningConfig,
  ReasoningResult,
  ReasoningState,
  ReasoningStats,
  Recipe,
  SceneData,
} from "../types";
import { runReasoningNow, updateReasoning } from "../util";

interface Props {
  recipe: Recipe | null;
  config: ReasoningConfig | null;
  stats: ReasoningStats | null;
  result: ReasoningResult | null;
  scene: SceneData | null;
}

/** Where are we in the recipe, and why the reasoner thinks so. */
export function ReasoningPanel({ recipe, config, stats, result, scene }: Props) {
  const [error, setError] = useState<string | null>(null);
  const [showDebug, setShowDebug] = useState(false);
  const [debug, setDebug] = useState<ReasoningState["debug"] | null>(null);

  // Debug details (prompt/state, per-step probabilities) aren't streamed: fetch them after
  // each new answer while the section is open.
  useEffect(() => {
    if (!showDebug || !config) return;
    let cancelled = false;
    fetch("/api/reasoning")
      .then((r) => r.json())
      .then((s: ReasoningState) => !cancelled && setDebug(s.debug))
      .catch((e: Error) => !cancelled && setError(e.message));
    return () => {
      cancelled = true;
    };
  }, [showDebug, result, config]);

  if (!config) {
    return (
      <section className="panel reasoning">
        <header>
          <h2>Reasoning</h2>
        </header>
        <p className="muted">
          Off. Start the assistant with <code>--reasoner kev</code> (or <code>rules</code> /{" "}
          <code>llm</code>), plus a perceiver and a recipe.
        </p>
      </section>
    );
  }

  const send = (fn: () => Promise<void>) => fn().then(() => setError(null), (e: Error) => setError(e.message));
  const steps = recipe?.steps ?? [];
  const index = steps.findIndex((s) => s.id === result?.current_step);
  const finished = result?.current_step === "finished";
  const current = index >= 0 ? steps[index] : null;
  const zoneNames = Object.fromEntries((recipe?.zones ?? []).map((z) => [z.id, z.name]));
  const pFulfilled = (debug?.p_fulfilled ?? null) as Record<string, number> | null;

  return (
    <section className="panel reasoning">
      <header>
        <h2>Reasoning</h2>
        {stats && (
          <span
            className={`pill ${stats.state === "error" ? "bad" : stats.state === "disabled" ? "" : "ok"}`}
          >
            {stats.reasoner}
            {stats.model ? ` · ${stats.model}` : ""} · {stats.state}
          </span>
        )}
      </header>

      <div className="now">
        {finished ? (
          <p className="now-step">✓ Recipe finished</p>
        ) : current ? (
          <>
            <p className="muted">
              Step {index + 1} of {steps.length}
            </p>
            <p className="now-step">{current.instruction}</p>
            {current.done_when && <p className="muted small">done when: {current.done_when}</p>}
          </>
        ) : (
          <p className="muted">No assessment yet: waiting for perception.</p>
        )}
        {result && (
          <p className="small">
            <span className="muted">{result.observation}</span>
            <br />
            <span className="stat muted">
              confidence {result.confidence.toFixed(2)} · {result.latency_ms} ms · {result.trigger}
              {stats ? ` · #${stats.assessments}` : ""}
            </span>
          </p>
        )}
      </div>
      {stats?.last_error && <p className="error">{stats.last_error}</p>}

      {scene && (
        <table className="scene">
          <tbody>
            {Object.entries(scene.zones).map(([zid, items]) => (
              <tr key={zid}>
                <th>
                  {zoneNames[zid] ?? zid}
                  {!scene.zone_polygons?.[zid] && (
                    <span className="bad-text" title="zone not located: draw it (✎ zones)">
                      {" "}
                      ?
                    </span>
                  )}
                </th>
                <td>{fmtItems(items)}</td>
              </tr>
            ))}
            <tr>
              <th className="muted">elsewhere</th>
              <td className="muted">{fmtItems(scene.elsewhere)}</td>
            </tr>
          </tbody>
        </table>
      )}

      <div className="row controls-row">
        <label>
          <input
            type="checkbox"
            checked={config.enabled}
            onChange={(e) => send(() => updateReasoning({ enabled: e.target.checked }))}
          />
          enabled
        </label>
        <label>
          every
          <select
            value={config.interval_s}
            onChange={(e) => send(() => updateReasoning({ interval_s: Number(e.target.value) }))}
          >
            {[1, 2, 5, 10, 30].map((s) => (
              <option key={s} value={s}>
                {s} s
              </option>
            ))}
          </select>
        </label>
        <button onClick={() => send(runReasoningNow)}>re-assess now</button>
      </div>
      {error && <p className="error">{error}</p>}

      <details onToggle={(e) => setShowDebug((e.target as HTMLDetailsElement).open)}>
        <summary>debug: what the reasoner was asked</summary>
        {pFulfilled && (
          <ul className="p-steps">
            {steps.map((s, i) => (
              <li key={s.id} className={s.id === result?.current_step ? "current" : ""}>
                <span className="muted">{i + 1}.</span>
                <span className="p-label">{s.id}</span>
                <span className="score-bar">
                  <span style={{ width: `${(pFulfilled[s.id] ?? 0) * 100}%` }} />
                </span>
                <span className="stat">{(pFulfilled[s.id] ?? 0).toFixed(2)}</span>
              </li>
            ))}
          </ul>
        )}
        {debug && <DebugDetails debug={debug} />}
      </details>
    </section>
  );
}

function DebugDetails({ debug }: { debug: Record<string, unknown> }) {
  // kev: state text; llm: per-check prompt + raw answer; rules: checks list.
  const { state, checks, p_fulfilled: _p, ...rest } = debug as {
    state?: string;
    checks?: unknown[];
    p_fulfilled?: unknown;
  } & Record<string, unknown>;
  return (
    <div className="debug">
      {state && <pre>{state}</pre>}
      {Array.isArray(checks) &&
        checks.map((c, i) =>
          typeof c === "string" ? (
            <div key={i} className="small mono">
              {c}
            </div>
          ) : (
            <pre key={i}>{JSON.stringify(c, null, 2)}</pre>
          ),
        )}
      <pre className="muted">{JSON.stringify(rest, null, 2)}</pre>
    </div>
  );
}

function fmtItems(items: Record<string, number>): string {
  const entries = Object.entries(items);
  if (!entries.length) return "–";
  return entries.map(([k, n]) => (n > 1 ? `${n}× ${k}` : k)).join(", ");
}
