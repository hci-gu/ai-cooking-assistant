import { useEffect, useMemo, useState } from "react";
import type { SpokenFeedback } from "../hooks/useAssistant";
import { keepAudioAwake, say, useSpeech, useVoices } from "../hooks/useSpeech";
import type { CoachConfig, Recipe, SessionData } from "../types";
import { startSession, stopSession, updateCoach } from "../util";

interface Props {
  recipe: Recipe | null;
  session: SessionData | null;
  coachConfig: CoachConfig | null;
  feedback: SpokenFeedback[];
}

const KIND_ICON: Record<string, string> = {
  instruction: "→",
  warning: "⚠",
  reminder: "…",
  timer: "⏱",
  done: "✓",
  stopped: "■",
  remark: "“",
};

/** Start/stop cooking, the coach's schedule and timers, and what it said (out loud). */
export function CookingPanel({ recipe, session, coachConfig, feedback }: Props) {
  const [error, setError] = useState<string | null>(null);
  const [speak, setSpeak] = useState(() => localStorage.getItem("speak") !== "off");
  const [voiceName, setVoiceName] = useState(() => localStorage.getItem("voice") ?? "");
  const voices = useVoices();
  const [rate, setRate] = useState(() => Number(localStorage.getItem("rate") ?? 0.95));
  const voice = voices.find((v) => v.name === voiceName) ?? null;
  useSpeech(feedback, speak, { voice, rate });
  const cooking = session?.state === "cooking";
  // Keep the speakers awake while cooking, or the start of each sentence is cut off.
  useEffect(() => {
    keepAudioAwake(speak && cooking);
  }, [speak, cooking]);
  useEffect(() => () => keepAudioAwake(false), []);

  // Server clock, ticking locally: offset taken when each snapshot arrives.
  const offset = useMemo(() => (session ? session.now - Date.now() / 1000 : 0), [session]);
  const [now, setNow] = useState(() => Date.now() / 1000 + offset);
  useEffect(() => {
    const id = setInterval(() => setNow(Date.now() / 1000 + offset), 250);
    return () => clearInterval(id);
  }, [offset]);

  if (!session) {
    return (
      <section className="panel cooking">
        <header>
          <h2>Cooking</h2>
        </header>
        <p className="muted">
          The coach needs step tracking: start the assistant with <code>--reasoner kev</code>.
        </p>
      </section>
    );
  }

  const send = (fn: () => Promise<void>) =>
    fn().then(
      () => setError(null),
      (e: Error) => setError(e.message),
    );
  const steps = recipe?.steps ?? [];
  const stepById = Object.fromEntries(steps.map((s) => [s.id, s]));
  const zoneName = Object.fromEntries((recipe?.zones ?? []).map((z) => [z.id, z.name]));
  const started = session.started_at;
  const end = session.finished_at ?? now;
  const current = session.plan.find((p) => p.status === "current");
  const last = session.plan[session.plan.length - 1];
  const expectedTotal = started && last?.expected_end ? last.expected_end - started : null;

  return (
    <section className="panel cooking">
      <header>
        <h2>Cooking</h2>
        <span className={`pill ${cooking ? "ok" : ""}`}>{session.state}</span>
      </header>

      <div className="row cook-controls">
        {cooking ? (
          <button onClick={() => send(stopSession)}>■ stop</button>
        ) : (
          // Also unlocks speech: browsers only speak after the user has clicked something.
          <button className="start" onClick={() => send(startSession)}>
            ▶ {session.state === "finished" ? "cook again" : "start cooking"}
          </button>
        )}
        {started && session.state !== "idle" && (
          <span className="clock stat">
            {fmt(end - started)}
            {expectedTotal && cooking ? (
              <span className="muted"> / ~{fmt(expectedTotal)}</span>
            ) : null}
          </span>
        )}
        <label className="speak">
          <input
            type="checkbox"
            checked={speak}
            onChange={(e) => {
              setSpeak(e.target.checked);
              localStorage.setItem("speak", e.target.checked ? "on" : "off");
            }}
          />
          🔊 speak
        </label>
        <select
          value={voiceName}
          onChange={(e) => {
            setVoiceName(e.target.value);
            localStorage.setItem("voice", e.target.value);
          }}
          title="voice"
        >
          <option value="">default voice</option>
          {voices.map((v) => (
            <option key={v.name} value={v.name}>
              {v.name}
            </option>
          ))}
        </select>
        <select
          value={rate}
          onChange={(e) => {
            setRate(Number(e.target.value));
            localStorage.setItem("rate", e.target.value);
          }}
          title="speaking rate"
        >
          {[0.8, 0.85, 0.9, 0.95, 1, 1.1].map((r) => (
            <option key={r} value={r}>
              {r}×
            </option>
          ))}
        </select>
        <button
          title="test the voice"
          onClick={() => {
            keepAudioAwake(true);
            say("Put both carrots and the red onion on the cutting board.", { voice, rate }, () => {
              if (!cooking) keepAudioAwake(false);
            });
          }}
        >
          test
        </button>
      </div>
      {coachConfig && (
        <div className="row cook-controls coach-mode">
          <span className="muted">lines written by</span>
          <select
            value={coachConfig.mode}
            onChange={(e) => send(() => updateCoach({ mode: e.target.value }))}
          >
            <option value="llm">language model</option>
            <option value="templates">templates</option>
          </select>
          {coachConfig.mode === "llm" && (
            <label>
              <input
                type="checkbox"
                checked={coachConfig.use_image}
                onChange={(e) => send(() => updateCoach({ use_image: e.target.checked }))}
              />
              sees the camera
            </label>
          )}
        </div>
      )}
      {error && <p className="error">{error}</p>}

      {cooking && current && (
        <CurrentStep
          instruction={stepById[current.id]?.instruction ?? current.id}
          index={steps.findIndex((s) => s.id === current.id)}
          total={steps.length}
          start={current.expected_start ?? now}
          end={current.expected_end ?? now}
          baseline={session.baseline ?? now}
          now={now}
        />
      )}

      {session.timers.length > 0 && (
        <ul className="timers">
          {session.timers.map((t) => (
            <li key={t.step_id}>
              ⏱ <b>{fmt(Math.max(0, t.ends_at - now))}</b> {t.items.join(", ")}{" "}
              <span className="muted">
                in {zoneName[t.zone] ?? t.zone} ({t.duration_s} s)
              </span>
            </li>
          ))}
        </ul>
      )}

      {session.deviations.length > 0 && (
        <ul className="deviations">
          {session.deviations.map((d) => (
            <li key={`${d.kind}-${d.item}-${d.zone}`}>
              ⚠ {d.kind === "ahead" ? "too soon" : d.kind === "early" ? "moved too early" : "missing"}
              : {d.count > 1 ? `${d.count}× ` : ""}
              {d.item} <span className="muted">({zoneName[d.zone] ?? d.zone})</span>
            </li>
          ))}
        </ul>
      )}

      {session.state !== "idle" && started && (
        <ol className="plan">
          {session.plan.map((p, i) => (
            <li key={p.id} className={p.status}>
              <span className="muted">{i + 1}.</span>
              <span className="plan-id">{p.id}</span>
              <span className="stat muted">
                {p.status === "done"
                  ? p.completed_at
                    ? `✓ ${fmt(p.completed_at - started)}`
                    : "✓"
                  : `~${fmt((p.expected_end ?? now) - started)}`}
              </span>
            </li>
          ))}
        </ol>
      )}

      <ul className="feedback">
        {feedback.length === 0 && (
          <li className="muted">
            Press start, then follow the recipe. The coach speaks each step, and warns when
            something goes off-plan.
          </li>
        )}
        {feedback.slice(0, 8).map((f) => (
          <li key={f.id} className={f.kind}>
            <span className="icon">{KIND_ICON[f.kind] ?? "·"}</span>
            <span>
              {f.message}
              {f.source && (
                <span
                  className={`source ${f.source}`}
                  title={f.source === "llm" ? "written by the language model" : "template line"}
                >
                  {f.source === "template"
                    ? "template"
                    : f.prepared
                      ? "✨ prepared"
                      : `✨${f.latency_ms ? ` ${(f.latency_ms / 1000).toFixed(1)} s` : ""}`}
                </span>
              )}
            </span>
            <span className="stat muted">
              {started && f.ts >= started ? fmt(f.ts - started) : ""}
            </span>
          </li>
        ))}
      </ul>
    </section>
  );
}

function CurrentStep(props: {
  instruction: string;
  index: number;
  total: number;
  start: number;
  end: number;
  baseline: number;
  now: number;
}) {
  const { instruction, index, total, start, end, baseline, now } = props;
  const waiting = start - now; // a timer blocks this step
  const span = Math.max(1, end - start);
  const frac = Math.min(1, Math.max(0, (now - start) / span));
  const behind = now - end;
  return (
    <div className="now">
      <p className="muted">
        Step {index + 1} of {total} · on it for {fmt(now - baseline)}
      </p>
      <p className="now-step">{instruction}</p>
      {waiting > 0.5 ? (
        <p className="small muted">wait {fmt(waiting)} for the timer first</p>
      ) : (
        <>
          <div className="score-bar">
            <span style={{ width: `${frac * 100}%`, background: behind > 0 ? "var(--bad)" : "var(--ok)" }} />
          </div>
          <p className="small">
            {behind > 0 ? (
              <span className="bad-text">behind by {fmt(behind)}</span>
            ) : (
              <span className="muted">expected in {fmt(-behind)}</span>
            )}
          </p>
        </>
      )}
    </div>
  );
}

function fmt(seconds: number): string {
  const s = Math.max(0, Math.round(seconds));
  return `${Math.floor(s / 60)}:${String(s % 60).padStart(2, "0")}`;
}
