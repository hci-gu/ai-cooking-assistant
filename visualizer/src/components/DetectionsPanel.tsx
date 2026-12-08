import type { DetectionsData } from "../types";
import { colorFor, detectionKey } from "../util";

interface Props {
  detections: DetectionsData | null;
  vocabulary: string[];
  hidden: Set<string>;
  onToggleLabel: (label: string) => void;
  hovered: string | null;
  onHover: (key: string | null) => void;
}

/** What the latest analysis found, grouped by label. Also lists vocabulary with no hits. */
export function DetectionsPanel({ detections, vocabulary, hidden, onToggleLabel, hovered, onHover }: Props) {
  const objects = (detections?.objects ?? []).map((d, i) => ({ d, key: detectionKey(d, i) }));
  const byLabel = new Map<string, typeof objects>();
  for (const o of objects) byLabel.set(o.d.label, [...(byLabel.get(o.d.label) ?? []), o]);
  const labels = [...byLabel.keys()].sort();
  const missing = vocabulary.filter((v) => !byLabel.has(v));

  return (
    <section className="panel detections">
      <header>
        <h2>Detections</h2>
        <span className="muted">
          {detections ? `${objects.length} in frame ${detections.frame_id}` : "none yet"}
        </span>
      </header>
      <ul className="det-groups">
        {labels.map((label) => (
          <li key={label} className={hidden.has(label) ? "hidden-label" : ""}>
            <label className="det-label">
              <input
                type="checkbox"
                checked={!hidden.has(label)}
                onChange={() => onToggleLabel(label)}
              />
              {label}
              <span className="muted"> ×{byLabel.get(label)!.length}</span>
            </label>
            <ul>
              {byLabel.get(label)!.map(({ d, key }) => (
                <li
                  key={key}
                  className={`det-row ${hovered === key ? "hovered" : ""}`}
                  onMouseEnter={() => onHover(key)}
                  onMouseLeave={() => onHover(null)}
                >
                  <span className="swatch" style={{ background: colorFor(d) }} />
                  <span className="track">{d.track_id != null ? `#${d.track_id}` : "–"}</span>
                  <span className="score-bar">
                    <span style={{ width: `${d.score * 100}%`, background: colorFor(d) }} />
                  </span>
                  <span className="stat">{d.score.toFixed(2)}</span>
                </li>
              ))}
            </ul>
          </li>
        ))}
      </ul>
      {missing.length > 0 && (
        <p className="muted missing">
          <strong>not seen:</strong> {missing.join(", ")}
        </p>
      )}
    </section>
  );
}
