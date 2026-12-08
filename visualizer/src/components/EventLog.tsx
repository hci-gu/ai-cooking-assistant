import type { AssistantEvent } from "../types";

export function EventLog({ events }: { events: AssistantEvent[] }) {
  return (
    <section className="panel events">
      <header>
        <h2>Events</h2>
        <span className="muted">{events.length}</span>
      </header>
      <ol>
        {events.map((e) => (
          <li key={e.id} className={`event type-${e.type.replace(".", "-")}`}>
            <time>{new Date(e.ts * 1000).toLocaleTimeString()}</time>
            <span className="badge">{e.type}</span>
            <span className="summary">{summarize(e)}</span>
          </li>
        ))}
      </ol>
    </section>
  );
}

function summarize(e: AssistantEvent): string {
  const d = e.data as Record<string, unknown>;
  switch (e.type) {
    case "log":
      return String(d.message ?? "");
    case "feedback":
      return String(d.message ?? "");
    case "source.connected":
      return String(d.source ?? "");
    case "source.disconnected":
      return String(d.error ?? "");
    case "recipe.loaded":
      return (d.recipe as { title?: string })?.title ?? "";
    case "recipe.progress":
      return `${d.previous_step ?? "start"} → ${d.current_step} (${Math.round(
        Number(d.confidence ?? 0) * 100,
      )}%) ${d.reasoning ?? ""}`;
    case "reasoning.config":
    case "perception.config":
      return Object.entries(d)
        .filter(([k]) => k !== "vocabulary")
        .map(([k, v]) => `${k}=${v}`)
        .join(" ");
    default:
      return JSON.stringify(d).slice(0, 160);
  }
}
