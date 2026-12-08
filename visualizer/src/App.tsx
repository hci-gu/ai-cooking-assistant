import { useState } from "react";
import { CameraView } from "./components/CameraView";
import { CookingPanel } from "./components/CookingPanel";
import { DetectionsPanel } from "./components/DetectionsPanel";
import { EventLog } from "./components/EventLog";
import { PerceptionPanel } from "./components/PerceptionPanel";
import { ReasoningPanel } from "./components/ReasoningPanel";
import { RecipePanel } from "./components/RecipePanel";
import { StatusBar } from "./components/StatusBar";
import { useAssistant } from "./hooks/useAssistant";

export function App() {
  const state = useAssistant();
  const [hovered, setHovered] = useState<string | null>(null);
  const [hidden, setHidden] = useState<Set<string>>(new Set());
  const toggleLabel = (label: string) =>
    setHidden((prev) => {
      const next = new Set(prev);
      if (next.has(label)) next.delete(label);
      else next.add(label);
      return next;
    });
  // Only when step tracking runs (zones live in its scene tracker).
  const zones = state.reasoningConfig
    ? (state.recipe?.zones ?? []).map((z) => ({
        id: z.id,
        name: z.name,
        polygon: state.scene?.zone_polygons?.[z.id] ?? null,
        source: state.scene?.zone_sources?.[z.id],
      }))
    : [];

  return (
    <div className="app">
      <StatusBar connected={state.connected} status={state.status} />
      <main>
        <div className="left">
          <CameraView
            assistantConnected={state.connected}
            source={state.status?.source ?? null}
            detections={state.detections}
            hidden={hidden}
            hovered={hovered}
            onHover={setHovered}
            zones={zones}
          />
          <EventLog events={state.events} />
        </div>
        <div className="right">
          <CookingPanel
            recipe={state.recipe}
            session={state.session}
            coachConfig={state.coachConfig}
            feedback={state.feedback}
          />
          <ReasoningPanel
            recipe={state.recipe}
            config={state.reasoningConfig}
            stats={state.status?.pipeline.reasoning ?? null}
            result={state.reasoning}
            scene={state.scene}
          />
          <RecipePanel recipe={state.recipe} progress={state.progress} />
          <DetectionsPanel
            detections={state.detections}
            vocabulary={state.perceptionConfig?.vocabulary ?? []}
            hidden={hidden}
            onToggleLabel={toggleLabel}
            hovered={hovered}
            onHover={setHovered}
          />
          <PerceptionPanel
            config={state.perceptionConfig}
            stats={state.status?.pipeline.perception ?? null}
            timings={state.timings}
          />
        </div>
      </main>
    </div>
  );
}
