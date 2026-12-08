// Mirrors assistant/src/cooking_assistant/events.py and recipes.py. Keep in sync.

export interface AssistantEvent<T = Record<string, unknown>> {
  id: number;
  ts: number; // unix seconds
  type: string;
  data: T;
}

export interface SourceStatus {
  spec: string;
  connected: boolean;
  frames: number;
  fps: number;
  width: number | null;
  height: number | null;
  reconnects: number;
  last_error: string | null;
  last_frame_age: number | null;
}

export interface Status {
  source: SourceStatus;
  recipe: string | null;
  pipeline: { perception: PerceptionStats | null; reasoning: ReasoningStats | null };
}

export interface Ingredient {
  name: string;
  quantity: string | null;
  aliases: string[];
}

export interface Step {
  id: string;
  instruction: string;
  ingredients: string[];
  tools: string[];
  visual_cues: string[];
  duration_s: number | null;
  expected_s: number | null;
  done_when: string | null;
}

export interface Zone {
  id: string;
  name: string;
  detect: string[];
  description: string;
}

export interface Recipe {
  title: string;
  servings: number | null;
  ingredients: Ingredient[];
  tools: string[];
  zones: Zone[];
  steps: Step[];
}

export interface Detection {
  label: string;
  score: number;
  bbox: [number, number, number, number]; // x1, y1, x2, y2 in source pixels
  track_id: number | null;
  polygon: [number, number][] | null;
}

export interface DetectionsData {
  frame_id: number;
  frame_ts: number;
  width: number;
  height: number;
  perceiver: string;
  inference_ms: number;
  latency_ms: number; // frame capture → result ready
  objects: Detection[];
}

export interface PerceptionConfig {
  enabled: boolean;
  interval_s: number;
  confidence: number;
  vocabulary: string[];
}

export interface PerceptionStats {
  perceiver: string;
  state: "idle" | "loading" | "running" | "disabled" | "error";
  processed: number;
  errors: number;
  last_error: string | null;
  last_inference_ms: number | null;
  avg_inference_ms: number | null;
  load_ms: number | null;
  last_frame_id: number | null;
}

export interface PerceptionState {
  config: PerceptionConfig;
  stats: PerceptionStats;
  latest: DetectionsData | null;
}

export type Box = [number, number, number, number];

/** Which recipe items are in which zone (smoothed), from the `scene` event. */
export interface SceneData {
  ts: number;
  frame_id: number | null;
  zones: Record<string, Record<string, number>>; // zone id → item → count
  elsewhere: Record<string, number>;
  zone_boxes: Record<string, Box | null>;
  zone_polygons: Record<string, [number, number][] | null>;
  zone_sources: Record<string, string>; // "manual" | "marker" | detector label
  hands: number;
  other: Record<string, number>;
}

/** One reasoner answer, from the `reasoning` event. */
export interface ReasoningResult {
  current_step: string | null; // step id or "finished"
  completed_steps: string[];
  confidence: number;
  observation: string;
  feedback: string | null;
  reasoner: string;
  model: string | null;
  latency_ms: number;
  trigger: string;
  frame_id: number | null;
  image: boolean;
}

export interface ReasoningConfig {
  enabled: boolean;
  interval_s: number;
  min_interval_s: number;
  use_image: boolean;
}

export interface ReasoningStats {
  reasoner: string;
  model: string | null;
  state: "idle" | "waiting" | "thinking" | "disabled" | "error";
  assessments: number;
  errors: number;
  last_error: string | null;
  last_latency_ms: number | null;
}

export interface ReasoningState {
  config: ReasoningConfig;
  stats: ReasoningStats;
  latest: ReasoningResult | null;
  scene: SceneData;
  debug: Record<string, unknown>; // backend-specific: prompt/state, probabilities, checks
}

export interface ProgressData {
  current_step: string | null;
  completed: string[];
  confidence: number;
  reasoning?: string;
}

export interface PlanStep {
  id: string;
  status: "done" | "current" | "upcoming";
  completed_at?: number | null; // unix seconds
  expected_start?: number;
  expected_end?: number;
  expected_s?: number;
}

export interface SessionTimer {
  step_id: string;
  items: string[];
  zone: string;
  duration_s: number;
  ends_at: number;
}

/** The coach's cooking session (assistant/src/cooking_assistant/coach.py). */
export interface SessionData {
  state: "idle" | "cooking" | "finished";
  now: number;
  started_at: number | null;
  finished_at: number | null;
  current_step: string;
  baseline: number | null;
  expected_end: number | null;
  plan: PlanStep[];
  timers: SessionTimer[];
  deviations: { kind: "ahead" | "early" | "missing"; item: string; zone: string; count: number }[];
}

export interface FeedbackData {
  kind: "instruction" | "warning" | "reminder" | "timer" | "done" | "stopped" | "remark";
  message: string;
  step_id: string | null;
  speak?: boolean;
  source?: "llm" | "template";
  prepared?: boolean; // written ahead of time, said with no wait
  latency_ms?: number | null;
}

/** How the coach's lines are written (assistant/src/cooking_assistant/narrator.py). */
export interface CoachConfig {
  mode: "llm" | "templates";
  use_image: boolean;
  watch_s: number;
  idle_s: number;
  min_gap_s: number;
  timeout_s: number;
}

export interface CoachState {
  config: CoachConfig;
  stats: {
    mode: string;
    model: string | null;
    state: string;
    requests: number;
    fallbacks: number;
    last_error: string | null;
    last_latency_ms: number | null;
  };
  last_prompt: string | null;
}

export interface HelloData {
  recipe: Recipe | null;
  perception: PerceptionState | null;
  reasoning: ReasoningState | null;
  session: SessionData | null;
  coach: CoachState | null;
  status: Status;
  history: AssistantEvent[];
}
