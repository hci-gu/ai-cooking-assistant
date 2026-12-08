import { useEffect, useReducer } from "react";
import type {
  AssistantEvent,
  CoachConfig,
  DetectionsData,
  FeedbackData,
  HelloData,
  PerceptionConfig,
  ProgressData,
  ReasoningConfig,
  ReasoningResult,
  Recipe,
  SceneData,
  SessionData,
  Status,
} from "../types";

const MAX_EVENTS = 300;
const MAX_TIMINGS = 60;
const MAX_FEEDBACK = 30;

export interface SpokenFeedback extends FeedbackData {
  id: number; // event id: new ones get spoken
  ts: number;
}

export interface Timing {
  frame_id: number;
  inference_ms: number;
  latency_ms: number;
}

export interface AssistantState {
  connected: boolean; // WebSocket to the assistant
  status: Status | null;
  recipe: Recipe | null;
  progress: ProgressData | null;
  perceptionConfig: PerceptionConfig | null; // null = perception disabled on the server
  detections: DetectionsData | null;
  timings: Timing[]; // oldest first, for the perf chart
  reasoningConfig: ReasoningConfig | null; // null = reasoning disabled on the server
  reasoning: ReasoningResult | null; // latest answer
  scene: SceneData | null;
  session: SessionData | null; // null = no coach (reasoning disabled)
  coachConfig: CoachConfig | null;
  feedback: SpokenFeedback[]; // newest first
  events: AssistantEvent[]; // newest first, excludes high-frequency types
}

type Action =
  | { kind: "open" }
  | { kind: "close" }
  | { kind: "event"; event: AssistantEvent };

const initial: AssistantState = {
  connected: false,
  status: null,
  recipe: null,
  progress: null,
  perceptionConfig: null,
  detections: null,
  timings: [],
  reasoningConfig: null,
  reasoning: null,
  scene: null,
  session: null,
  coachConfig: null,
  feedback: [],
  events: [],
};

function progressFrom(r: ReasoningResult | null): ProgressData | null {
  if (!r) return null;
  return {
    current_step: r.current_step,
    completed: r.completed_steps,
    confidence: r.confidence,
    reasoning: r.observation,
  };
}

function applyEvent(state: AssistantState, e: AssistantEvent): AssistantState {
  switch (e.type) {
    case "hello": {
      const d = e.data as unknown as HelloData;
      return {
        ...state,
        recipe: d.recipe,
        status: d.status,
        perceptionConfig: d.perception?.config ?? null,
        detections: d.perception?.latest ?? null,
        timings: [],
        reasoningConfig: d.reasoning?.config ?? null,
        reasoning: d.reasoning?.latest ?? null,
        scene: d.reasoning?.scene ?? null,
        progress: progressFrom(d.reasoning?.latest ?? null),
        session: d.session ?? null,
        coachConfig: d.coach?.config ?? null,
        // History feedback is shown but has id ≤ 0 relative to "now": never re-spoken.
        feedback: d.history
          .filter((h) => h.type === "feedback")
          .reverse()
          .slice(0, MAX_FEEDBACK)
          .map((h) => ({ ...(h.data as unknown as FeedbackData), id: -h.id, ts: h.ts })),
        events: [...d.history].reverse().slice(0, MAX_EVENTS),
      };
    }
    case "status":
      return { ...state, status: e.data as unknown as Status };
    case "detections": {
      const d = e.data as unknown as DetectionsData;
      const timing = { frame_id: d.frame_id, inference_ms: d.inference_ms, latency_ms: d.latency_ms };
      return {
        ...state,
        detections: d,
        timings: [...state.timings, timing].slice(-MAX_TIMINGS),
      };
    }
    case "scene":
      return { ...state, scene: e.data as unknown as SceneData };
    case "reasoning": {
      const r = e.data as unknown as ReasoningResult;
      return { ...state, reasoning: r, progress: progressFrom(r) };
    }
    case "reasoning.config":
      return { ...state, reasoningConfig: e.data as unknown as ReasoningConfig };
    case "perception.config":
      return { ...state, perceptionConfig: e.data as unknown as PerceptionConfig };
    case "recipe.loaded":
      return { ...state, recipe: (e.data as { recipe: Recipe }).recipe, events: log(state, e) };
    case "coach.config":
      return { ...state, coachConfig: e.data as unknown as CoachConfig };
    case "session":
      return { ...state, session: e.data as unknown as SessionData };
    case "feedback": {
      const f = { ...(e.data as unknown as FeedbackData), id: e.id, ts: e.ts };
      return {
        ...state,
        feedback: [f, ...state.feedback].slice(0, MAX_FEEDBACK),
        events: log(state, e),
      };
    }
    case "recipe.progress":
      return { ...state, progress: e.data as unknown as ProgressData, events: log(state, e) };
    default:
      return { ...state, events: log(state, e) };
  }
}

function log(state: AssistantState, e: AssistantEvent) {
  return [e, ...state.events].slice(0, MAX_EVENTS);
}

function reducer(state: AssistantState, action: Action): AssistantState {
  switch (action.kind) {
    case "open":
      return { ...state, connected: true };
    case "close":
      return { ...state, connected: false };
    case "event":
      return applyEvent(state, action.event);
  }
}

/** Connects to the assistant's /ws event stream, reconnecting with backoff. */
export function useAssistant(): AssistantState {
  const [state, dispatch] = useReducer(reducer, initial);

  useEffect(() => {
    let ws: WebSocket | null = null;
    let retry: ReturnType<typeof setTimeout> | undefined;
    let backoff = 500;
    let disposed = false;

    const connect = () => {
      const proto = location.protocol === "https:" ? "wss" : "ws";
      ws = new WebSocket(`${proto}://${location.host}/ws`);
      ws.onopen = () => {
        backoff = 500;
        dispatch({ kind: "open" });
      };
      ws.onmessage = (msg) => {
        dispatch({ kind: "event", event: JSON.parse(msg.data) });
      };
      ws.onclose = () => {
        dispatch({ kind: "close" });
        if (!disposed) {
          retry = setTimeout(connect, backoff);
          backoff = Math.min(backoff * 2, 5000);
        }
      };
    };
    connect();

    return () => {
      disposed = true;
      clearTimeout(retry);
      ws?.close();
    };
  }, []);

  return state;
}
