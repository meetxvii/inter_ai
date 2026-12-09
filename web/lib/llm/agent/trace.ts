/**
 * Agent traces: a recorded run of an LLM agent (model turns, tool calls, memory
 * operations, hand-offs). Python scripts in python/inter_ai/traces/ run the real
 * agent against Gemini and write `trace.json` into a module folder; the browser
 * replays it step by step, so playgrounds work without an API key.
 */

export interface ToolCall {
  id: string;
  name: string;
  args: Record<string, unknown>;
}

export type TraceEvent =
  | { type: "user"; text: string }
  | {
      type: "llm_call";
      model: string;
      inputTokens: number;
      outputTokens: number;
      latencyMs: number;
      /** Text the model produced this turn (may be empty when it only calls tools). */
      text?: string;
      /** Tool calls requested this turn; more than one means parallel calls. */
      calls?: ToolCall[];
    }
  | { type: "tool_result"; callId: string; name: string; ok: boolean; output: string; latencyMs: number }
  | { type: "memory_op"; op: "ADD" | "UPDATE" | "DELETE" | "NOOP"; key: string; value?: string }
  | { type: "handoff"; from: string; to: string; reason: string }
  | { type: "final"; text: string };

export interface AgentTrace {
  /** Human title, e.g. "Happy path: one tool call". */
  title: string;
  /** What the trace shows; surfaced to the learner and the tutor. */
  note: string;
  /** Tool schemas the agent had (name → description). */
  tools: Record<string, string>;
  events: TraceEvent[];
}

/** One message in the reconstructed context window. */
export interface ContextMessage {
  role: "user" | "assistant" | "tool";
  label: string;
  text: string;
  /** Rough size, for the budget bar. */
  tokens: number;
}

/** ~4 characters per token. Good enough for a budget bar; real counts come from the trace. */
export function estimateTokens(text: string): number {
  return Math.max(1, Math.ceil(text.length / 4));
}

export function isAgentTrace(value: unknown): value is AgentTrace {
  if (!value || typeof value !== "object") return false;
  const v = value as Partial<AgentTrace>;
  return (
    typeof v.title === "string" &&
    typeof v.note === "string" &&
    !!v.tools &&
    typeof v.tools === "object" &&
    Array.isArray(v.events) &&
    v.events.every((e) => !!e && typeof (e as { type?: unknown }).type === "string")
  );
}
