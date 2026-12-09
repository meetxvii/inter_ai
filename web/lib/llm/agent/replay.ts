import type { StepAlgorithm } from "@/lib/engine/types";
import { estimateTokens, type AgentTrace, type ContextMessage, type TraceEvent } from "./trace";

/** Replay state: a cursor into the trace plus everything derived from the events seen so far. */
export interface ReplayState {
  /** Number of events applied. */
  cursor: number;
  messages: ContextMessage[];
  /** Tool calls issued but not answered yet. */
  pending: string[];
  llmCalls: number;
  toolCalls: number;
  inputTokens: number;
  outputTokens: number;
  elapsedMs: number;
  done: boolean;
}

function apply(state: ReplayState, event: TraceEvent): ReplayState {
  const next: ReplayState = { ...state, messages: [...state.messages], pending: [...state.pending] };
  switch (event.type) {
    case "user":
      next.messages.push({ role: "user", label: "user", text: event.text, tokens: estimateTokens(event.text) });
      break;
    case "llm_call": {
      next.llmCalls += 1;
      next.inputTokens += event.inputTokens;
      next.outputTokens += event.outputTokens;
      next.elapsedMs += event.latencyMs;
      const calls = event.calls ?? [];
      const text = [event.text ?? "", ...calls.map((c) => `${c.name}(${JSON.stringify(c.args)})`)].filter(Boolean).join("\n");
      next.messages.push({ role: "assistant", label: calls.length ? "model → tool call" : "model", text, tokens: event.outputTokens });
      for (const c of calls) next.pending.push(c.id);
      break;
    }
    case "tool_result":
      next.toolCalls += 1;
      next.elapsedMs += event.latencyMs;
      next.pending = next.pending.filter((id) => id !== event.callId);
      next.messages.push({
        role: "tool",
        label: `${event.name} ${event.ok ? "✓" : "✗"}`,
        text: event.output,
        tokens: estimateTokens(event.output),
      });
      break;
    case "final":
      next.messages.push({ role: "assistant", label: "final answer", text: event.text, tokens: estimateTokens(event.text) });
      break;
    default:
      break; // memory_op / handoff are shown by their own views
  }
  next.cursor = state.cursor + 1;
  return next;
}

function initial(): ReplayState {
  return { cursor: 0, messages: [], pending: [], llmCalls: 0, toolCalls: 0, inputTokens: 0, outputTokens: 0, elapsedMs: 0, done: false };
}

/** Wrap a recorded trace as a StepAlgorithm so useStepper's play / step / scrub work unchanged. `step` is pure. */
export function replayFor(trace: AgentTrace): StepAlgorithm<unknown, ReplayState> {
  return {
    init: initial,
    step: (state) => {
      if (state.cursor >= trace.events.length) return { ...state, done: true };
      const next = apply(state, trace.events[state.cursor]);
      return { ...next, done: next.cursor >= trace.events.length };
    },
    isDone: (state) => state.done,
  };
}
