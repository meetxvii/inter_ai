import type { StepAlgorithm } from "@/lib/engine/types";
import { estimateTokens } from "@/lib/llm/agent/trace";
import { PERSON_SCHEMA, PROMPT_TEXT, SCENARIOS, runLoop, type LoopResult } from "@/lib/llm/structured";

export { PERSON_SCHEMA, PROMPT_TEXT, SCENARIOS };

export interface Params {
  scenario: string;
  retries: number;
  tolerant: boolean;
}

export const DEFAULTS: Params = { scenario: "type", retries: 2, tolerant: true };

export type Beat =
  | { kind: "prompt"; text: string }
  | { kind: "reply"; attempt: number; raw: string }
  | { kind: "check"; attempt: number; ok: boolean; repairs: string[]; detail: string; errors: string[] }
  | { kind: "feedback"; attempt: number; text: string }
  | { kind: "result"; ok: boolean; text: string };

/** The loop as a flat list of beats; one beat per step. Cumulative input tokens grow with every retry. */
export function beatsFor(p: Params): { beats: Beat[]; result: LoopResult } {
  const scenario = SCENARIOS.find((s) => s.id === p.scenario) ?? SCENARIOS[0];
  const result = runLoop({ schema: PERSON_SCHEMA, script: scenario.script, retries: p.retries, tolerant: p.tolerant });
  const beats: Beat[] = [{ kind: "prompt", text: PROMPT_TEXT }];
  result.attempts.forEach((a, i) => {
    beats.push({ kind: "reply", attempt: i + 1, raw: a.raw });
    beats.push({ kind: "check", attempt: i + 1, ok: !a.failure, repairs: a.repairs, detail: a.failure?.detail ?? "valid", errors: a.failure?.errors.map((e) => `${e.path}: ${e.message}`) ?? [] });
    if (a.feedbackMsg) beats.push({ kind: "feedback", attempt: i + 1, text: a.feedbackMsg });
  });
  beats.push({
    kind: "result",
    ok: result.ok,
    text: result.ok ? JSON.stringify(result.value) : `Gave up after ${result.attempts.length} attempt${result.attempts.length > 1 ? "s" : ""}: the caller gets an error, not bad data.`,
  });
  return { beats, result };
}

export interface State {
  cursor: number;
}

export function loopFor(p: Params): StepAlgorithm<unknown, State> {
  const total = beatsFor(p).beats.length;
  return {
    init: () => ({ cursor: 0 }),
    step: (s) => (s.cursor >= total ? s : { cursor: s.cursor + 1 }),
    isDone: (s) => s.cursor >= total,
  };
}

/** Tokens sent to the model so far: each reply request re-sends the prompt, every earlier reply and every feedback message. */
export function inputTokens(beats: Beat[], upTo: number): number {
  let history = 0;
  let total = 0;
  for (const b of beats.slice(0, upTo)) {
    if (b.kind === "prompt") history += estimateTokens(b.text);
    else if (b.kind === "reply") {
      total += history; // the request that produced this reply
      history += estimateTokens(b.raw);
    } else if (b.kind === "feedback") history += estimateTokens(b.text);
  }
  return total;
}
