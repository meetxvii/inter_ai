import { GoogleGenAI, type Content, type GenerateContentResponse } from "@google/genai";
import { DEMO_TOOLS, runDemoTool } from "./demoTools";
import type { AgentTrace, ToolCall, TraceEvent } from "./trace";

/** The slice of @google/genai the live run uses (tests pass a fake). */
export interface GenerateLike {
  models: { generateContent: GoogleGenAI["models"]["generateContent"] };
}

export interface LiveRunInput {
  prompt: string;
  /** Tools the learner left switched on, with optional description overrides. Unknown names are dropped. */
  tools: { name: string; description?: string }[];
  maxTurns: number;
}

export const LIVE_LIMITS = { prompt: 500, description: 300, maxTurns: 6 } as const;

const SYSTEM = "You are a concise assistant. Use the provided tools when they help; never guess facts a tool can provide. Answer in one or two sentences.";

/** Validate untrusted input from the browser. Returns an error string or the cleaned input. */
export function parseLiveInput(raw: unknown): LiveRunInput | string {
  if (typeof raw !== "object" || raw === null) return "Bad request.";
  const b = raw as Record<string, unknown>;
  if (typeof b.prompt !== "string" || !b.prompt.trim()) return "Type a prompt first.";
  const allowed = new Set(DEMO_TOOLS.map((t) => t.name));
  const tools = (Array.isArray(b.tools) ? b.tools : [])
    .filter((t): t is { name: string; description?: unknown } => typeof t === "object" && t !== null && typeof (t as { name?: unknown }).name === "string" && allowed.has((t as { name: string }).name))
    .map((t) => ({ name: t.name, description: typeof t.description === "string" ? t.description.slice(0, LIVE_LIMITS.description) : undefined }));
  const turns = Number(b.maxTurns);
  return {
    prompt: b.prompt.trim().slice(0, LIVE_LIMITS.prompt),
    tools,
    maxTurns: Number.isFinite(turns) ? Math.min(LIVE_LIMITS.maxTurns, Math.max(1, Math.floor(turns))) : 4,
  };
}

export async function runLive(input: LiveRunInput, opts: { apiKey: string; model: string; client?: GenerateLike; signal?: AbortSignal }): Promise<AgentTrace> {
  const ai = opts.client ?? new GoogleGenAI({ apiKey: opts.apiKey });
  const specs = new Map(DEMO_TOOLS.map((t) => [t.name, t]));
  const enabled = input.tools.map((t) => ({ ...specs.get(t.name)!, description: t.description?.trim() || specs.get(t.name)!.description }));
  const functionDeclarations = enabled.map((t) => ({
    name: t.name,
    description: t.description,
    parametersJsonSchema: t.parameters,
  }));

  const events: TraceEvent[] = [{ type: "user", text: input.prompt }];
  const contents: Content[] = [{ role: "user", parts: [{ text: input.prompt }] }];
  let finished = false;

  for (let turn = 0; turn < input.maxTurns; turn++) {
    const started = Date.now();
    const res: GenerateContentResponse = await ai.models.generateContent({
      model: opts.model,
      contents,
      config: { systemInstruction: SYSTEM, tools: functionDeclarations.length ? [{ functionDeclarations }] : undefined, abortSignal: opts.signal },
    });
    const latencyMs = Date.now() - started;
    const calls: ToolCall[] = (res.functionCalls ?? []).map((c, i) => ({ id: c.id ?? `call-${turn}-${i}`, name: c.name ?? "", args: (c.args ?? {}) as Record<string, unknown> }));
    events.push({
      type: "llm_call",
      model: opts.model,
      inputTokens: res.usageMetadata?.promptTokenCount ?? 0,
      outputTokens: res.usageMetadata?.candidatesTokenCount ?? 0,
      latencyMs,
      text: calls.length ? undefined : res.text,
      calls: calls.length ? calls : undefined,
    });
    const modelContent = res.candidates?.[0]?.content;
    if (modelContent) contents.push(modelContent);

    if (!calls.length) {
      events.push({ type: "final", text: res.text ?? "" });
      finished = true;
      break;
    }
    const responseParts = calls.map((c) => {
      const t0 = Date.now();
      // A tool the learner switched off is "missing": the model asked for something it was not offered.
      const result = enabled.some((t) => t.name === c.name) ? runDemoTool(c.name, c.args) : { ok: false, output: `Unknown tool '${c.name}'.` };
      events.push({ type: "tool_result", callId: c.id, name: c.name, ok: result.ok, output: result.output, latencyMs: Date.now() - t0 });
      return { functionResponse: { id: c.id, name: c.name, response: result.ok ? { output: result.output } : { error: result.output } } };
    });
    contents.push({ role: "user", parts: responseParts });
  }
  if (!finished) events.push({ type: "final", text: `(stopped after ${input.maxTurns} turns without a final answer)` });

  return {
    title: "Live run (Gemini)",
    note: `Recorded just now with ${opts.model}. Tools offered: ${enabled.map((t) => t.name).join(", ") || "none"}.`,
    tools: Object.fromEntries(enabled.map((t) => [t.name, t.description])),
    events,
  };
}
