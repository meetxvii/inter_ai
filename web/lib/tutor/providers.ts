import { GoogleGenAI, type Content, type Part } from "@google/genai";

/**
 * The tutor's model backends. Two providers, picked by env (web/.env.local, never committed):
 *
 *   GEMINI_API_KEY      Google AI Studio key → Gemini API (@google/genai)
 *   OPENROUTER_API_KEY  OpenRouter key → OpenAI-style chat completions (plain fetch + SSE)
 *   INTER_AI_TUTOR_PROVIDER  "gemini" | "openrouter" (default: whichever key is set, Gemini first)
 *   INTER_AI_TUTOR_MODEL     model id for that provider (defaults below)
 *
 * Both take the same request and yield the answer as text chunks.
 */

export type ProviderName = "gemini" | "openrouter";

export const DEFAULT_MODELS: Record<ProviderName, string> = {
  gemini: "gemini-3.8-flash",
  openrouter: "google/gemini-3.8-flash",
};

export interface TutorConfig {
  provider: ProviderName;
  model: string;
  apiKey: string;
}

export interface TutorTurn {
  role: "user" | "assistant";
  text: string;
}

export interface TutorImage {
  /** What the image shows, e.g. "Screenshot: Playground" or "Video frame: Lloyd's algorithm @ 0:41". */
  label: string;
  mediaType: "image/jpeg" | "image/png";
  /** Base64, no data: prefix. */
  data: string;
}

export interface TutorRequest {
  system: string;
  /** Earlier turns, text only, oldest first. */
  history: TutorTurn[];
  question: string;
  /** Live page snapshot (text) that goes with this question. */
  snapshot: string;
  /** Images that go with this question only. */
  images: TutorImage[];
  signal?: AbortSignal;
}

/** Misconfiguration the learner can fix (missing key, unknown provider). Shown verbatim in the drawer. */
export class TutorConfigError extends Error {}

/** The provider answered with an error. */
export class TutorProviderError extends Error {
  constructor(
    message: string,
    readonly status?: number,
  ) {
    super(message);
  }
}

export function resolveTutorConfig(env: Record<string, string | undefined> = process.env): TutorConfig {
  const keys: Record<ProviderName, string | undefined> = {
    gemini: env.GEMINI_API_KEY?.trim() || undefined,
    openrouter: env.OPENROUTER_API_KEY?.trim() || undefined,
  };
  const wanted = env.INTER_AI_TUTOR_PROVIDER?.trim().toLowerCase();
  if (wanted && wanted !== "gemini" && wanted !== "openrouter") {
    throw new TutorConfigError(`INTER_AI_TUTOR_PROVIDER must be "gemini" or "openrouter" (got "${wanted}").`);
  }
  const provider: ProviderName | undefined = (wanted as ProviderName | undefined) ?? (keys.gemini ? "gemini" : keys.openrouter ? "openrouter" : undefined);
  if (!provider) {
    throw new TutorConfigError("The tutor has no API key. Add GEMINI_API_KEY or OPENROUTER_API_KEY to web/.env.local and restart the dev server.");
  }
  const apiKey = keys[provider];
  if (!apiKey) {
    throw new TutorConfigError(`INTER_AI_TUTOR_PROVIDER is "${provider}" but ${provider === "gemini" ? "GEMINI_API_KEY" : "OPENROUTER_API_KEY"} is not set in web/.env.local.`);
  }
  return { provider, model: env.INTER_AI_TUTOR_MODEL?.trim() || DEFAULT_MODELS[provider], apiKey };
}

/** The newest user message: what the learner sees right now, then the question. */
export function composeQuestion(snapshot: string, question: string, images: TutorImage[]): string {
  const imageNote = images.length > 0 ? `\nAttached images, in order: ${images.map((i) => i.label).join("; ")}.` : "";
  return `<live_snapshot>\n${snapshot.trim() || "(nothing captured)"}${imageNote}\n</live_snapshot>\n\n${question.trim()}`;
}

export function streamTutorReply(req: TutorRequest, config: TutorConfig, deps: { fetch?: typeof fetch; gemini?: GeminiLike } = {}): AsyncIterable<string> {
  return config.provider === "gemini" ? streamGemini(req, config, deps.gemini) : streamOpenRouter(req, config, deps.fetch ?? fetch);
}

/* ------------------------------------------------------------------ OpenRouter */

export const OPENROUTER_URL = "https://openrouter.ai/api/v1/chat/completions";

type OpenAIPart = { type: "text"; text: string } | { type: "image_url"; image_url: { url: string } };
type OpenAIMessage = { role: "system" | "user" | "assistant"; content: string | OpenAIPart[] };

export function openRouterBody(req: TutorRequest, model: string) {
  const messages: OpenAIMessage[] = [
    { role: "system", content: req.system },
    ...req.history.map((t) => ({ role: t.role, content: t.text })),
    {
      role: "user",
      content: [
        { type: "text", text: composeQuestion(req.snapshot, req.question, req.images) },
        ...req.images.map((img): OpenAIPart => ({ type: "image_url", image_url: { url: `data:${img.mediaType};base64,${img.data}` } })),
      ],
    },
  ];
  return { model, messages, stream: true };
}

async function* streamOpenRouter(req: TutorRequest, config: TutorConfig, fetchImpl: typeof fetch): AsyncGenerator<string> {
  const res = await fetchImpl(OPENROUTER_URL, {
    method: "POST",
    headers: { Authorization: `Bearer ${config.apiKey}`, "Content-Type": "application/json" },
    body: JSON.stringify(openRouterBody(req, config.model)),
    signal: req.signal,
  });
  if (!res.ok || !res.body) {
    throw new TutorProviderError(`OpenRouter: ${await errorText(res)}`, res.status);
  }
  for await (const data of sseData(res.body)) {
    if (data === "[DONE]") return;
    let chunk: { error?: { message?: string }; choices?: { delta?: { content?: string | null } }[] };
    try {
      chunk = JSON.parse(data);
    } catch {
      continue;
    }
    if (chunk.error) throw new TutorProviderError(`OpenRouter: ${chunk.error.message ?? "stream error"}`);
    const text = chunk.choices?.[0]?.delta?.content;
    if (text) yield text;
  }
}

async function errorText(res: Response): Promise<string> {
  const raw = await res.text().catch(() => "");
  try {
    const j = JSON.parse(raw);
    return j?.error?.message ?? raw.slice(0, 300) ?? `HTTP ${res.status}`;
  } catch {
    return raw.slice(0, 300) || `HTTP ${res.status}`;
  }
}

/** Yields the `data:` payload of each server-sent event (comment lines are skipped). */
export async function* sseData(body: ReadableStream<Uint8Array>): AsyncGenerator<string> {
  const reader = body.getReader();
  const decoder = new TextDecoder();
  let buf = "";
  let data: string[] = [];
  try {
    while (true) {
      const { done, value } = await reader.read();
      buf += done ? decoder.decode() : decoder.decode(value, { stream: true });
      let nl: number;
      while ((nl = buf.indexOf("\n")) >= 0) {
        const line = buf.slice(0, nl).replace(/\r$/, "");
        buf = buf.slice(nl + 1);
        if (line === "") {
          if (data.length > 0) yield data.join("\n");
          data = [];
        } else if (line.startsWith("data:")) {
          data.push(line.slice(5).replace(/^ /, ""));
        }
      }
      if (done) {
        if (buf.startsWith("data:")) data.push(buf.slice(5).replace(/^ /, ""));
        if (data.length > 0) yield data.join("\n");
        return;
      }
    }
  } finally {
    reader.releaseLock();
  }
}

/* ------------------------------------------------------------------ Gemini */

/** The slice of the @google/genai client the tutor uses (lets tests pass a fake). */
export interface GeminiLike {
  models: { generateContentStream: GoogleGenAI["models"]["generateContentStream"] };
}

export function geminiParams(req: TutorRequest, model: string) {
  const contents: Content[] = [
    ...req.history.map((t): Content => ({ role: t.role === "assistant" ? "model" : "user", parts: [{ text: t.text }] })),
    {
      role: "user",
      parts: [
        { text: composeQuestion(req.snapshot, req.question, req.images) },
        ...req.images.map((img): Part => ({ inlineData: { mimeType: img.mediaType, data: img.data } })),
      ],
    },
  ];
  return { model, contents, config: { systemInstruction: req.system, abortSignal: req.signal } };
}

async function* streamGemini(req: TutorRequest, config: TutorConfig, client?: GeminiLike): AsyncGenerator<string> {
  const ai = client ?? new GoogleGenAI({ apiKey: config.apiKey });
  let stream;
  try {
    stream = await ai.models.generateContentStream(geminiParams(req, config.model));
  } catch (err) {
    throw new TutorProviderError(`Gemini: ${err instanceof Error ? err.message : String(err)}`, (err as { status?: number })?.status);
  }
  for await (const chunk of stream) {
    const text = chunk.text;
    if (text) yield text;
  }
}
