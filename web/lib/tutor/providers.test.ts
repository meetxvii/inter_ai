import { describe, expect, it, vi } from "vitest";
import {
  DEFAULT_MODELS,
  OPENROUTER_URL,
  TutorConfigError,
  TutorProviderError,
  geminiParams,
  openRouterBody,
  resolveTutorConfig,
  sseData,
  streamTutorReply,
  type GeminiLike,
  type TutorRequest,
} from "./providers";

const req: TutorRequest = {
  system: "SYSTEM",
  history: [
    { role: "user", text: "first q" },
    { role: "assistant", text: "first a" },
  ],
  question: "why?",
  snapshot: "## Playground\nk [slider = 3]",
  images: [{ label: "Screenshot", mediaType: "image/jpeg", data: "QUJD" }],
};

async function collect(it: AsyncIterable<string>) {
  const out: string[] = [];
  for await (const s of it) out.push(s);
  return out;
}

function streamOf(...chunks: string[]) {
  const enc = new TextEncoder();
  return new ReadableStream<Uint8Array>({
    start(c) {
      for (const ch of chunks) c.enqueue(enc.encode(ch));
      c.close();
    },
  });
}

describe("resolveTutorConfig", () => {
  it("errors helpfully with no key", () => {
    expect(() => resolveTutorConfig({})).toThrow(TutorConfigError);
    expect(() => resolveTutorConfig({})).toThrow(/GEMINI_API_KEY or OPENROUTER_API_KEY/);
  });
  it("prefers Gemini when both keys are set, unless told otherwise", () => {
    expect(resolveTutorConfig({ GEMINI_API_KEY: "g", OPENROUTER_API_KEY: "o" })).toEqual({ provider: "gemini", model: DEFAULT_MODELS.gemini, apiKey: "g" });
    expect(resolveTutorConfig({ GEMINI_API_KEY: "g", OPENROUTER_API_KEY: "o", INTER_AI_TUTOR_PROVIDER: "openrouter" }).provider).toBe("openrouter");
  });
  it("uses the model override", () => {
    expect(resolveTutorConfig({ OPENROUTER_API_KEY: "o", INTER_AI_TUTOR_MODEL: "x/y" })).toEqual({ provider: "openrouter", model: "x/y", apiKey: "o" });
  });
  it("rejects a provider without its key, and unknown providers", () => {
    expect(() => resolveTutorConfig({ OPENROUTER_API_KEY: "o", INTER_AI_TUTOR_PROVIDER: "gemini" })).toThrow(/GEMINI_API_KEY is not set/);
    expect(() => resolveTutorConfig({ GEMINI_API_KEY: "g", INTER_AI_TUTOR_PROVIDER: "openai" })).toThrow(/must be "gemini" or "openrouter"/);
  });
});

describe("OpenRouter", () => {
  it("builds an OpenAI-style body: system, text history, snapshot + question + data-URL images", () => {
    const body = openRouterBody(req, "google/x");
    expect(body.model).toBe("google/x");
    expect(body.stream).toBe(true);
    expect(body.messages[0]).toEqual({ role: "system", content: "SYSTEM" });
    expect(body.messages[1]).toEqual({ role: "user", content: "first q" });
    expect(body.messages[2]).toEqual({ role: "assistant", content: "first a" });
    const last = body.messages[3];
    expect(last.role).toBe("user");
    const parts = last.content as { type: string; text?: string; image_url?: { url: string } }[];
    expect(parts[0].text).toContain("<live_snapshot>");
    expect(parts[0].text).toContain("k [slider = 3]");
    expect(parts[0].text).toMatch(/why\?$/);
    expect(parts[1]).toEqual({ type: "image_url", image_url: { url: "data:image/jpeg;base64,QUJD" } });
  });

  it("streams delta text from SSE, skipping comments, split across chunks", async () => {
    const sse = ': OPENROUTER PROCESSING\n\ndata: {"choices":[{"delta":{"content":"Hel"}}]}\n\nda' + 'ta: {"choices":[{"delta":{"content":"lo"}}]}\n\ndata: [DONE]\n\n';
    const fetchMock = vi.fn(async () => new Response(streamOf(sse.slice(0, 40), sse.slice(40)), { status: 200 }));
    const out = await collect(streamTutorReply(req, { provider: "openrouter", model: "m", apiKey: "k" }, { fetch: fetchMock as unknown as typeof fetch }));
    expect(out.join("")).toBe("Hello");
    const [url, init] = fetchMock.mock.calls[0] as unknown as [string, RequestInit];
    expect(url).toBe(OPENROUTER_URL);
    expect((init.headers as Record<string, string>).Authorization).toBe("Bearer k");
  });

  it("surfaces HTTP and in-stream errors", async () => {
    const bad = vi.fn(async () => new Response(JSON.stringify({ error: { message: "No credits" } }), { status: 402 }));
    await expect(collect(streamTutorReply(req, { provider: "openrouter", model: "m", apiKey: "k" }, { fetch: bad as unknown as typeof fetch }))).rejects.toThrow(
      TutorProviderError,
    );
    const mid = vi.fn(async () => new Response(streamOf('data: {"error":{"message":"overloaded"}}\n\n'), { status: 200 }));
    await expect(collect(streamTutorReply(req, { provider: "openrouter", model: "m", apiKey: "k" }, { fetch: mid as unknown as typeof fetch }))).rejects.toThrow(/overloaded/);
  });

  it("sseData joins multi-line data and flushes the last event", async () => {
    expect(await collect(sseData(streamOf("data: a\ndata: b\n\ndata: c")))).toEqual(["a\nb", "c"]);
  });
});

describe("Gemini", () => {
  it("maps roles and attaches images as inlineData", () => {
    const p = geminiParams(req, "gemini-x");
    expect(p.model).toBe("gemini-x");
    expect(p.config.systemInstruction).toBe("SYSTEM");
    expect(p.contents.map((c) => c.role)).toEqual(["user", "model", "user"]);
    const parts = p.contents[2].parts!;
    expect(parts[0].text).toContain("<live_snapshot>");
    expect(parts[1]).toEqual({ inlineData: { mimeType: "image/jpeg", data: "QUJD" } });
  });

  it("streams chunk text", async () => {
    const fake: GeminiLike = {
      models: {
        generateContentStream: (async () =>
          (async function* () {
            yield { text: "a" };
            yield { text: undefined };
            yield { text: "b" };
          })()) as unknown as GeminiLike["models"]["generateContentStream"],
      },
    };
    expect((await collect(streamTutorReply(req, { provider: "gemini", model: "m", apiKey: "k" }, { gemini: fake }))).join("")).toBe("ab");
  });
});
