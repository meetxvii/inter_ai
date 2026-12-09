import { getModule } from "@/lib/content";
import { buildTutorContext } from "@/lib/tutor/context";
import { resolveTutorConfig, streamTutorReply, TutorConfigError, TutorProviderError, type TutorImage, type TutorTurn } from "@/lib/tutor/providers";

/**
 * AI tutor endpoint. POST { slug, question, history, snapshot, images } → NDJSON stream of
 * {type:"text", text} | {type:"error", message} | {type:"done"} lines.
 * The system prompt is the module's source (lib/tutor/context.ts); the live page state
 * comes from the drawer (components/tutor/snapshot.ts).
 */

const MAX_BODY = 6_000_000; // two JPEGs (base64) + text
const MAX_HISTORY = 20;
const MAX_IMAGES = 2;
const MAX_TEXT = 4_000;
const MAX_SNAPSHOT = 24_000;

interface Body {
  slug: string;
  question: string;
  history: TutorTurn[];
  snapshot: string;
  images: TutorImage[];
}

function parseBody(raw: unknown): Body | string {
  if (typeof raw !== "object" || raw === null) return "Bad request.";
  const b = raw as Record<string, unknown>;
  if (typeof b.slug !== "string" || !getModule(b.slug)) return "Unknown algorithm.";
  if (typeof b.question !== "string" || !b.question.trim()) return "Ask a question first.";
  const history = Array.isArray(b.history) ? b.history : [];
  const turns: TutorTurn[] = history
    .filter((t): t is TutorTurn => typeof t === "object" && t !== null && (t.role === "user" || t.role === "assistant") && typeof t.text === "string")
    .slice(-MAX_HISTORY)
    .map((t) => ({ role: t.role, text: t.text.slice(0, MAX_TEXT * 4) }));
  // Providers expect the conversation to start with the learner.
  while (turns.length > 0 && turns[0].role !== "user") turns.shift();
  const images = (Array.isArray(b.images) ? b.images : [])
    .filter(
      (i): i is TutorImage =>
        typeof i === "object" && i !== null && (i.mediaType === "image/jpeg" || i.mediaType === "image/png") && typeof i.data === "string" && typeof i.label === "string",
    )
    .slice(0, MAX_IMAGES)
    .map((i) => ({ label: i.label.slice(0, 200), mediaType: i.mediaType, data: i.data }));
  return {
    slug: b.slug,
    question: b.question.slice(0, MAX_TEXT),
    history: turns,
    snapshot: typeof b.snapshot === "string" ? b.snapshot.slice(0, MAX_SNAPSHOT) : "",
    images,
  };
}

const line = (o: object) => JSON.stringify(o) + "\n";

function safeClose(controller: ReadableStreamDefaultController) {
  try {
    controller.close();
  } catch {
    // already closed: the learner pressed Stop or left the page
  }
}

export async function POST(request: Request) {
  const len = Number(request.headers.get("content-length") ?? 0);
  if (len > MAX_BODY) return Response.json({ error: "Request too large." }, { status: 413 });

  let raw: unknown;
  try {
    raw = await request.json();
  } catch {
    return Response.json({ error: "Bad request." }, { status: 400 });
  }
  const body = parseBody(raw);
  if (typeof body === "string") return Response.json({ error: body }, { status: 400 });

  let config;
  try {
    config = resolveTutorConfig();
  } catch (err) {
    if (err instanceof TutorConfigError) return Response.json({ error: err.message }, { status: 503 });
    throw err;
  }

  const system = buildTutorContext(body.slug);
  const encoder = new TextEncoder();
  const stream = new ReadableStream<Uint8Array>({
    async start(controller) {
      try {
        for await (const text of streamTutorReply({ system, ...body, signal: request.signal }, config)) {
          controller.enqueue(encoder.encode(line({ type: "text", text })));
        }
        controller.enqueue(encoder.encode(line({ type: "done" })));
      } catch (err) {
        if (request.signal.aborted) return safeClose(controller);
        const message =
          err instanceof TutorProviderError || err instanceof TutorConfigError ? err.message : `Tutor error: ${err instanceof Error ? err.message : String(err)}`;
        console.error("[tutor]", message);
        controller.enqueue(encoder.encode(line({ type: "error", message })));
      }
      safeClose(controller);
    },
  });

  return new Response(stream, {
    headers: { "Content-Type": "application/x-ndjson; charset=utf-8", "Cache-Control": "no-store", "X-Tutor-Model": `${config.provider}:${config.model}` },
  });
}
