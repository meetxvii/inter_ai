import { runLive, parseLiveInput } from "@/lib/llm/agent/liveRun";
import { DEFAULT_MODELS } from "@/lib/tutor/providers";

/**
 * Live agent demo. POST { prompt, tools: [{name, description?}], maxTurns } → AgentTrace JSON.
 * Runs the whole loop server-side against Gemini with the allowlisted demo tools only
 * (lib/llm/agent/demoTools.ts: no network, no filesystem, no eval). The browser replays the
 * returned trace with the normal stepper. Gemini only; the key lives in web/.env.local.
 */
export async function POST(request: Request) {
  let raw: unknown;
  try {
    raw = await request.json();
  } catch {
    return Response.json({ error: "Bad request." }, { status: 400 });
  }
  const input = parseLiveInput(raw);
  if (typeof input === "string") return Response.json({ error: input }, { status: 400 });

  const apiKey = process.env.GEMINI_API_KEY?.trim();
  if (!apiKey) return Response.json({ error: "Live mode needs GEMINI_API_KEY in web/.env.local (restart the dev server after adding it)." }, { status: 503 });
  const model = process.env.INTER_AI_TUTOR_MODEL?.trim() || DEFAULT_MODELS.gemini;

  try {
    const trace = await runLive(input, { apiKey, model, signal: request.signal });
    return Response.json(trace, { headers: { "Cache-Control": "no-store" } });
  } catch (err) {
    if (request.signal.aborted) return new Response(null, { status: 499 });
    const message = `Gemini: ${err instanceof Error ? err.message : String(err)}`;
    console.error("[llm]", message);
    return Response.json({ error: message }, { status: 502 });
  }
}
