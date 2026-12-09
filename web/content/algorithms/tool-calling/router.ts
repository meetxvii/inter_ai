import { DEMO_TOOLS } from "@/lib/llm/agent/demoTools";
import { estimateTokens } from "@/lib/llm/agent/trace";

/**
 * A deliberately dumb, deterministic "model" for the loss lab: it picks the tool whose
 * description shares the most words with the request (after dropping filler words and a
 * trailing "s"). It is NOT how an LLM works. It isolates one thing a real model also
 * depends on: whether the words in the description cover the way users ask.
 */

export type ToolName = "get_weather" | "get_time" | "calculate";
export type Expected = ToolName | "none";
export type StyleId = "vague" | "terse" | "precise" | "examples";

export const REQUESTS: { text: string; expected: Expected }[] = [
  { text: "What's the weather in Paris?", expected: "get_weather" },
  { text: "Is it raining in Tokyo today?", expected: "get_weather" },
  { text: "How hot is it in Cairo?", expected: "get_weather" },
  { text: "What temperature is it in Lima?", expected: "get_weather" },
  { text: "What time is it in Lima?", expected: "get_time" },
  { text: "What is the local hour in Tokyo?", expected: "get_time" },
  { text: "Is it morning yet in Paris?", expected: "get_time" },
  { text: "Calculate (24 + 33) / 2", expected: "calculate" },
  { text: "What is 18 plus 24?", expected: "calculate" },
  { text: "Average of 24 and 33?", expected: "calculate" },
  { text: "Tell me a joke.", expected: "none" },
  { text: "Who wrote Hamlet?", expected: "none" },
];

const BASE: Record<ToolName, string> = Object.fromEntries(DEMO_TOOLS.map((t) => [t.name, t.description])) as Record<ToolName, string>;

export const STYLES: { id: StyleId; label: string; descriptions: Record<ToolName, string> }[] = [
  { id: "vague", label: "Vague (\"Looks things up\")", descriptions: { get_weather: "Looks things up.", get_time: "Looks things up.", calculate: "Looks things up." } },
  { id: "terse", label: "Terse (one word)", descriptions: { get_weather: "Weather.", get_time: "Time.", calculate: "Maths." } },
  { id: "precise", label: "Precise (the real descriptions)", descriptions: BASE },
  {
    id: "examples",
    label: "Precise + example phrasings",
    descriptions: {
      get_weather: `${BASE.get_weather} Covers rain, heat, cold and temperature.`,
      get_time: `${BASE.get_time} Covers the hour and the clock.`,
      calculate: `${BASE.calculate} Covers sums, totals and averages.`,
    },
  },
];

const FILLER = new Set(["the", "a", "an", "is", "it", "in", "of", "for", "to", "what", "whats", "how", "and", "or", "use", "e", "g", "are", "on", "at", "current", "supported", "cities", "city", "who", "me", "tell", "paris", "tokyo", "cairo", "lima"]);

function stem(w: string): string {
  if (w.length > 5 && w.endsWith("ing")) return w.slice(0, -3);
  return w.length > 3 && w.endsWith("s") ? w.slice(0, -1) : w;
}

export function words(text: string): Set<string> {
  const out = new Set<string>();
  for (const w of text.toLowerCase().replace(/[^a-z0-9]+/g, " ").split(" ")) {
    if (!w || FILLER.has(w) || /^\d+$/.test(w)) continue;
    out.add(stem(w));
  }
  return out;
}

/** Name tokens count as part of the description (a model sees the tool name too). */
export function route(request: string, descriptions: Record<ToolName, string>): { tool: Expected; score: number; tie: boolean } {
  const req = words(request);
  const scored = (Object.keys(descriptions) as ToolName[]).map((name) => {
    const d = words(`${name.replace(/_/g, " ")} ${descriptions[name]}`);
    let score = 0;
    for (const w of req) if (d.has(w)) score++;
    return { name, score };
  });
  const top = Math.max(...scored.map((s) => s.score));
  if (top === 0) return { tool: "none", score: 0, tie: false };
  const best = scored.filter((s) => s.score === top);
  return { tool: best[0].name, score: top, tie: best.length > 1 };
}

export interface StyleScore {
  accuracy: number;
  wrongTool: number;
  missedCall: number;
  falseCall: number;
  schemaTokens: number;
}

export function scoreStyle(descriptions: Record<ToolName, string>): StyleScore {
  let right = 0;
  let wrong = 0;
  let missed = 0;
  let falseCall = 0;
  for (const r of REQUESTS) {
    const got = route(r.text, descriptions).tool;
    if (got === r.expected) right++;
    else if (got === "none") missed++;
    else if (r.expected === "none") falseCall++;
    else wrong++;
  }
  const n = REQUESTS.length;
  return {
    accuracy: right / n,
    wrongTool: wrong / n,
    missedCall: missed / n,
    falseCall: falseCall / n,
    schemaTokens: Object.values(descriptions).reduce((t, d) => t + estimateTokens(d), 0),
  };
}
