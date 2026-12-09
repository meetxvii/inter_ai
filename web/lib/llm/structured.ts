import { feedback, validate, type Schema, type ValidationError } from "./jsonschema";

/** Strict parsing: the whole reply must be JSON. */
export function parseStrict(text: string): { ok: true; value: unknown } | { ok: false; error: string } {
  try {
    return { ok: true, value: JSON.parse(text) };
  } catch (err) {
    return { ok: false, error: err instanceof Error ? err.message : String(err) };
  }
}

/**
 * Tolerant parsing: strip a markdown code fence and any prose around the first top-level {...} before parsing.
 * Repairs the cosmetic failures only; it never invents or changes values.
 */
export function parseLoose(text: string): { ok: true; value: unknown; repairs: string[] } | { ok: false; error: string } {
  const repairs: string[] = [];
  let t = text.trim();
  const fence = /^```(?:json)?\s*([\s\S]*?)\s*```$/i.exec(t);
  if (fence) {
    t = fence[1];
    repairs.push("removed markdown code fence");
  }
  const start = t.indexOf("{");
  const end = t.lastIndexOf("}");
  if (start > 0 || (end >= 0 && end < t.length - 1)) {
    if (start >= 0 && end > start) {
      t = t.slice(start, end + 1);
      repairs.push("removed text around the JSON object");
    }
  }
  const r = parseStrict(t);
  return r.ok ? { ok: true, value: r.value, repairs } : { ok: false, error: r.error };
}

export interface Attempt {
  raw: string;
  /** Why this attempt failed, or null if it passed. */
  failure: { kind: "parse" | "schema"; detail: string; errors: ValidationError[] } | null;
  repairs: string[];
  /** The message sent back to the model before the next attempt (empty for the last attempt). */
  feedbackMsg: string;
}

export interface LoopOptions {
  schema: Schema;
  /** Scripted model outputs, one per attempt. The last one repeats if the loop outruns the script. */
  script: string[];
  /** Retries allowed after the first attempt. */
  retries: number;
  /** Repair fences and surrounding prose before parsing. */
  tolerant: boolean;
}

export interface LoopResult {
  attempts: Attempt[];
  ok: boolean;
  value: unknown;
}

export function runLoop(o: LoopOptions): LoopResult {
  const attempts: Attempt[] = [];
  for (let i = 0; i <= o.retries; i++) {
    const raw = o.script[Math.min(i, o.script.length - 1)];
    const parsed = o.tolerant ? parseLoose(raw) : { ...parseStrict(raw), repairs: [] as string[] };
    const repairs = "repairs" in parsed ? parsed.repairs : [];
    if (!parsed.ok) {
      const errors: ValidationError[] = [{ path: "$", message: `not valid JSON (${parsed.error})` }];
      attempts.push({ raw, failure: { kind: "parse", detail: parsed.error, errors }, repairs, feedbackMsg: i < o.retries ? feedback(errors) : "" });
      continue;
    }
    const errors = validate(parsed.value, o.schema);
    if (errors.length === 0) {
      attempts.push({ raw, failure: null, repairs, feedbackMsg: "" });
      return { attempts, ok: true, value: parsed.value };
    }
    attempts.push({ raw, failure: { kind: "schema", detail: `${errors.length} schema error${errors.length > 1 ? "s" : ""}`, errors }, repairs, feedbackMsg: i < o.retries ? feedback(errors) : "" });
  }
  return { attempts, ok: false, value: undefined };
}

/* ---------------------------------------------------------------- scenarios used by the playground */

export const PERSON_SCHEMA: Schema = {
  type: "object",
  properties: {
    name: { type: "string", minLength: 1 },
    age: { type: "integer", minimum: 0, maximum: 130 },
    role: { type: "string", enum: ["engineer", "designer", "manager"] },
  },
  required: ["name", "age", "role"],
  additionalProperties: false,
};

export const PROMPT_TEXT = "Extract the person from: “Priya Raman, 34, joined as a designer last spring.” Reply with JSON matching the schema.";

export interface Scenario {
  id: string;
  label: string;
  note: string;
  script: string[];
}

/** Hand-written model outputs in the shapes models really produce. These are scripted examples, not recordings. */
export const SCENARIOS: Scenario[] = [
  { id: "clean", label: "Clean on the first try", note: "The reply is exactly the JSON asked for.", script: ['{"name":"Priya Raman","age":34,"role":"designer"}'] },
  { id: "fences", label: "Markdown fences around the JSON", note: "Valid content, wrapped in a code fence. A strict parser rejects it; a tolerant one repairs it without a retry.", script: ['```json\n{"name":"Priya Raman","age":34,"role":"designer"}\n```'] },
  { id: "prose", label: "Chatty prose around the JSON", note: "The model adds a sentence before the object.", script: ['Sure! Here is the person you asked for:\n{"name":"Priya Raman","age":34,"role":"designer"}'] },
  { id: "type", label: "Wrong type, fixed on retry", note: "age came back as the string \"34\". Schema validation catches it and the error goes back to the model.", script: ['{"name":"Priya Raman","age":"34","role":"designer"}', '{"name":"Priya Raman","age":34,"role":"designer"}'] },
  { id: "enum", label: "Invalid value, never fixed", note: "The model keeps answering \"UX designer\", which is not in the enum. The retry cap stops the loop.", script: ['{"name":"Priya Raman","age":34,"role":"UX designer"}'] },
];
