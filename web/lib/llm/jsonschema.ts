/**
 * A small JSON-Schema subset validator, enough to show what structured-output validation catches:
 * type, enum, required, properties, additionalProperties:false, items, minimum/maximum,
 * minLength/maxLength, minItems. Errors carry a path so they can be fed back to a model.
 */

export type Schema = {
  type?: "string" | "number" | "integer" | "boolean" | "object" | "array" | "null";
  enum?: unknown[];
  properties?: Record<string, Schema>;
  required?: string[];
  additionalProperties?: boolean;
  items?: Schema;
  minimum?: number;
  maximum?: number;
  minLength?: number;
  maxLength?: number;
  minItems?: number;
};

export interface ValidationError {
  path: string;
  message: string;
}

function typeOf(v: unknown): string {
  if (v === null) return "null";
  if (Array.isArray(v)) return "array";
  if (typeof v === "number") return Number.isInteger(v) ? "integer" : "number";
  return typeof v;
}

export function validate(value: unknown, schema: Schema, path = "$"): ValidationError[] {
  const errors: ValidationError[] = [];
  const t = typeOf(value);
  if (schema.type && !(t === schema.type || (schema.type === "number" && t === "integer"))) {
    return [{ path, message: `expected ${schema.type}, got ${t}` }];
  }
  if (schema.enum && !schema.enum.some((e) => e === value)) errors.push({ path, message: `must be one of ${schema.enum.map((e) => JSON.stringify(e)).join(", ")}` });
  if (typeof value === "number") {
    if (schema.minimum !== undefined && value < schema.minimum) errors.push({ path, message: `must be >= ${schema.minimum}` });
    if (schema.maximum !== undefined && value > schema.maximum) errors.push({ path, message: `must be <= ${schema.maximum}` });
  }
  if (typeof value === "string") {
    if (schema.minLength !== undefined && value.length < schema.minLength) errors.push({ path, message: `must have at least ${schema.minLength} characters` });
    if (schema.maxLength !== undefined && value.length > schema.maxLength) errors.push({ path, message: `must have at most ${schema.maxLength} characters` });
  }
  if (Array.isArray(value)) {
    if (schema.minItems !== undefined && value.length < schema.minItems) errors.push({ path, message: `must have at least ${schema.minItems} items` });
    if (schema.items) value.forEach((item, i) => errors.push(...validate(item, schema.items!, `${path}[${i}]`)));
  }
  if (t === "object" && typeof value === "object" && value !== null) {
    const obj = value as Record<string, unknown>;
    for (const key of schema.required ?? []) if (!(key in obj)) errors.push({ path: `${path}.${key}`, message: "is required" });
    for (const [key, sub] of Object.entries(schema.properties ?? {})) if (key in obj) errors.push(...validate(obj[key], sub, `${path}.${key}`));
    if (schema.additionalProperties === false) {
      for (const key of Object.keys(obj)) if (!(key in (schema.properties ?? {}))) errors.push({ path: `${path}.${key}`, message: "is not allowed" });
    }
  }
  return errors;
}

/** The message sent back to the model on a retry: precise, short, and actionable. */
export function feedback(errors: ValidationError[]): string {
  return `Your reply was not valid. Fix these and answer with JSON only:\n${errors.map((e) => `- ${e.path}: ${e.message}`).join("\n")}`;
}
