import { describe, expect, it } from "vitest";
import { PERSON_SCHEMA, SCENARIOS, parseLoose, parseStrict, runLoop } from "./structured";

describe("parsers", () => {
  it("strict rejects fences and prose; loose repairs them without changing values", () => {
    const fenced = '```json\n{"a":1}\n```';
    expect(parseStrict(fenced).ok).toBe(false);
    const r = parseLoose(fenced);
    expect(r.ok && r.value).toEqual({ a: 1 });
    expect(r.ok && r.repairs).toEqual(["removed markdown code fence"]);
    const p = parseLoose('Sure! {"a":1} Hope that helps.');
    expect(p.ok && p.value).toEqual({ a: 1 });
  });
  it("loose cannot repair broken JSON (no inventing values)", () => {
    expect(parseLoose('{"a":1,}').ok).toBe(false);
    expect(parseLoose("no json here").ok).toBe(false);
  });
});

describe("runLoop on the scripted scenarios", () => {
  const go = (id: string, retries: number, tolerant: boolean) => runLoop({ schema: PERSON_SCHEMA, script: SCENARIOS.find((s) => s.id === id)!.script, retries, tolerant });

  it("clean: one attempt, no retry needed", () => {
    const r = go("clean", 2, false);
    expect(r.ok).toBe(true);
    expect(r.attempts).toHaveLength(1);
  });
  it("fences: strict mode burns a retry on a cosmetic problem; tolerant mode does not", () => {
    const strict = go("fences", 0, false);
    expect(strict.ok).toBe(false);
    expect(strict.attempts[0].failure?.kind).toBe("parse");
    const tolerant = go("fences", 0, true);
    expect(tolerant.ok).toBe(true);
    expect(tolerant.attempts[0].repairs).toContain("removed markdown code fence");
  });
  it("type error: caught by the schema, fixed by the retry", () => {
    expect(go("type", 0, true).ok).toBe(false);
    const r = go("type", 1, true);
    expect(r.ok).toBe(true);
    expect(r.attempts).toHaveLength(2);
    expect(r.attempts[0].feedbackMsg).toContain("$.age: expected integer, got string");
    expect(r.attempts[1].feedbackMsg).toBe("");
  });
  it("enum never fixed: stops at the cap and reports failure", () => {
    const r = go("enum", 2, true);
    expect(r.ok).toBe(false);
    expect(r.attempts).toHaveLength(3);
    expect(r.attempts.at(-1)!.failure?.errors[0].message).toContain("must be one of");
  });
});
