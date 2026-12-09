import { describe, expect, it } from "vitest";
import { DEFAULT_ASSUMPTIONS, POLICIES, T0, T1, TF, scorePolicy, type Assumptions } from "./labdata";

const row = (id: string, a: Assumptions = DEFAULT_ASSUMPTIONS) => scorePolicy(POLICIES.find((p) => p.id === id)!, a);

describe("structured-output lab (defaults p = 0.8, half the failures cosmetic)", () => {
  it("no validation: 20% of outputs are bad and nothing notices", () => {
    expect(row("none")).toMatchObject({ valid: 0.8, calls: 1, tokens: T0 + T1 });
    expect(row("none").silent).toBeCloseTo(0.2);
  });
  it("fail-closed turns the same 20% into loud errors, with no extra calls", () => {
    const r = row("fail");
    expect(r.silent).toBe(0);
    expect(r.loud).toBeCloseTo(0.2);
    expect(r.calls).toBe(1);
  });
  it("one retry lifts validity to 96% for 1.2 calls", () => {
    const r = row("retry1");
    expect(r.valid).toBeCloseTo(0.96);
    expect(r.calls).toBeCloseTo(1.2);
    expect(r.tokens).toBeCloseTo(600 + 0.2 * (T0 + (T1 + TF) + T1));
  });
  it("three retries: 99.84% valid, 1.248 calls", () => {
    expect(row("retry3").valid).toBeCloseTo(0.9984, 4);
    expect(row("retry3").calls).toBeCloseTo(1.248, 3);
  });
  it("a tolerant parser makes a 90% attempt rate, so two retries reach 99.9% for 1.11 calls", () => {
    const r = row("tolerant");
    expect(r.valid).toBeCloseTo(0.999, 4);
    expect(r.calls).toBeCloseTo(1.11, 3);
    expect(r.tokens).toBeLessThan(row("retry3").tokens);
  });
  it("constrained decoding is valid by construction in one call", () => {
    expect(row("constrained")).toMatchObject({ valid: 1, calls: 1, loud: 0, silent: 0 });
  });
});

describe("at a weaker 60% per-attempt rate (quoted in losses.ts)", () => {
  const a = { p: 0.6, cosmetic: 0.5 };
  it("three plain retries reach 97.4% valid for 1.62 calls; a tolerant parser with two retries does better and cheaper", () => {
    const plain = row("retry3", a);
    const tol = row("tolerant", a);
    expect(plain.valid).toBeCloseTo(0.9744, 4);
    expect(plain.calls).toBeCloseTo(1.624, 3);
    expect(tol.valid).toBeCloseTo(0.992, 3);
    expect(tol.calls).toBeCloseTo(1.24, 2);
    expect(tol.tokens).toBeLessThan(plain.tokens);
  });
});

describe("structural properties for any rate", () => {
  it("valid + loud = 1 for validating policies, and valid + silent = 1 otherwise", () => {
    for (const p of [0.5, 0.7, 0.9, 0.99]) {
      for (const pol of POLICIES) {
        const r = scorePolicy(pol, { p, cosmetic: 0.4 });
        expect(r.valid + r.loud + r.silent).toBeCloseTo(1);
      }
    }
  });
  it("more retries never lower validity and always raise expected calls (when p < 1)", () => {
    const a = { p: 0.6, cosmetic: 0 };
    expect(row("retry1", a).valid).toBeGreaterThan(row("fail", a).valid);
    expect(row("retry3", a).valid).toBeGreaterThan(row("retry1", a).valid);
    expect(row("retry3", a).calls).toBeGreaterThan(row("retry1", a).calls);
  });
  it("retry cost grows faster than calls because each retry re-sends the failed reply and the feedback", () => {
    const r = row("retry3", { p: 0.5, cosmetic: 0 });
    expect(r.tokens / (T0 + T1)).toBeGreaterThan(r.calls);
    expect(TF).toBeGreaterThan(0);
  });
});
