import { describe, expect, it } from "vitest";
import { argmax, decodeFor, entropy, lm, sampleFrom, softmax, topK, topP, type DecodeParams } from "./sampling";

const sum = (v: number[]) => v.reduce((a, b) => a + b, 0);
const P: DecodeParams = { seed: 3, start: "the", temperature: 1, topK: 0, topP: 1, greedy: false, maxTokens: 12 };

function run(p: DecodeParams) {
  const a = decodeFor(p);
  let s = a.init({});
  while (!a.isDone!(s)) s = a.step(s);
  return s;
}

describe("softmax", () => {
  it("sums to 1 and is shift-invariant", () => {
    const a = softmax([1, 2, 3]);
    const b = softmax([101, 102, 103]);
    expect(sum(a)).toBeCloseTo(1);
    a.forEach((x, i) => expect(x).toBeCloseTo(b[i]));
  });
  it("low temperature sharpens, high temperature flattens (entropy is monotone in T)", () => {
    const l = [2, 1, 0.5, 0];
    expect(entropy(softmax(l, 0.2))).toBeLessThan(entropy(softmax(l, 1)));
    expect(entropy(softmax(l, 1))).toBeLessThan(entropy(softmax(l, 3)));
    expect(argmax(softmax(l, 0.01))).toBe(0);
  });
  it("does not overflow on large logits", () => {
    expect(sum(softmax([1000, 999, 998]))).toBeCloseTo(1);
  });
});

describe("top-k and top-p", () => {
  const p = [0.5, 0.3, 0.1, 0.06, 0.04];
  it("top-k keeps exactly k tokens and renormalises", () => {
    const r = topK(p, 2);
    expect(r.filter((x) => x > 0)).toHaveLength(2);
    expect(sum(r)).toBeCloseTo(1);
    expect(r[0]).toBeCloseTo(0.5 / 0.8);
  });
  it("top-p keeps the smallest prefix reaching p, and adapts to the distribution's shape", () => {
    expect(topP(p, 0.8).filter((x) => x > 0)).toHaveLength(2); // 0.5 + 0.3 = 0.8
    expect(topP(p, 0.81).filter((x) => x > 0)).toHaveLength(3);
    const peaked = [0.95, 0.03, 0.01, 0.005, 0.005];
    expect(topP(peaked, 0.9).filter((x) => x > 0)).toHaveLength(1); // nucleus shrinks when the model is sure
  });
  it("k and p of 'off' are identities", () => {
    topK(p, 99).forEach((x, i) => expect(x).toBeCloseTo(p[i]));
    topP(p, 1).forEach((x, i) => expect(x).toBeCloseTo(p[i]));
  });
});

describe("sampleFrom", () => {
  it("follows the distribution (inverse CDF)", () => {
    expect(sampleFrom([0.2, 0.5, 0.3], 0.1)).toBe(0);
    expect(sampleFrom([0.2, 0.5, 0.3], 0.5)).toBe(1);
    expect(sampleFrom([0.2, 0.5, 0.3], 0.95)).toBe(2);
  });
});

describe("decoding the toy LM", () => {
  it("is deterministic per seed and differs across seeds", () => {
    expect(run(P).tokens).toEqual(run(P).tokens);
    expect(run({ ...P, seed: 4 }).tokens).not.toEqual(run(P).tokens);
  });
  it("greedy ignores the seed and temperature", () => {
    const a = run({ ...P, greedy: true, seed: 1 }).tokens;
    expect(run({ ...P, greedy: true, seed: 99, temperature: 5 }).tokens).toEqual(a);
  });
  it("step is pure", () => {
    const algo = decodeFor(P);
    const s0 = algo.init({});
    const snap = JSON.stringify(s0);
    algo.step(s0);
    expect(JSON.stringify(s0)).toBe(snap);
  });
  it("raw probabilities at each step form a distribution over the vocabulary", () => {
    const s = run(P);
    expect(s.lastRaw).toHaveLength(lm.vocab.length);
    expect(sum(s.lastRaw)).toBeCloseTo(1);
    expect(s.logProb).toBeLessThan(0);
  });
});
