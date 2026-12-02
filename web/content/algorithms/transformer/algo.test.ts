import { describe, expect, it } from "vitest";
import { forwardBlock } from "./algo";

describe("Transformer block", () => {
  const words = ["the", "cat", "sat", "on", "a", "mat"];
  const perm = [3, 0, 5, 1, 4, 2];
  const shuffled = perm.map((i) => words[i]);

  it("without positional encoding, attention is permutation-equivariant", () => {
    const a = forwardBlock(words, { heads: 2, positional: false, causal: false }).heads[0];
    const b = forwardBlock(shuffled, { heads: 2, positional: false, causal: false }).heads[0];
    perm.forEach((pi, i) => perm.forEach((pj, j) => expect(b[i][j]).toBeCloseTo(a[pi][pj], 10)));
  });

  it("with positional encoding, shuffling changes the pattern", () => {
    const a = forwardBlock(words, { heads: 2, positional: true, causal: false }).heads[0];
    const b = forwardBlock(shuffled, { heads: 2, positional: true, causal: false }).heads[0];
    const diff = perm.reduce((s, pi, i) => s + perm.reduce((t, pj, j) => t + Math.abs(b[i][j] - a[pi][pj]), 0), 0);
    expect(diff).toBeGreaterThan(0.05);
  });

  it("the residual stream keeps the shape and stays finite", () => {
    const r = forwardBlock(words, { heads: 4, positional: true, causal: true });
    expect(r.out).toHaveLength(6);
    expect(r.out.flat().every(Number.isFinite)).toBe(true);
  });
});
