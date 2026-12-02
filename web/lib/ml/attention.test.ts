import { describe, expect, it } from "vitest";
import { attention, layerNorm, positionalEncoding, randomMatrix } from "./attention";

describe("attention primitives", () => {
  const X = randomMatrix(5, 4, 3);
  it("weights are a probability distribution per query; causal mask hides the future", () => {
    const { weights } = attention(X, X, X, { causal: true });
    weights.forEach((row, i) => {
      expect(row.reduce((a, b) => a + b, 0)).toBeCloseTo(1, 10);
      row.forEach((w, j) => (j > i ? expect(w).toBe(0) : expect(w).toBeGreaterThanOrEqual(0)));
    });
  });
  it("the output is the weighted average of the values", () => {
    const { weights, out } = attention(X, X, X);
    expect(out[2][1]).toBeCloseTo(weights[2].reduce((s, w, j) => s + w * X[j][1], 0), 10);
  });
  it("positional encoding matches the formula and layer norm standardises rows", () => {
    const pe = positionalEncoding(6, 8);
    expect(pe[3][0]).toBeCloseTo(Math.sin(3));
    expect(pe[3][3]).toBeCloseTo(Math.cos(3 / 10000 ** (2 / 8)));
    layerNorm(X).forEach((row) => {
      expect(row.reduce((a, b) => a + b, 0) / row.length).toBeCloseTo(0, 6);
      expect(Math.sqrt(row.reduce((a, b) => a + b * b, 0) / row.length)).toBeCloseTo(1, 3);
    });
  });
});
