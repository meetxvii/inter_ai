import { describe, expect, it } from "vitest";
import { attention } from "@/lib/ml/attention";

describe("attention behaviour", () => {
  const K = [[2, 0], [0, 2], [-2, 0]];
  const V = [[1, 0], [0, 1], [-1, 0]];
  it("low temperature approaches a hard lookup of the best-matching key", () => {
    const { weights, out } = attention([[3, 0]], K, V, { temperature: 0.05 });
    expect(weights[0][0]).toBeGreaterThan(0.999);
    expect(out[0][0]).toBeCloseTo(1, 3);
  });
  it("high temperature approaches a uniform average", () => {
    const { weights } = attention([[3, 0]], K, V, { temperature: 1000 });
    weights[0].forEach((w) => expect(w).toBeCloseTo(1 / 3, 2));
  });
});
