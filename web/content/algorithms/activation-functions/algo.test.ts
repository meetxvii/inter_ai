import { describe, expect, it } from "vitest";
import { ACTS, df, f, gradientByLayer, type ActName } from "./algo";

describe("activation functions", () => {
  it("derivatives match finite differences", () => {
    for (const a of Object.keys(ACTS) as ActName[]) {
      for (const z of [-2.3, -0.4, 0.7, 1.9]) {
        const h = 1e-6;
        expect(df(a, z)).toBeCloseTo((f(a, z + h) - f(a, z - h)) / (2 * h), 5);
      }
    }
  });

  it("sigmoid's slope never exceeds 1/4", () => {
    for (let z = -6; z <= 6; z += 0.1) expect(df("sigmoid", z)).toBeLessThanOrEqual(0.25 + 1e-12);
  });

  it("deep sigmoid stacks vanish; ReLU with He init keeps the gradient alive", () => {
    const sig = gradientByLayer("sigmoid", 20, "recommended");
    const relu = gradientByLayer("relu", 20, "recommended");
    expect(sig[0] / sig[19]).toBeLessThan(1e-3);
    expect(relu[0] / relu[19]).toBeGreaterThan(0.05);
  });
});
