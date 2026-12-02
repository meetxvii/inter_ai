import { describe, expect, it } from "vitest";
import { makeClassification2D } from "@/lib/datasets/classification2d";
import { DEFAULTS, algo, lossAndGrad, type Params } from "./algo";

const run = (overrides: Partial<Params>, steps = 1500) => {
  let s = algo.init({ ...DEFAULTS, ...overrides });
  for (let i = 0; i < steps; i++) s = algo.step(s);
  return s;
};

describe("logistic regression", () => {
  it("gradient matches finite differences, with L2", () => {
    const data = makeClassification2D("moons", { n: 30, seed: 2 });
    const w = [0.2, -0.5, 0.8, 0.3, -0.2, 0.6];
    const { grad } = lossAndGrad(w, data, "quadratic", 0.05);
    w.forEach((_, k) => {
      const h = 1e-6;
      const up = w.map((v, j) => (j === k ? v + h : v));
      const dn = w.map((v, j) => (j === k ? v - h : v));
      const numeric = (lossAndGrad(up, data, "quadratic", 0.05).loss - lossAndGrad(dn, data, "quadratic", 0.05).loss) / (2 * h);
      expect(grad[k]).toBeCloseTo(numeric, 6);
    });
  });

  it("separates blobs with a straight line", () => {
    expect(run({ dataset: "blobs" }).testAcc).toBeGreaterThan(0.9);
  });

  it("needs quadratic features for circles", () => {
    expect(run({ dataset: "circles", features: "raw" }).trainAcc).toBeLessThan(0.75);
    expect(run({ dataset: "circles", features: "quadratic" }, 3000).trainAcc).toBeGreaterThan(0.95);
  });

  it("weights keep growing on separable data unless L2 is on", () => {
    const norm = (w: number[]) => Math.hypot(...w.slice(1));
    const free = run({ dataset: "blobs", noise: 0 }, 3000);
    const reg = run({ dataset: "blobs", noise: 0, l2: 0.01 }, 3000);
    expect(norm(free.w)).toBeGreaterThan(2 * norm(reg.w));
  });
});
