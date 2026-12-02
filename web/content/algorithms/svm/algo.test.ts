import { describe, expect, it } from "vitest";
import { DEFAULTS, accuracy, algo, decision, supportVectors, type Params } from "./algo";

const train = (o: Partial<Params>) => {
  let s = algo.init({ ...DEFAULTS, ...o });
  while (!algo.isDone!(s)) s = algo.step(s);
  return s;
};

describe("SVM (SMO)", () => {
  it("satisfies the dual constraints: 0 ≤ α ≤ C and Σ αᵢyᵢ = 0", () => {
    const s = train({ C: 1 });
    s.alpha.forEach((a) => {
      expect(a).toBeGreaterThanOrEqual(-1e-9);
      expect(a).toBeLessThanOrEqual(1 + 1e-9);
    });
    expect(s.alpha.reduce((sum, a, i) => sum + a * s.y[i], 0)).toBeCloseTo(0, 6);
  });

  it("meets the KKT conditions: α=0 outside the margin, 0<α<C on it, α=C inside it", () => {
    const C = 1;
    const s = train({ C, noise: 0.2 });
    const tol = 0.05;
    s.train.forEach((p, i) => {
      const m = s.y[i] * decision(s, p.x, p.y);
      const a = s.alpha[i];
      if (a < 1e-6) expect(m).toBeGreaterThan(1 - tol);
      else if (a > C - 1e-6) expect(m).toBeLessThan(1 + tol);
      else expect(Math.abs(m - 1)).toBeLessThan(tol);
    });
    expect(supportVectors(s).length).toBeGreaterThan(1);
  });

  it("RBF kernel separates circles; the linear kernel can't", () => {
    expect(accuracy(train({ dataset: "circles", kernel: "rbf", C: 10, gamma: 2 }), algo.init({ ...DEFAULTS, dataset: "circles" }).test)).toBeGreaterThan(0.95);
    const lin = train({ dataset: "circles", kernel: "linear" });
    expect(accuracy(lin, lin.test)).toBeLessThan(0.75);
  });

  it("step() is pure", () => {
    const s0 = algo.init(DEFAULTS);
    algo.step(s0);
    expect(s0.alpha.every((a) => a === 0)).toBe(true);
  });
});
