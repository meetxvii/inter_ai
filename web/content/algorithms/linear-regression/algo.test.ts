import { describe, expect, it } from "vitest";
import { makeRegression1D } from "@/lib/datasets/regression1d";
import { DEFAULTS, algo, closedForm, lossAndGrad } from "./algo";

const run = (params = DEFAULTS, steps = 3000) => {
  let s = algo.init(params);
  for (let i = 0; i < steps && !algo.isDone!(s); i++) s = algo.step(s);
  return s;
};

describe("linear regression", () => {
  it("gradient matches finite differences (MSE and Huber, quadratic features)", () => {
    const data = makeRegression1D("outliers", { seed: 2 });
    for (const loss of ["mse", "huber"] as const) {
      const theta = [0.1, -0.4, 0.3];
      const { grad } = lossAndGrad(theta, data, "quadratic", loss);
      theta.forEach((_, k) => {
        const h = 1e-6;
        const up = theta.map((t, j) => (j === k ? t + h : t));
        const dn = theta.map((t, j) => (j === k ? t - h : t));
        const numeric = (lossAndGrad(up, data, "quadratic", loss).loss - lossAndGrad(dn, data, "quadratic", loss).loss) / (2 * h);
        expect(grad[k]).toBeCloseTo(numeric, 5);
      });
    }
  });

  it("gradient descent converges to the normal-equation solution", () => {
    for (const features of ["line", "quadratic"] as const) {
      const s = run({ ...DEFAULTS, dataset: "curve", features, lr: 0.5 }, 20000);
      const closed = closedForm(s.data, features);
      s.theta.forEach((t, k) => expect(t).toBeCloseTo(closed[k], 3));
    }
  });

  it("Huber resists outliers better than MSE", () => {
    const mse = run({ ...DEFAULTS, dataset: "outliers", loss: "mse" });
    const huber = run({ ...DEFAULTS, dataset: "outliers", loss: "huber", lr: 0.6 }, 8000);
    expect(Math.abs(huber.theta[1] - 0.8)).toBeLessThan(Math.abs(mse.theta[1] - 0.8));
  });

  it("diverges when the learning rate is too high, and step() is pure", () => {
    const s0 = algo.init({ ...DEFAULTS, lr: 1.2 });
    const before = JSON.stringify(s0.theta);
    algo.step(s0);
    expect(JSON.stringify(s0.theta)).toBe(before);
    expect(algo.isDone!(run({ ...DEFAULTS, lr: 1.2 }, 400))).toBe(true);
  });
});
