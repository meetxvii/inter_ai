import { describe, expect, it } from "vitest";
import { CLASSIFICATION, REGRESSION, bestConstant, clsGrad, clsLoss, regGrad, regLoss, type ClsLoss, type RegLoss } from "./algo";

describe("loss functions", () => {
  it("gradients match finite differences", () => {
    const h = 1e-6;
    for (const l of Object.keys(REGRESSION) as RegLoss[]) for (const r of [-2.4, -0.3, 0.6, 1.7]) expect(regGrad(l, r)).toBeCloseTo((regLoss(l, r + h) - regLoss(l, r - h)) / (2 * h), 5);
    for (const l of Object.keys(CLASSIFICATION).filter((k) => k !== "zeroone") as ClsLoss[]) for (const m of [-1.5, 0.3, 0.8, 2.2]) expect(clsGrad(l, m)).toBeCloseTo((clsLoss(l, m + h) - clsLoss(l, m - h)) / (2 * h), 5);
  });

  it("MSE picks the mean, MAE the median, Huber sits between", () => {
    const data = [1, 1.2, 0.9, 1.1, 1, 8];
    const mean = data.reduce((a, b) => a + b) / data.length;
    expect(bestConstant("mse", data)).toBeCloseTo(mean, 4);
    const mae = bestConstant("mae", data);
    expect(mae).toBeGreaterThanOrEqual(1);
    expect(mae).toBeLessThanOrEqual(1.1);
    const huber = bestConstant("huber", data);
    expect(huber).toBeGreaterThan(mae);
    expect(huber).toBeLessThan(mean);
  });

  it("hinge is zero beyond margin 1; logistic is not", () => {
    expect(clsLoss("hinge", 1.5)).toBe(0);
    expect(clsLoss("logistic", 1.5)).toBeGreaterThan(0);
  });
});
