import { describe, expect, it } from "vitest";
import { makeClassification2D } from "@/lib/datasets/classification2d";
import { accuracy, fit, posterior } from "./algo";

describe("Gaussian Naive Bayes", () => {
  it("estimates priors, means and variances by counting", () => {
    const pts = [
      { x: 0, y: 0, label: 0 as const },
      { x: 2, y: 0, label: 0 as const },
      { x: 1, y: 4, label: 1 as const },
    ];
    const m = fit(pts, "per-class", 0);
    expect(m.classes[0].prior).toBeCloseTo(2 / 3);
    expect(m.classes[0].mean).toEqual([1, 0]);
    expect(m.classes[0].variance[0]).toBeCloseTo(1);
    expect(m.classes[1].mean).toEqual([1, 4]);
  });

  it("classifies blobs well, even from 10 points", () => {
    const test = makeClassification2D("blobs", { n: 200, seed: 99 });
    expect(accuracy(fit(makeClassification2D("blobs", { n: 200, seed: 1 }), "per-class", 1e-9), test)).toBeGreaterThan(0.9);
    expect(accuracy(fit(makeClassification2D("blobs", { n: 10, seed: 1 }), "per-class", 1e-9), test)).toBeGreaterThan(0.85);
  });

  it("shared variance gives a linear boundary (log-odds have zero curvature)", () => {
    const m = fit(makeClassification2D("circles", { n: 200, seed: 2 }), "shared", 1e-9);
    const logit = (x: number, y: number) => Math.log(posterior(m, x, y) / (1 - posterior(m, x, y)));
    const h = 0.3;
    expect(logit(-h, 0.2) - 2 * logit(0, 0.2) + logit(h, 0.2)).toBeCloseTo(0, 6);
    const curved = fit(makeClassification2D("circles", { n: 200, seed: 2 }), "per-class", 1e-9);
    const logit2 = (x: number) => Math.log(posterior(curved, x, 0.2) / (1 - posterior(curved, x, 0.2)));
    expect(Math.abs(logit2(-h) - 2 * logit2(0) + logit2(h))).toBeGreaterThan(0.1);
  });

  it("posteriors stay finite far from the data", () => {
    const m = fit(makeClassification2D("moons", { n: 100, seed: 4 }), "per-class", 1e-9);
    const p = posterior(m, 50, -50);
    expect(Number.isFinite(p)).toBe(true);
    expect(p).toBeGreaterThanOrEqual(0);
    expect(p).toBeLessThanOrEqual(1);
  });
});
