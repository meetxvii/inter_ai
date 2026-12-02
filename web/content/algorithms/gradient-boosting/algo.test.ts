import { describe, expect, it } from "vitest";
import { predictTree } from "@/lib/ml/tree";
import { DEFAULTS, algo, ensemblePredict, type Params } from "./algo";

const boost = (o: Partial<Params>, n: number) => {
  let s = algo.init({ ...DEFAULTS, ...o });
  for (let i = 0; i < n; i++) s = algo.step(s);
  return s;
};

describe("gradient boosting", () => {
  it("starts from the mean and fits the first tree to the residuals", () => {
    const s0 = algo.init(DEFAULTS);
    const mean = s0.train.reduce((a, p) => a + p.y, 0) / s0.train.length;
    expect(s0.f0).toBeCloseTo(mean);
    const s1 = algo.step(s0);
    s1.train.forEach((p, i) => expect(s1.lastResiduals![i]).toBeCloseTo(p.y - mean));
    expect(ensemblePredict(s1, 0.3)).toBeCloseTo(mean + DEFAULTS.lr * predictTree(s1.trees[0], 0.3, 0));
  });

  it("training error never increases without subsampling", () => {
    let s = algo.init(DEFAULTS);
    for (let i = 0; i < 60; i++) {
      const next = algo.step(s);
      expect(next.trainMse).toBeLessThanOrEqual(s.trainMse + 1e-12);
      s = next;
    }
  });

  it("learns the sine wave", () => {
    expect(boost({}, 200).testMse).toBeLessThan(0.05);
  });

  it("large steps with deep trees overfit faster than small steps", () => {
    const aggressive = boost({ lr: 1, depth: 4, noise: 0.3 }, 100);
    const gentle = boost({ lr: 0.1, depth: 2, noise: 0.3 }, 100);
    expect(aggressive.trainMse).toBeLessThan(gentle.trainMse);
    expect(aggressive.testMse - aggressive.trainMse).toBeGreaterThan(gentle.testMse - gentle.trainMse);
  });
});
