import { describe, expect, it } from "vitest";
import { DEFAULTS, algo, bceLoss, type Params } from "./algo";

const run = (o: Partial<Params>, steps: number) => {
  let s = algo.init({ ...DEFAULTS, ...o });
  for (let i = 0; i < steps && !algo.isDone!(s); i++) s = algo.step(s);
  return s;
};

describe("regularization", () => {
  it("an unregularised net overfits: train loss far below test loss", () => {
    const s = run({}, 800);
    expect(s.trainLoss).toBeLessThan(0.1);
    expect(s.testLoss).toBeGreaterThan(3 * s.trainLoss);
  });

  it("L2 and dropout both shrink the train-test gap", () => {
    const gap = (s: ReturnType<typeof run>) => s.testLoss - s.trainLoss;
    const plain = run({}, 800);
    expect(gap(run({ l2: 0.01 }, 800))).toBeLessThan(gap(plain));
    expect(gap(run({ dropout: 0.4 }, 800))).toBeLessThan(gap(plain));
  });

  it("early stopping freezes and keeps the best test-loss weights", () => {
    const s = run({ earlyStopping: true }, 1500);
    expect(s.stopped).toBe(true);
    expect(bceLoss(s.best.net, s.test)).toBeCloseTo(s.best.testLoss, 10);
    expect(s.best.testLoss).toBeLessThanOrEqual(s.testLoss);
  });
});
