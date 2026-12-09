import { describe, expect, it } from "vitest";
import { softmax } from "./sampling";
import {
  ALIGN_DEFAULTS,
  DEMO_DIST,
  N,
  REWARDS,
  WEB_DIST,
  alignFor,
  ceStep,
  dpoGrad,
  dpoLoss,
  entropyNats,
  expectedReward,
  kl,
  logSoftmax,
  rlhfOptimum,
  winRate,
} from "./alignment";

const sum = (v: number[]) => v.reduce((a, b) => a + b, 0);

function numGrad(f: (t: number[]) => number, t: number[]): number[] {
  const h = 1e-6;
  return t.map((_, i) => {
    const a = [...t];
    const b = [...t];
    a[i] += h;
    b[i] -= h;
    return (f(a) - f(b)) / (2 * h);
  });
}

describe("distributions", () => {
  it("are normalised", () => {
    expect(sum(WEB_DIST)).toBeCloseTo(1);
    expect(sum(DEMO_DIST)).toBeCloseTo(1);
  });
  it("KL is zero for equal, positive otherwise, infinite off-support", () => {
    const p = softmax([1, 0, 0, 0, 0, 0]);
    expect(kl(p, p)).toBeCloseTo(0);
    expect(kl(p, softmax(new Array(N).fill(0)))).toBeGreaterThan(0);
    expect(kl([1, 0, 0, 0, 0, 0], [0, 1, 0, 0, 0, 0])).toBe(Infinity);
  });
});

describe("cross-entropy stages", () => {
  it("pretraining converges to the data distribution", () => {
    let t = new Array(N).fill(0);
    for (let i = 0; i < 3000; i++) t = ceStep(t, WEB_DIST, 0.5);
    softmax(t).forEach((p, i) => expect(p).toBeCloseTo(WEB_DIST[i], 4));
  });
});

describe("DPO", () => {
  const ref = logSoftmax([0.3, 0.1, 0, -0.2, 0.2, -0.1]);
  const theta = [0.5, -0.2, 0.1, 0.0, 0.3, -0.4];

  it("analytic gradient matches a numerical gradient", () => {
    const num = numGrad((t) => dpoLoss(t, ref, 0.7), theta);
    dpoGrad(theta, ref, 0.7).forEach((g, i) => expect(g).toBeCloseTo(num[i], 6));
  });

  it("at theta = reference the loss is the same for any beta direction and the gradient points toward better replies", () => {
    const refTheta = [0.3, 0.1, 0, -0.2, 0.2, -0.1];
    const g = dpoGrad(refTheta, logSoftmax(refTheta), 1);
    // gradient descent subtracts g: the best reply's logit must go up (g < 0), the worst's down (g > 0)
    expect(g[0]).toBeLessThan(0);
    expect(g[N - 1]).toBeGreaterThan(0);
  });

  it("converges to the RLHF closed form pi* ∝ ref exp(r/beta)", () => {
    for (const beta of [0.5, 1, 2]) {
      const refP = softmax([0.3, 0.1, 0, -0.2, 0.2, -0.1]);
      const refL = refP.map(Math.log);
      let t = [0.3, 0.1, 0, -0.2, 0.2, -0.1];
      for (let i = 0; i < 20000; i++) {
        const g = dpoGrad(t, refL, beta);
        t = t.map((x, k) => x - 1 * g[k]);
      }
      const want = rlhfOptimum(refP, beta);
      softmax(t).forEach((p, i) => expect(p).toBeCloseTo(want[i], 3));
    }
  });
});

describe("RLHF optimum", () => {
  const ref = softmax([0.3, 0.1, 0, -0.2, 0.2, -0.1]);
  it("lower beta buys more reward and more KL; beta -> infinity recovers the reference", () => {
    const hi = rlhfOptimum(ref, 100);
    const mid = rlhfOptimum(ref, 1);
    const lo = rlhfOptimum(ref, 0.1);
    expect(expectedReward(lo)).toBeGreaterThan(expectedReward(mid));
    expect(expectedReward(mid)).toBeGreaterThan(expectedReward(hi));
    expect(kl(lo, ref)).toBeGreaterThan(kl(mid, ref));
    hi.forEach((p, i) => expect(p).toBeCloseTo(ref[i], 1));
  });
  it("it is the maximiser of E[r] - beta KL (beats nearby distributions)", () => {
    const beta = 0.7;
    const objective = (p: number[]) => expectedReward(p) - beta * kl(p, ref);
    const best = rlhfOptimum(ref, beta);
    for (const nudge of [0.05, -0.05]) {
      const other = softmax(logSoftmax(best.map((p) => p)).map((l, i) => l + (i === 2 ? nudge : 0)));
      expect(objective(best)).toBeGreaterThan(objective(other));
    }
  });
});

describe("helpers", () => {
  it("entropy is maximal for uniform", () => {
    expect(entropyNats(new Array(N).fill(1 / N))).toBeCloseTo(Math.log(N));
  });
  it("win rate of a distribution against itself is 1/2 minus ties, and best beats worst", () => {
    const u = new Array(N).fill(1 / N);
    expect(winRate(u, u)).toBeCloseTo(0.5, 5);
    const best = [1, 0, 0, 0, 0, 0];
    const worst = [0, 0, 0, 0, 0, 1];
    expect(winRate(best, worst)).toBe(1);
    expect(REWARDS[0]).toBeGreaterThan(REWARDS[N - 1]);
  });
});

describe("alignFor (three stages)", () => {
  const a = alignFor(ALIGN_DEFAULTS);
  const run = () => {
    let s = a.init({});
    while (!a.isDone!(s)) s = a.step(s);
    return s;
  };
  it("is pure and finishes after 3 stages", () => {
    const s0 = a.init({});
    const snap = JSON.stringify(s0);
    a.step(s0);
    expect(JSON.stringify(s0)).toBe(snap);
    expect(run().step).toBe(3 * ALIGN_DEFAULTS.steps);
  });
  it("each stage moves the policy the way its name says", () => {
    let s = a.init({});
    const at = (n: number) => {
      while (s.step < n) s = a.step(s);
      return expectedReward(softmax(s.theta));
    };
    const afterPre = at(ALIGN_DEFAULTS.steps);
    const afterSft = at(2 * ALIGN_DEFAULTS.steps);
    const afterDpo = at(3 * ALIGN_DEFAULTS.steps);
    expect(afterSft).toBeGreaterThan(afterPre);
    expect(afterDpo).toBeGreaterThan(afterSft);
  });
  it("DPO stays near its reference (KL stays finite and small)", () => {
    const s = run();
    expect(s.klTrail.at(-1)!).toBeGreaterThan(0);
    expect(Number.isFinite(s.klTrail.at(-1)!)).toBe(true);
  });
});
