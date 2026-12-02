import { describe, expect, it } from "vitest";
import {
  MARGIN_LOSS_NAMES,
  REG_LOSS_NAMES,
  auc,
  averagePrecision,
  binaryMetrics,
  brier,
  calinskiHarabasz,
  centroidsOf,
  confusion,
  crossEntropy,
  daviesBouldin,
  dot,
  ece,
  fitLinear,
  inTopK,
  inertia,
  kl,
  logLoss,
  marginLoss,
  marginLossGrad,
  median,
  multiHinge,
  regLoss,
  regLossGrad,
  regressionMetrics,
  silhouette,
  softmax,
  type MarginLossId,
  type RegLossId,
} from "./losses";

const num = (f: (x: number) => number, x: number, h = 1e-5) => (f(x + h) - f(x - h)) / (2 * h);

describe("regression losses", () => {
  const ids = Object.keys(REG_LOSS_NAMES) as RegLossId[];
  it("are zero at zero residual and non-negative", () => {
    for (const id of ids) {
      expect(regLoss(id, 0, { tau: 0.7 })).toBeCloseTo(0, 9);
      for (const e of [-3, -0.4, 0.2, 2.5]) expect(regLoss(id, e, { tau: 0.7 })).toBeGreaterThanOrEqual(0);
    }
  });
  it("gradients match finite differences (w.r.t. the prediction)", () => {
    for (const id of ids) {
      for (const e of [-2.3, -0.37, 0.41, 1.7]) {
        // loss as a function of ŷ with y fixed at 0: e = −ŷ
        const g = num((yhat) => regLoss(id, 0 - yhat, { tau: 0.7, delta: 1, eps: 0.1 }), -e);
        expect(regLossGrad(id, e, { tau: 0.7, delta: 1, eps: 0.1 })).toBeCloseTo(g, 4);
      }
    }
  });
  it("log-cosh is stable for huge residuals", () => {
    expect(regLoss("logcosh", 1000)).toBeCloseTo(1000 - Math.LN2, 6);
  });
});

describe("margin losses", () => {
  const ids = (Object.keys(MARGIN_LOSS_NAMES) as MarginLossId[]).filter((id) => id !== "zeroone");
  it("gradients match finite differences", () => {
    for (const id of ids) {
      for (const m of [-2.2, -0.6, 0.3, 0.8, 1.6]) {
        expect(marginLossGrad(id, m)).toBeCloseTo(num((x) => marginLoss(id, x), m), 4);
      }
    }
  });
  it("surrogates upper-bound the 0-1 loss (log loss in bits)", () => {
    for (const m of [-2, -0.5, 0, 0.5, 2]) {
      const zo = marginLoss("zeroone", m);
      expect(marginLoss("hinge", m)).toBeGreaterThanOrEqual(zo);
      expect(marginLoss("logistic", m) / Math.LN2).toBeGreaterThanOrEqual(zo - 1e-12);
      expect(marginLoss("exponential", m)).toBeGreaterThanOrEqual(zo);
    }
  });
});

describe("fitLinear", () => {
  const xs = Array.from({ length: 30 }, (_, i) => -1 + (2 * i) / 29);
  const X = xs.map((x) => [x, 1]);
  it("MSE recovers a noiseless line", () => {
    const y = xs.map((x) => 0.8 * x + 0.2);
    const w = fitLinear(X, (p, i) => regLossGrad("mse", y[i] - p), { epochs: 1500, lr: 0.05 });
    expect(w[0]).toBeCloseTo(0.8, 2);
    expect(w[1]).toBeCloseTo(0.2, 2);
  });
  it("MAE ignores a single far outlier better than MSE", () => {
    const y = xs.map((x) => 0.8 * x + 0.2);
    y[25] -= 6;
    const fit = (id: RegLossId) => fitLinear(X, (p, i) => regLossGrad(id, y[i] - p), { epochs: 2000, lr: 0.02 });
    const err = (w: number[]) => Math.abs(w[0] - 0.8) + Math.abs(w[1] - 0.2);
    expect(err(fit("mae"))).toBeLessThan(err(fit("mse")));
  });
  it("logistic loss separates separable data", () => {
    const pts = xs.map((x) => ({ x, y: x > 0 ? 1 : -1 }));
    const w = fitLinear(
      pts.map((p) => [p.x, 1]),
      (f, i) => marginLossGrad("logistic", pts[i].y * f) * pts[i].y,
      { epochs: 500 },
    );
    expect(pts.every((p) => Math.sign(dot(w, [p.x, 1])) === p.y)).toBe(true);
  });
});

describe("regression metrics", () => {
  it("perfect predictions", () => {
    const m = regressionMetrics([1, 2, 3], [1, 2, 3]);
    expect(m.mse).toBe(0);
    expect(m.r2).toBe(1);
  });
  it("predicting the mean gives R² = 0", () => {
    expect(regressionMetrics([1, 2, 3], [2, 2, 2]).r2).toBeCloseTo(0, 12);
    expect(median([3, 1, 2, 10])).toBe(2.5);
  });
});

describe("binary metrics", () => {
  const y = [1, 1, 1, 0, 0, 0, 0, 1];
  const p = [0.9, 0.8, 0.3, 0.2, 0.6, 0.1, 0.4, 0.7];
  it("confusion and derived metrics", () => {
    const c = confusion(y, p, 0.5);
    expect(c).toEqual({ tp: 3, fp: 1, tn: 3, fn: 1 });
    const m = binaryMetrics(c);
    expect(m.accuracy).toBe(0.75);
    expect(m.precision).toBe(0.75);
    expect(m.f1).toBeCloseTo(0.75, 12);
  });
  it("AUC equals the pairwise ranking probability", () => {
    let wins = 0;
    let pairs = 0;
    y.forEach((yi, i) =>
      y.forEach((yj, j) => {
        if (yi === 1 && yj === 0) {
          pairs++;
          wins += p[i] > p[j] ? 1 : p[i] === p[j] ? 0.5 : 0;
        }
      }),
    );
    expect(auc(y, p)).toBeCloseTo(wins / pairs, 12);
    expect(averagePrecision([1, 0, 1], [0.9, 0.8, 0.7])).toBeCloseTo((1 + 2 / 3) / 2, 12);
  });
  it("log loss, Brier and ECE of a perfect, confident model", () => {
    expect(logLoss([1, 0], [1, 0])).toBeLessThan(1e-6);
    expect(brier([1, 0], [1, 0])).toBe(0);
    expect(ece([1, 0], [1, 0])).toBe(0);
    expect(logLoss([1, 0], [0.5, 0.5])).toBeCloseTo(Math.LN2, 12);
  });
});

describe("multiclass", () => {
  it("cross-entropy of uniform predictions is log K; smoothing adds a floor", () => {
    expect(crossEntropy([0.25, 0.25, 0.25, 0.25], 2)).toBeCloseTo(Math.log(4), 12);
    const p = softmax([5, 0, 0]);
    expect(crossEntropy(p, 0, 0.1)).toBeGreaterThan(crossEntropy(p, 0, 0));
  });
  it("top-k, hinge, KL", () => {
    expect(inTopK([0.5, 0.3, 0.2], 1, 1)).toBe(false);
    expect(inTopK([0.5, 0.3, 0.2], 1, 2)).toBe(true);
    expect(multiHinge([3, 0, 0], 0)).toBe(0);
    expect(multiHinge([0, 0.5, 0], 0)).toBe(1.5);
    expect(kl([0.5, 0.5], [0.5, 0.5])).toBe(0);
  });
});

describe("clustering metrics", () => {
  const pts = [
    { x: 0, y: 0 },
    { x: 0.1, y: 0 },
    { x: 5, y: 5 },
    { x: 5.1, y: 5 },
  ];
  const labels = [0, 0, 1, 1];
  const c = centroidsOf(pts, labels, 2);
  it("well-separated clusters score well on every index", () => {
    expect(inertia(pts, labels, c)).toBeCloseTo(0.01, 12);
    expect(silhouette(pts, labels, 2)).toBeGreaterThan(0.95);
    expect(daviesBouldin(pts, labels, c)).toBeLessThan(0.05);
    expect(calinskiHarabasz(pts, labels, c)).toBeGreaterThan(1000);
  });
  it("a bad split scores worse", () => {
    const bad = [0, 1, 0, 1];
    expect(silhouette(pts, bad, 2)).toBeLessThan(0);
  });
});
