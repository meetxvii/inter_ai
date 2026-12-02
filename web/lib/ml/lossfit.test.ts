import { describe, expect, it } from "vitest";
import { makeClassification2D } from "@/lib/datasets/classification2d";
import { classOutliers, fitMarginLinear, fitMarginMlp, imbalance } from "./lossfit";

const acc = (score: (x: number, y: number) => number, pts: { x: number; y: number; label: 0 | 1 }[]) =>
  pts.filter((p) => (score(p.x, p.y) > 0 ? 1 : 0) === p.label).length / pts.length;

describe("lossfit", () => {
  const blobs = makeClassification2D("blobs", { n: 160, noise: 0.12, seed: 5 });

  it("every margin loss separates clean blobs with a linear model", () => {
    for (const loss of ["logistic", "hinge", "sqhinge", "perceptron", "exponential", "squared", "modhuber", "focal"] as const) {
      expect(acc(fitMarginLinear(blobs, loss, "linear").score, blobs), loss).toBeGreaterThan(0.95);
    }
  });

  it("exponential loss is pulled further by planted outliers than hinge", () => {
    const train = [...blobs, ...classOutliers(6)];
    const clean = makeClassification2D("blobs", { n: 400, noise: 0.12, seed: 17 });
    const e = acc(fitMarginLinear(train, "exponential", "linear").score, clean);
    const h = acc(fitMarginLinear(train, "hinge", "linear").score, clean);
    expect(h).toBeGreaterThan(e);
  });

  it("an MLP fits moons under log loss", () => {
    const moons = makeClassification2D("moons", { n: 160, noise: 0.12, seed: 5 });
    const fit = fitMarginMlp(moons, "logistic", { epochs: 150 });
    expect(acc(fit.score, moons)).toBeGreaterThan(0.95);
    expect(fit.curve).toHaveLength(150);
  });

  it("imbalance keeps the requested share of class 1", () => {
    const kept = imbalance(blobs, 0.25);
    expect(kept.filter((p) => p.label === 1).length).toBe(20);
    expect(kept.filter((p) => p.label === 0).length).toBe(80);
  });
});

describe("boostRegression", () => {
  it("fits a sine under MSE and resists outliers under MAE", async () => {
    const { makeRegression1D } = await import("@/lib/datasets/regression1d");
    const { boostRegression, leafValue } = await import("./boost");
    const clean = makeRegression1D("sine", { n: 60, noise: 0.05, seed: 2 });
    const f = boostRegression(clean, "mse", {});
    const mse = clean.reduce((s, p) => s + (f(p.x) - p.y) ** 2, 0) / clean.length;
    expect(mse).toBeLessThan(0.02);
    const dirty = clean.map((p, i) => (i % 10 === 5 ? { ...p, y: p.y - 3 } : p));
    const truth = (x: number) => 0.8 * Math.sin(3 * x);
    const err = (g: (x: number) => number) => clean.reduce((s, p) => s + Math.abs(g(p.x) - truth(p.x)), 0);
    expect(err(boostRegression(dirty, "mae", {}))).toBeLessThan(err(boostRegression(dirty, "mse", {})));
    expect(leafValue("quantile", [1, 2, 3, 4, 5], { tau: 0.75 })).toBe(4);
  });
});

describe("cluster", () => {
  it("recovers three blobs and scores them with ARI", async () => {
    const { makeClusters } = await import("@/lib/datasets/unlabeled2d");
    const { cluster, adjustedRand } = await import("./cluster");
    const pts = makeClusters("blobs3", { seed: 5 });
    const truth = pts.map((p) => p.truth ?? 0);
    for (const o of ["kmeans", "kmedians"] as const) expect(adjustedRand(truth, cluster(pts, 3, o).labels)).toBeGreaterThan(0.95);
    expect(adjustedRand([0, 0, 1, 1], [1, 1, 0, 0])).toBe(1);
  });
});

describe("fitPenalized", () => {
  it("matches ridge's closed form direction and makes exact zeros under L1", async () => {
    const { fitPenalized } = await import("./penalized");
    const xs = Array.from({ length: 20 }, (_, i) => -1 + (2 * i) / 19);
    const X = xs.map((x) => [x, x * x * x, 1]);
    const y = xs.map((x) => 2 * x + 0.1);
    const ols = fitPenalized(X, y, 0, 0, 20000);
    expect(ols[0]).toBeCloseTo(2, 2);
    expect(Math.abs(ols[1])).toBeLessThan(0.02);
    const lasso = fitPenalized(X, y, 0.5, 0);
    expect(lasso[1]).toBe(0);
    expect(lasso[0]).toBeGreaterThan(1);
  });
});

describe("bnnet", () => {
  it("batch-norm backward matches finite differences", async () => {
    const { createRng } = await import("@/lib/engine/random");
    const { makeBnNet, backwardBatch, forwardBatch, bce } = await import("./bnnet");
    for (const bn of [false, true]) {
      const net = makeBnNet(2, 5, bn, createRng(3));
      net.hidden[0].gamma = net.hidden[0].gamma.map((_, i) => 0.7 + 0.1 * i);
      const rng = createRng(9);
      const X = Array.from({ length: 6 }, () => [rng.normal(), rng.normal()]);
      const y = [0, 1, 1, 0, 1, 0];
      const { grads } = backwardBatch(net, X, y);
      const f = () => bce(forwardBatch(net, X, "train").logits, y);
      const h = 1e-5;
      const check = (arr: number[], g: number[], k: number) => {
        const old = arr[k];
        arr[k] = old + h;
        const up = f();
        arr[k] = old - h;
        const dn = f();
        arr[k] = old;
        expect(g[k], bn ? "bn" : "plain").toBeCloseTo((up - dn) / (2 * h), 5);
      };
      for (const k of [0, 3, 7]) check(net.hidden[0].W, grads.hidden[0].W, k);
      for (const k of [1, 4]) check(net.hidden[1].W, grads.hidden[1].W, k);
      if (bn) for (const k of [0, 2]) check(net.hidden[0].gamma, grads.hidden[0].gamma, k);
      for (const k of [0, 2]) check(net.out.W, grads.out.W, k);
    }
  });
  it("trains moons with batch norm", async () => {
    const { trainBnNet } = await import("./bnnet");
    const train = makeClassification2D("moons", { n: 120, noise: 0.15, seed: 5 });
    const test = makeClassification2D("moons", { n: 200, noise: 0.15, seed: 9 });
    const log = trainBnNet(train, test, { depth: 2, width: 12, bn: true, lr: 0.3, batch: 16, epochs: 30, seed: 1 });
    expect(log.testAcc).toBeGreaterThan(0.85);
  });
});

describe("vaeOptimum", () => {
  it("matches a brute-force search and collapses at β ≥ 1/σ²", async () => {
    const { vaeOptimum, vaeLoss } = await import("./vaetheory");
    for (const [beta, s2] of [[0.5, 0.2], [2, 0.1], [0.05, 1]] as const) {
      const o = vaeOptimum(beta, s2);
      const best = vaeLoss(o.a, o.s, o.b, beta, s2);
      for (let i = 0; i < 400; i++) {
        const a = (i % 20) * 0.15;
        const s = 0.05 + Math.floor(i / 20) * 0.06;
        const b = a / (a * a + s * s || 1);
        expect(vaeLoss(a, s, b, beta, s2)).toBeGreaterThanOrEqual(best - 1e-9);
      }
      expect(o.distortion).toBeCloseTo(Math.exp(-2 * o.rate), 12);
    }
    expect(vaeOptimum(10, 0.2).collapsed).toBe(true);
    expect(vaeOptimum(4.9, 0.2).collapsed).toBe(false);
  });
});
