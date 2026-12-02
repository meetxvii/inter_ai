import { describe, expect, it } from "vitest";
import { makeClassification2D } from "@/lib/datasets/classification2d";
import { accuracy, knnProb, nearest } from "./algo";

describe("kNN", () => {
  const train = makeClassification2D("moons", { n: 200, noise: 0.15, seed: 3 });
  const test = makeClassification2D("moons", { n: 200, noise: 0.15, seed: 1003 });

  it("finds the same neighbours as a full sort", () => {
    const q = { x: 0.1, y: -0.2 };
    const brute = train
      .map((p, i) => ({ i, d: Math.hypot(p.x - q.x, p.y - q.y) }))
      .sort((a, b) => a.d - b.d)
      .slice(0, 7)
      .map((v) => v.i);
    expect(nearest(train, q.x, q.y, 7, "euclidean").map((n) => n.index)).toEqual(brute);
  });

  it("k = 1 memorises the training set; moderate k generalises", () => {
    expect(accuracy(train, train, { k: 1, metric: "euclidean", weighting: "uniform" })).toBe(1);
    expect(accuracy(train, test, { k: 9, metric: "euclidean", weighting: "uniform" })).toBeGreaterThan(0.9);
  });

  it("k = n predicts the majority everywhere", () => {
    const o = { k: train.length, metric: "euclidean" as const, weighting: "uniform" as const };
    const share = train.filter((p) => p.label === 1).length / train.length;
    expect(knnProb(train, -1.4, 1.4, o).p).toBeCloseTo(share);
    expect(knnProb(train, 1.4, -1.4, o).p).toBeCloseTo(share);
  });

  it("distance weighting lets a very close neighbour win", () => {
    const pts = [
      { x: 0, y: 0.01, label: 1 as const },
      { x: 0.5, y: 0, label: 0 as const },
      { x: -0.5, y: 0, label: 0 as const },
    ];
    expect(knnProb(pts, 0, 0, { k: 3, metric: "euclidean", weighting: "uniform" }).p).toBeLessThan(0.5);
    expect(knnProb(pts, 0, 0, { k: 3, metric: "euclidean", weighting: "distance" }).p).toBeGreaterThan(0.5);
  });
});
