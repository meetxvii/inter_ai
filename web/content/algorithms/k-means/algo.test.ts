import { describe, expect, it } from "vitest";
import { DEFAULTS, algo, runToEnd } from "./algo";

describe("k-means", () => {
  it("inertia never increases, step to step", () => {
    let s = algo.init({ ...DEFAULTS, dataset: "blobs5", k: 5 });
    let prev = Infinity;
    while (!algo.isDone!(s)) {
      s = algo.step(s);
      expect(s.inertia).toBeLessThanOrEqual(prev + 1e-9);
      prev = s.inertia;
    }
  });

  it("the update step moves each centroid to the mean of its points", () => {
    const s = algo.step(algo.step(algo.init(DEFAULTS)));
    s.centroids.forEach((c, j) => {
      const members = s.data.filter((_, i) => s.assign[i] === j);
      expect(c.x).toBeCloseTo(members.reduce((a, p) => a + p.x, 0) / members.length);
    });
  });

  it("k-means++ recovers well-separated blobs", () => {
    for (const seed of [1, 2, 3, 4, 5]) {
      const s = runToEnd({ dataset: "blobs3", k: 3, init: "plusplus", seed });
      // every true group maps to a single cluster
      for (const g of [0, 1, 2]) {
        const labels = new Set(s.data.flatMap((p, i) => (p.truth === g ? [s.assign[i]] : [])));
        expect(labels.size).toBe(1);
      }
    }
  });

  it("final inertia falls as k grows (why inertia alone can't choose k)", () => {
    const inertias = [1, 2, 3, 4, 5].map((k) => runToEnd({ dataset: "blobs3", k, init: "plusplus", seed: 1 }).inertia);
    for (let i = 1; i < inertias.length; i++) expect(inertias[i]).toBeLessThan(inertias[i - 1]);
  });
});
