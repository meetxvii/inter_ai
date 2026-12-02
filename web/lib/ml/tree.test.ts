import { describe, expect, it } from "vitest";
import { createRng } from "@/lib/engine/random";
import { bestSplit, growFull, growStep, impurity, initTree, leafIntervals, nextOpenNode, predictTree, splitSegments } from "./tree";

describe("impurity", () => {
  it("gini and entropy peak at p = 0.5 and vanish when pure", () => {
    expect(impurity("gini", 5, 5, 10)).toBeCloseTo(0.5);
    expect(impurity("entropy", 5, 5, 10)).toBeCloseTo(1);
    expect(impurity("gini", 10, 10, 10)).toBe(0);
    expect(impurity("entropy", 0, 0, 10)).toBe(0);
  });
  it("mse is the variance", () => {
    // values 1, 2, 3 → variance 2/3
    expect(impurity("mse", 6, 14, 3)).toBeCloseTo(2 / 3);
  });
});

describe("bestSplit", () => {
  it("finds the clean threshold on the informative feature", () => {
    const pts = [-0.9, -0.5, -0.2, 0.3, 0.6, 0.8].map((x, i) => ({ x, y: (i * 37) % 5 }));
    const targets = [0, 0, 0, 1, 1, 1];
    const s = bestSplit(pts, targets, [0, 1, 2, 3, 4, 5], { criterion: "gini", maxDepth: 3, minLeaf: 1 }, [0, 1]);
    expect(s?.feature).toBe(0);
    expect(s?.threshold).toBeCloseTo(0.05);
    expect(s?.gain).toBeCloseTo(0.5);
  });
});

describe("growth", () => {
  const rng = createRng(4);
  const pts = Array.from({ length: 80 }, () => ({ x: rng.next() * 2 - 1, y: rng.next() * 2 - 1 }));
  const targets = pts.map((p) => (p.x * p.y > 0 ? 1 : 0));
  const all = pts.map((_, i) => i);

  it("grows one split per step without mutating the previous tree", () => {
    const t0 = initTree(pts, targets, all, { criterion: "gini", maxDepth: 4, minLeaf: 1 });
    const t1 = growStep(t0, pts, targets);
    expect(t0.nodes).toHaveLength(1);
    expect(t1.nodes).toHaveLength(3);
    expect(t0.nodes[0].split).toBeUndefined();
  });

  it("a deep enough tree fits XOR perfectly", () => {
    const tree = growFull(pts, targets, all, { criterion: "entropy", maxDepth: 8, minLeaf: 1 });
    expect(nextOpenNode(tree)).toBe(-1);
    const acc = pts.filter((p, i) => Math.round(predictTree(tree, p.x, p.y)) === targets[i]).length / pts.length;
    expect(acc).toBe(1);
    expect(splitSegments(tree, [-1.5, 1.5, -1.5, 1.5]).length).toBe(tree.nodes.filter((n) => n.split).length);
  });

  it("regression leaves are means and tile the x range", () => {
    const xs = Array.from({ length: 40 }, (_, i) => ({ x: -1 + i / 20, y: 0 }));
    const ys = xs.map((p) => (p.x < 0 ? -1 : 2));
    const tree = growFull(xs, ys, xs.map((_, i) => i), { criterion: "mse", maxDepth: 1, minLeaf: 1 });
    expect(predictTree(tree, -0.5, 0)).toBeCloseTo(-1);
    expect(predictTree(tree, 0.5, 0)).toBeCloseTo(2);
    const pieces = leafIntervals(tree, -1, 1);
    expect(pieces).toHaveLength(2);
    expect(pieces[0].x0).toBe(-1);
    expect(pieces[1].x1).toBe(1);
  });
});
