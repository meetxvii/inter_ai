import { describe, expect, it } from "vitest";
import { leafCount } from "@/lib/ml/tree";
import { DEFAULTS, accuracy, algo, type Params } from "./algo";

const grow = (o: Partial<Params>) => {
  let s = algo.init({ ...DEFAULTS, ...o });
  while (!algo.isDone!(s)) s = algo.step(s);
  return s;
};

describe("decision tree playground algorithm", () => {
  it("adds exactly one split per step and never mutates the old tree", () => {
    const s0 = algo.init(DEFAULTS);
    const s1 = algo.step(s0);
    const s2 = algo.step(s1);
    expect(s0.tree.nodes).toHaveLength(1);
    expect(leafCount(s1.tree)).toBe(2);
    expect(leafCount(s2.tree)).toBe(3);
    expect(s1.lastSplit).toBe(0);
  });

  it("respects max depth", () => {
    const s = grow({ maxDepth: 3 });
    expect(Math.max(...s.tree.nodes.map((n) => n.depth))).toBeLessThanOrEqual(3);
  });

  it("deep, unconstrained trees overfit noisy data", () => {
    const deep = grow({ dataset: "moons", noise: 0.3, maxDepth: 10, minLeaf: 1 });
    const shallow = grow({ dataset: "moons", noise: 0.3, maxDepth: 3, minLeaf: 5 });
    expect(accuracy(deep.tree, deep.train)).toBeGreaterThan(0.97);
    expect(accuracy(deep.tree, deep.train) - accuracy(deep.tree, deep.test)).toBeGreaterThan(
      accuracy(shallow.tree, shallow.train) - accuracy(shallow.tree, shallow.test),
    );
  });

  it("solves XOR once it has two levels", () => {
    expect(accuracy(grow({ dataset: "xor", noise: 0, maxDepth: 4 }).tree, grow({ dataset: "xor", noise: 0, maxDepth: 4 }).test)).toBeGreaterThan(0.9);
  });
});
