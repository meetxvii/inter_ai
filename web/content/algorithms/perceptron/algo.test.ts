import { describe, expect, it } from "vitest";
import { DEFAULTS, algo, score, type Params } from "./algo";

const run = (o: Partial<Params>) => {
  let s = algo.init({ ...DEFAULTS, ...o });
  while (!algo.isDone!(s)) s = algo.step(s);
  return s;
};

describe("perceptron", () => {
  it("updates only on mistakes, by lr·y·x", () => {
    const s0 = algo.init(DEFAULTS);
    const s1 = algo.step(s0); // w = 0 → every point is a 'mistake' (score 0)
    const p = s0.train[s0.order[0]];
    const y = p.label === 1 ? 1 : -1;
    expect(s1.w).toEqual([0.1 * y * p.x, 0.1 * y * p.y, 0.1 * y]);
    expect(s0.w).toEqual([0, 0, 0]);
  });

  it("converges on separable data with every point classified correctly", () => {
    const s = run({ noise: 0, dataset: "blobs" });
    expect(s.converged).toBe(true);
    s.train.forEach((p) => expect((p.label === 1 ? 1 : -1) * score(s.w, p.x, p.y)).toBeGreaterThan(0));
  });

  it("never converges on XOR", () => {
    const s = run({ dataset: "xor", noise: 0 });
    expect(s.converged).toBe(false);
    expect(s.epoch).toBe(50);
  });
});
