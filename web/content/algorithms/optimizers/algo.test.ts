import { describe, expect, it } from "vitest";
import { SURFACES, algo, update, type Params } from "./algo";

const run = (o: Partial<Params>, steps = 100) => {
  let s = algo.init({ surface: "ravine", lr: 0.1, noise: 0, seed: 1, ...o });
  for (let i = 0; i < steps; i++) s = algo.step(s);
  return s;
};
const lossOf = (s: ReturnType<typeof run>, o: keyof ReturnType<typeof run>["runners"]) => SURFACES[s.params.surface].f(...s.runners[o].p);

describe("optimizers", () => {
  it("momentum beats plain SGD in the ravine", () => {
    const s = run({}, 100);
    expect(lossOf(s, "momentum")).toBeLessThan(lossOf(s, "sgd"));
  });

  it("everyone makes progress in the round bowl", () => {
    const s = run({ surface: "bowl" }, 200);
    for (const o of ["sgd", "momentum", "nesterov", "rmsprop", "adam"] as const) expect(lossOf(s, o)).toBeLessThan(0.05);
  });

  it("Adam's first step has size ≈ lr in each coordinate (bias correction)", () => {
    const r = { p: [1, 1] as [number, number], m: [0, 0] as [number, number], v: [0, 0] as [number, number], diverged: false, trail: null as never };
    const next = update("adam", r, [100, 0.001], 0.1, 1, SURFACES.bowl.g);
    expect(1 - next.p[0]).toBeCloseTo(0.1, 4);
    expect(1 - next.p[1]).toBeCloseTo(0.1, 2);
  });

  it("too large a learning rate makes SGD diverge and freezes it", () => {
    const s = run({ lr: 0.6 }, 50);
    expect(s.runners.sgd.diverged).toBe(true);
  });
});
