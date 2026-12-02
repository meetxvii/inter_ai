import { describe, expect, it } from "vitest";
import { algo, greedyPolicy, type Params } from "./algo";

const solve = (p: Params) => {
  let s = algo.init(p);
  while (!algo.isDone!(s)) s = algo.step(s);
  return s;
};

describe("value iteration", () => {
  it("reproduces the textbook 4×3 values (γ = 1, slip 0.2, step −0.04)", () => {
    // Russell & Norvig give the step reward for *being in* a square (start = 0.705, top-left 0.812,
    // next to goal 0.918). Here it's received on *entering* the next square, so every value is
    // exactly one step reward (0.04) higher. Same optimal policy.
    const s = solve({ layout: "classic", gamma: 1, slip: 0.2, stepCost: -0.04 });
    expect(s.V[2 * 4 + 0] - 0.04).toBeCloseTo(0.705, 2); // start
    expect(s.V[0] - 0.04).toBeCloseTo(0.812, 2); // top-left
    expect(s.V[2] - 0.04).toBeCloseTo(0.918, 2); // next to the goal
  });

  it("each sweep shrinks the change by at least γ (contraction)", () => {
    let s = algo.init({ layout: "maze", gamma: 0.9, slip: 0.2, stepCost: -0.04 });
    s = algo.step(algo.step(s));
    for (let i = 0; i < 20; i++) {
      const next = algo.step(s);
      expect(next.delta).toBeLessThanOrEqual(0.9 * s.delta + 1e-12);
      s = next;
    }
  });

  it("the greedy policy from the start walks to the goal on the maze", () => {
    const s = solve({ layout: "maze", gamma: 0.95, slip: 0, stepCost: -0.04 });
    const pi = greedyPolicy(s.grid, s.V, 0, 0.95);
    const dr = [-7, 1, 7, -1];
    let pos = s.grid.cells.indexOf("S");
    for (let i = 0; i < 40 && s.grid.cells[pos] !== "G"; i++) pos += dr[pi[pos]!];
    expect(s.grid.cells[pos]).toBe("G");
  });
});
