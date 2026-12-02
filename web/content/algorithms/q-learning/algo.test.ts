import { describe, expect, it } from "vitest";
import { DEFAULTS, algo, greedy, tdUpdate } from "./algo";

describe("Q-learning", () => {
  it("applies the TD update Q ← Q + α(r + γ max Q' − Q)", () => {
    const Q = [[0.5, 0, 0, 0], [0.2, 0.8, 0.1, 0]];
    expect(tdUpdate(Q, 0, 0, -0.04, 1, false, 0.5, 0.9)).toBeCloseTo(0.5 + 0.5 * (-0.04 + 0.9 * 0.8 - 0.5));
    expect(tdUpdate(Q, 0, 0, 1, 1, true, 0.5, 0.9)).toBeCloseTo(0.5 + 0.5 * (1 - 0.5));
  });

  it("learns a greedy policy that walks the cliff edge to the goal", () => {
    let s = algo.init(DEFAULTS);
    while (!algo.isDone!(s)) s = algo.step(s);
    const pi = greedy(s);
    const dr = [-6, 1, 6, -1];
    let pos = s.grid.cells.indexOf("S");
    const path = [pos];
    for (let i = 0; i < 30 && s.grid.cells[pos] !== "G"; i++) {
      pos += dr[pi[pos]!];
      path.push(pos);
    }
    expect(s.grid.cells[pos]).toBe("G");
    expect(path.length - 1).toBeLessThanOrEqual(7); // the optimal path hugs the edge
  });
});
