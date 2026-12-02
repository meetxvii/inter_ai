import { describe, expect, it } from "vitest";
import { algo, bestMove, uct, type Params } from "./algo";

const runFor = (p: Partial<Params>, n: number) => {
  let s = algo.init({ board: "X.X.O....", c: 1.4, seed: 1, ...p });
  for (let i = 0; i < n && !algo.isDone!(s); i++) s = algo.step(s);
  return s;
};

describe("MCTS", () => {
  it("UCT balances average reward and an exploration bonus", () => {
    expect(uct(5, 10, 100, 0)).toBeCloseTo(0.5);
    expect(uct(5, 10, 100, 1.4)).toBeCloseTo(0.5 + 1.4 * Math.sqrt(Math.log(100) / 10));
  });

  it("root visits equal iterations; children's visits sum to the root's", () => {
    const s = runFor({}, 300);
    const root = s.nodes[0];
    expect(root.visits).toBe(300);
    expect(root.children.reduce((a, c) => a + s.nodes[c].visits, 0)).toBe(300);
  });

  it("finds the forced block and the immediate win", () => {
    expect(bestMove(runFor({ board: "X.X.O...." }, 2000))).toBe(1);
    expect(bestMove(runFor({ board: "XX.OO...." }, 800))).toBe(2);
  });
});
