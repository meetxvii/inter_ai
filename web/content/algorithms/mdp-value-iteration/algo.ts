/** Value iteration on the shared gridworld. One step = one synchronous Bellman sweep. */
import type { StepAlgorithm } from "@/lib/engine/types";
import { pushTrail, type Trail } from "@/lib/engine/trail";
import { LAYOUTS, isTerminal, isWall, makeGrid, reward, transitions, type Grid } from "@/lib/rl/gridworld";

export interface Params {
  layout: keyof typeof LAYOUTS;
  gamma: number;
  slip: number;
  stepCost: number;
}

export interface State {
  params: Params;
  grid: Grid;
  V: number[];
  sweep: number;
  delta: number;
  trail: Trail<{ sweep: number; delta: number }> | null;
}

export const TOL = 1e-4;
export const DEFAULTS: Params = { layout: "classic", gamma: 0.9, slip: 0.2, stepCost: -0.04 };

/** Expected return of taking a in s under V: entering a terminal ends the episode with its reward. */
export function qValue(g: Grid, V: number[], s: number, a: number, slip: number, gamma: number): number {
  return transitions(g, s, a, slip).reduce((acc, [p, n]) => acc + p * (reward(g, n) + (isTerminal(g, n) ? 0 : gamma * V[n])), 0);
}

export function greedyPolicy(g: Grid, V: number[], slip: number, gamma: number): (number | null)[] {
  return g.cells.map((_, s) => {
    if (isWall(g, s) || isTerminal(g, s)) return null;
    let best = 0;
    for (let a = 1; a < 4; a++) if (qValue(g, V, s, a, slip, gamma) > qValue(g, V, s, best, slip, gamma) + 1e-12) best = a;
    return best;
  });
}

export const algo: StepAlgorithm<Params, State> = {
  init(params) {
    const grid = makeGrid(params.layout, params.stepCost);
    return { params, grid, V: grid.cells.map(() => 0), sweep: 0, delta: Infinity, trail: null };
  },
  step(s) {
    const { grid: g } = s;
    const V = g.cells.map((_, i) => {
      if (isWall(g, i) || isTerminal(g, i)) return 0;
      let best = -Infinity;
      for (let a = 0; a < 4; a++) best = Math.max(best, qValue(g, s.V, i, a, s.params.slip, s.params.gamma));
      return best;
    });
    const delta = Math.max(...V.map((v, i) => Math.abs(v - s.V[i])));
    const sweep = s.sweep + 1;
    return { ...s, V, sweep, delta, trail: pushTrail(s.trail, { sweep, delta }) };
  },
  isDone: (s) => s.delta < TOL || s.sweep >= 500,
};
