/** REINFORCE with a tabular softmax policy on the shared gridworld. One step = one full episode + update. */
import { createRng } from "@/lib/engine/random";
import { pushTrail, type Trail } from "@/lib/engine/trail";
import type { StepAlgorithm } from "@/lib/engine/types";
import { LAYOUTS, isTerminal, makeGrid, reward, sample, startState, type Grid } from "@/lib/rl/gridworld";

export interface Params {
  layout: keyof typeof LAYOUTS;
  lr: number;
  gamma: number;
  baseline: boolean;
  seed: number;
}

export interface State {
  params: Params;
  grid: Grid;
  theta: number[][];
  episode: number;
  lastPath: number[];
  lastReturn: number;
  avgReturn: number;
  rngState: number;
  trail: Trail<{ episode: number; ret: number }> | null;
}

export const MAX_EPISODES = 600;
export const MAX_STEPS = 60;
export const DEFAULTS: Params = { layout: "classic", lr: 0.3, gamma: 0.95, baseline: true, seed: 2 };

export function softmax(logits: number[]): number[] {
  const m = Math.max(...logits);
  const e = logits.map((v) => Math.exp(v - m));
  const z = e.reduce((a, b) => a + b, 0);
  return e.map((v) => v / z);
}

/** ∇_θ log π(a | s) for a softmax over θ[s]: one-hot(a) − π(·|s). */
export const gradLogPi = (logits: number[], a: number) => softmax(logits).map((p, k) => (k === a ? 1 : 0) - p);

export const algo: StepAlgorithm<Params, State> = {
  init(params) {
    const grid = makeGrid(params.layout, -0.04);
    return { params, grid, theta: grid.cells.map(() => [0, 0, 0, 0]), episode: 0, lastPath: [startState(grid)], lastReturn: 0, avgReturn: 0, rngState: createRng(params.seed).state, trail: null };
  },
  step(s) {
    const rng = createRng(s.rngState);
    const { grid: g, params: p } = s;
    const traj: { s: number; a: number; r: number }[] = [];
    let pos = startState(g);
    const path = [pos];
    for (let t = 0; t < MAX_STEPS; t++) {
      const probs = softmax(s.theta[pos]);
      let u = rng.next();
      let a = 0;
      while (a < 3 && u > probs[a]) u -= probs[a++];
      const next = sample(g, pos, a, 0, rng);
      traj.push({ s: pos, a, r: reward(g, next) });
      pos = next;
      path.push(pos);
      if (isTerminal(g, pos)) break;
    }
    const total = traj.reduce((acc, x) => acc + x.r, 0);
    const b = p.baseline ? s.avgReturn : 0;
    const theta = s.theta.map((row) => row.slice());
    let G = 0;
    for (let t = traj.length - 1; t >= 0; t--) {
      G = traj[t].r + p.gamma * G;
      const grad = gradLogPi(s.theta[traj[t].s], traj[t].a);
      for (let k = 0; k < 4; k++) theta[traj[t].s][k] += p.lr * (G - b) * grad[k];
    }
    const episode = s.episode + 1;
    return {
      ...s, theta, episode, lastPath: path, lastReturn: total,
      avgReturn: s.episode === 0 ? total : 0.95 * s.avgReturn + 0.05 * total,
      rngState: rng.state, trail: pushTrail(s.trail, { episode, ret: total }),
    };
  },
  isDone: (s) => s.episode >= MAX_EPISODES,
};
