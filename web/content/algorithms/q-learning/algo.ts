/** Tabular Q-learning on the shared gridworld. One step = one ε-greedy action and one TD update. */
import { createRng } from "@/lib/engine/random";
import { pushTrail, type Trail } from "@/lib/engine/trail";
import type { StepAlgorithm } from "@/lib/engine/types";
import { LAYOUTS, isTerminal, isWall, makeGrid, reward, sample, startState, type Grid } from "@/lib/rl/gridworld";

export interface Params {
  layout: keyof typeof LAYOUTS;
  alpha: number;
  gamma: number;
  epsilon: number;
  slip: number;
  seed: number;
}

export interface State {
  params: Params;
  grid: Grid;
  Q: number[][];
  visited: boolean[];
  agent: number;
  path: number[];
  episode: number;
  episodeReturn: number;
  t: number;
  steps: number;
  rngState: number;
  trail: Trail<{ episode: number; ret: number }> | null;
}

export const MAX_EPISODE_STEPS = 100;
export const MAX_EPISODES = 400;
export const DEFAULTS: Params = { layout: "cliff", alpha: 0.5, gamma: 0.95, epsilon: 0.1, slip: 0, seed: 1 };

export const argmax = (q: number[]) => q.reduce((best, v, i) => (v > q[best] ? i : best), 0);

/** The Q-learning target and update for one transition. */
export function tdUpdate(Q: number[][], s: number, a: number, r: number, s2: number, terminal: boolean, alpha: number, gamma: number): number {
  const target = r + (terminal ? 0 : gamma * Math.max(...Q[s2]));
  return Q[s][a] + alpha * (target - Q[s][a]);
}

export const algo: StepAlgorithm<Params, State> = {
  init(params) {
    const grid = makeGrid(params.layout, -0.04);
    const start = startState(grid);
    return {
      params, grid, Q: grid.cells.map(() => [0, 0, 0, 0]), visited: grid.cells.map(() => false), agent: start, path: [start],
      episode: 0, episodeReturn: 0, t: 0, steps: 0, rngState: createRng(params.seed).state, trail: null,
    };
  },
  step(s) {
    const rng = createRng(s.rngState);
    const { grid: g, params: p } = s;
    const a = rng.next() < p.epsilon ? rng.int(4) : argmax(s.Q[s.agent]);
    const s2 = sample(g, s.agent, a, p.slip, rng);
    const r = reward(g, s2);
    const terminal = isTerminal(g, s2);
    const Q = s.Q.slice();
    Q[s.agent] = Q[s.agent].slice();
    Q[s.agent][a] = tdUpdate(s.Q, s.agent, a, r, s2, terminal, p.alpha, p.gamma);
    const visited = s.visited.slice();
    visited[s.agent] = true;
    const ret = s.episodeReturn + r;
    const t = s.t + 1;
    if (terminal || t >= MAX_EPISODE_STEPS) {
      const start = startState(g);
      return { ...s, Q, visited, agent: start, path: [start], episode: s.episode + 1, episodeReturn: 0, t: 0, steps: s.steps + 1, rngState: rng.state, trail: pushTrail(s.trail, { episode: s.episode + 1, ret }) };
    }
    return { ...s, Q, visited, agent: s2, path: [...s.path, s2], episodeReturn: ret, t, steps: s.steps + 1, rngState: rng.state };
  },
  isDone: (s) => s.episode >= MAX_EPISODES,
};

export const greedy = (s: State) => s.grid.cells.map((_, i) => (isWall(s.grid, i) || isTerminal(s.grid, i) || !s.visited[i] ? null : argmax(s.Q[i])));
