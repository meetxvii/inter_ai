/** A* on a 4-connected grid. One step = pop and expand the lowest-f frontier cell. */
import type { StepAlgorithm } from "@/lib/engine/types";

export const COLS = 22;
export const ROWS = 14;
export const START = 2 * COLS + 2;
export const GOAL = 11 * COLS + 19;

export const HEURISTICS = { manhattan: "Manhattan", euclidean: "Euclidean", zero: "None (Dijkstra)", weighted: "Weighted ×3 (greedy-ish)" } as const;
export type Heuristic = keyof typeof HEURISTICS;

export const MAPS = { open: "Open field", wall: "Wall with a gap", maze: "Maze-ish" } as const;
export type MapName = keyof typeof MAPS;

export function presetWalls(map: MapName): boolean[] {
  const w = new Array(ROWS * COLS).fill(false);
  const set = (r: number, c: number) => (w[r * COLS + c] = true);
  if (map === "wall") for (let r = 0; r < ROWS - 3; r++) set(r, 11);
  if (map === "maze") {
    for (let r = 0; r < 10; r++) set(r, 6);
    for (let r = 4; r < ROWS; r++) set(r, 12);
    for (let c = 13; c < 20; c++) set(8, c);
    for (let r = 0; r < 6; r++) set(r, 16);
  }
  w[START] = false;
  w[GOAL] = false;
  return w;
}

export function h(kind: Heuristic, s: number): number {
  const dr = Math.abs(Math.floor(s / COLS) - Math.floor(GOAL / COLS));
  const dc = Math.abs((s % COLS) - (GOAL % COLS));
  switch (kind) {
    case "manhattan": return dr + dc;
    case "euclidean": return Math.hypot(dr, dc);
    case "zero": return 0;
    case "weighted": return 3 * (dr + dc);
  }
}

export interface Params {
  walls: boolean[];
  heuristic: Heuristic;
}

export interface State {
  params: Params;
  g: number[];
  cameFrom: number[];
  open: number[];
  closed: boolean[];
  current: number | null;
  expanded: number;
  path: number[] | null;
  exhausted: boolean;
}

export function neighbours(s: number, walls: boolean[]): number[] {
  const r = Math.floor(s / COLS);
  const c = s % COLS;
  const out: number[] = [];
  if (r > 0) out.push(s - COLS);
  if (c < COLS - 1) out.push(s + 1);
  if (r < ROWS - 1) out.push(s + COLS);
  if (c > 0) out.push(s - 1);
  return out.filter((n) => !walls[n]);
}

export const algo: StepAlgorithm<Params, State> = {
  init(params) {
    const g = new Array(ROWS * COLS).fill(Infinity);
    g[START] = 0;
    return { params, g, cameFrom: new Array(ROWS * COLS).fill(-1), open: [START], closed: new Array(ROWS * COLS).fill(false), current: null, expanded: 0, path: null, exhausted: false };
  },
  step(s) {
    if (s.open.length === 0) return { ...s, exhausted: true, current: null };
    const f = (n: number) => s.g[n] + h(s.params.heuristic, n);
    // lowest f; ties broken by lower h (prefer cells closer to the goal), then by index
    let bi = 0;
    for (let i = 1; i < s.open.length; i++) {
      const a = s.open[i];
      const b = s.open[bi];
      if (f(a) < f(b) - 1e-9 || (Math.abs(f(a) - f(b)) < 1e-9 && h(s.params.heuristic, a) < h(s.params.heuristic, b))) bi = i;
    }
    const current = s.open[bi];
    const open = s.open.filter((_, i) => i !== bi);
    const closed = s.closed.slice();
    closed[current] = true;
    if (current === GOAL) {
      const path = [GOAL];
      while (path[0] !== START) path.unshift(s.cameFrom[path[0]]);
      return { ...s, open, closed, current, expanded: s.expanded + 1, path };
    }
    const g = s.g.slice();
    const cameFrom = s.cameFrom.slice();
    for (const n of neighbours(current, s.params.walls)) {
      if (closed[n]) continue;
      if (g[current] + 1 < g[n]) {
        g[n] = g[current] + 1;
        cameFrom[n] = current;
        if (!open.includes(n)) open.push(n);
      }
    }
    return { ...s, g, cameFrom, open, closed, current, expanded: s.expanded + 1 };
  },
  isDone: (s) => s.path !== null || s.exhausted,
};

export function solve(params: Params): State {
  let s = algo.init(params);
  while (!algo.isDone!(s)) s = algo.step(s);
  return s;
}
