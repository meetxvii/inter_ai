/**
 * Shared gridworld for MDP / Q-learning / policy-gradient playgrounds.
 * Cells: "." empty, "#" wall, "G" goal (+1, terminal), "X" pit (−1, terminal), "S" start.
 * Actions 0..3 = up, right, down, left. With `slip`, the move goes sideways
 * (each perpendicular direction with slip/2).
 */
import type { Rng } from "@/lib/engine/random";

export const ACTIONS = ["↑", "→", "↓", "←"] as const;
const DR = [-1, 0, 1, 0];
const DC = [0, 1, 0, -1];

export interface Grid {
  rows: number;
  cols: number;
  cells: string[]; // row-major
  stepCost: number;
}

export const LAYOUTS: Record<string, { name: string; map: string[] }> = {
  classic: { name: "Classic 4×3", map: ["...G", ".#.X", "S..."] },
  cliff: { name: "Cliff walk", map: ["......", "......", "SXXXXG"] },
  maze: { name: "Small maze", map: ["S.#....", ".##.##.", "....#..", ".##...#", "...#..G"] },
};

export function makeGrid(layout: keyof typeof LAYOUTS, stepCost = -0.04): Grid {
  const map = LAYOUTS[layout].map;
  return { rows: map.length, cols: map[0].length, cells: map.join("").split(""), stepCost };
}

export const isTerminal = (g: Grid, s: number) => g.cells[s] === "G" || g.cells[s] === "X";
export const isWall = (g: Grid, s: number) => g.cells[s] === "#";
export const startState = (g: Grid) => Math.max(0, g.cells.indexOf("S"));
export const reward = (g: Grid, s: number) => (g.cells[s] === "G" ? 1 : g.cells[s] === "X" ? -1 : g.stepCost);

export function move(g: Grid, s: number, a: number): number {
  const r = Math.floor(s / g.cols) + DR[a];
  const c = (s % g.cols) + DC[a];
  if (r < 0 || r >= g.rows || c < 0 || c >= g.cols) return s;
  const n = r * g.cols + c;
  return isWall(g, n) ? s : n;
}

/** [probability, next state] for taking action a in s. */
export function transitions(g: Grid, s: number, a: number, slip: number): [number, number][] {
  if (slip === 0) return [[1, move(g, s, a)]];
  return [
    [1 - slip, move(g, s, a)],
    [slip / 2, move(g, s, (a + 1) % 4)],
    [slip / 2, move(g, s, (a + 3) % 4)],
  ];
}

export function sample(g: Grid, s: number, a: number, slip: number, rng: Rng): number {
  const u = rng.next();
  let acc = 0;
  for (const [p, n] of transitions(g, s, a, slip)) {
    acc += p;
    if (u < acc) return n;
  }
  return move(g, s, a);
}
