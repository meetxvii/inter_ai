/** UCT Monte Carlo tree search for tic-tac-toe. One step = one select/expand/simulate/backpropagate iteration. */
import { createRng } from "@/lib/engine/random";
import { pushTrail, type Trail } from "@/lib/engine/trail";
import type { StepAlgorithm } from "@/lib/engine/types";
import { legalMoves, other, play, toMove, winner, type Board } from "@/lib/games/tictactoe";

export interface Node {
  board: Board;
  parent: number;
  move: number;
  children: number[];
  untried: number[];
  visits: number;
  /** Wins (draw = ½) for the player who made `move`. */
  wins: number;
}

export interface Params {
  board: string;
  c: number;
  seed: number;
}

export interface State {
  params: Params;
  nodes: Node[];
  iteration: number;
  rngState: number;
  last: { path: number[]; result: string } | null;
  trail: Trail<{ iteration: number; visits: number[] }> | null;
}

export const MAX_ITERATIONS = 3000;
export const DEFAULTS: Params = { board: "X.X.O....", c: 1.4, seed: 1 };

export const uct = (wins: number, visits: number, parentVisits: number, c: number) => wins / visits + c * Math.sqrt(Math.log(parentVisits) / visits);

const fromKey = (s: string): Board => s.split("").map((ch) => (ch === "X" || ch === "O" ? ch : "")) as Board;

export const algo: StepAlgorithm<Params, State> = {
  init(params) {
    const board = fromKey(params.board);
    const root: Node = { board, parent: -1, move: -1, children: [], untried: winner(board) ? [] : legalMoves(board), visits: 0, wins: 0 };
    return { params, nodes: [root], iteration: 0, rngState: createRng(params.seed).state, last: null, trail: null };
  },
  step(s) {
    const rng = createRng(s.rngState);
    const nodes = s.nodes.slice();
    const touch = (i: number) => (nodes[i] = { ...nodes[i], children: nodes[i].children.slice(), untried: nodes[i].untried.slice() });
    // 1. select
    let i = 0;
    const path = [0];
    while (nodes[i].untried.length === 0 && nodes[i].children.length > 0) {
      const parent = nodes[i];
      i = parent.children.reduce((best, ch) => (uct(nodes[ch].wins, nodes[ch].visits, parent.visits, s.params.c) > uct(nodes[best].wins, nodes[best].visits, parent.visits, s.params.c) ? ch : best), parent.children[0]);
      path.push(i);
    }
    // 2. expand
    if (nodes[i].untried.length > 0) {
      touch(i);
      const m = nodes[i].untried.splice(rng.int(nodes[i].untried.length), 1)[0];
      const board = play(nodes[i].board, m);
      nodes.push({ board, parent: i, move: m, children: [], untried: winner(board) ? [] : legalMoves(board), visits: 0, wins: 0 });
      nodes[i].children.push(nodes.length - 1);
      i = nodes.length - 1;
      path.push(i);
    }
    // 3. simulate
    let b = nodes[i].board;
    while (!winner(b)) {
      const moves = legalMoves(b);
      b = play(b, moves[rng.int(moves.length)]);
    }
    const result = winner(b)!;
    // 4. backpropagate
    for (let k = i; k !== -1; k = nodes[k].parent) {
      touch(k);
      const mover = other(toMove(nodes[k].board));
      nodes[k].visits += 1;
      nodes[k].wins += result === "draw" ? 0.5 : result === mover ? 1 : 0;
    }
    const iteration = s.iteration + 1;
    const root = nodes[0];
    const visits = Array.from({ length: 9 }, (_, cell) => {
      const ch = root.children.find((c) => nodes[c].move === cell);
      return ch === undefined ? 0 : nodes[ch].visits;
    });
    return { ...s, nodes, iteration, rngState: rng.state, last: { path, result }, trail: iteration % 10 === 0 ? pushTrail(s.trail, { iteration, visits }) : s.trail };
  },
  isDone: (s) => s.iteration >= MAX_ITERATIONS || s.nodes[0].untried.length + s.nodes[0].children.length === 0,
};

/** Root move with the most visits. */
export function bestMove(s: State): number | null {
  const root = s.nodes[0];
  if (!root.children.length) return null;
  return s.nodes[root.children.reduce((b, c) => (s.nodes[c].visits > s.nodes[b].visits ? c : b), root.children[0])].move;
}

export function rootStats(s: State): { visits: number; rate: number }[] {
  return Array.from({ length: 9 }, (_, cell) => {
    const ch = s.nodes[0].children.find((c) => s.nodes[c].move === cell);
    if (ch === undefined) return { visits: 0, rate: NaN };
    const n = s.nodes[ch];
    return { visits: n.visits, rate: n.wins / n.visits };
  });
}
