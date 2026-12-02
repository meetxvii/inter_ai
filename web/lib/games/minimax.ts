/** Exact minimax / alpha-beta for tic-tac-toe, with node counting. Values are from the perspective of the player to move: +1 win, 0 draw, −1 loss. */
import { legalMoves, play, toMove, winner, type Board } from "@/lib/games/tictactoe";

export interface SearchStats {
  value: number;
  nodes: number;
}

function negamax(b: Board, alpha: number, beta: number, prune: boolean, order: boolean, counter: { n: number }): number {
  counter.n++;
  const w = winner(b);
  if (w) return w === "draw" ? 0 : w === toMove(b) ? 1 : -1;
  let moves = legalMoves(b);
  // Simple ordering: centre, corners, edges. (A real engine would use the previous search's best move.)
  if (order) moves = [...moves].sort((x, y) => rank(x) - rank(y));
  let best = -2;
  for (const m of moves) {
    const v = -negamax(play(b, m), -beta, -alpha, prune, order, counter);
    if (v > best) best = v;
    if (v > alpha) alpha = v;
    if (prune && alpha >= beta) break;
  }
  return best === 0 ? 0 : best; // avoid −0 from negating a draw
}

const rank = (i: number) => (i === 4 ? 0 : [0, 2, 6, 8].includes(i) ? 1 : 2);

export function search(b: Board, mode: "minimax" | "alphabeta" | "ordered"): SearchStats {
  const counter = { n: 0 };
  const value = negamax(b, -2, 2, mode !== "minimax", mode === "ordered", counter);
  return { value, nodes: counter.n };
}

/** Value of each legal move for the player to move (−1 / 0 / +1); null for occupied cells. */
export function moveValues(b: Board): (number | null)[] {
  return b.map((c, i) => (c !== "" || winner(b) ? null : 0 - search(play(b, i), "alphabeta").value || 0));
}

export function bestMove(b: Board): number | null {
  const vals = moveValues(b);
  let best: number | null = null;
  vals.forEach((v, i) => {
    if (v !== null && (best === null || v > vals[best]! || (v === vals[best]! && rank(i) < rank(best)))) best = i;
  });
  return best;
}
