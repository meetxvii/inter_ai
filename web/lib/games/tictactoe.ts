/** Tic-tac-toe for the game-search pages. Board: 9 cells of "X" | "O" | "". X moves first. */
export type Cell = "X" | "O" | "";
export type Board = Cell[];

const LINES = [[0, 1, 2], [3, 4, 5], [6, 7, 8], [0, 3, 6], [1, 4, 7], [2, 5, 8], [0, 4, 8], [2, 4, 6]];

export const emptyBoard = (): Board => new Array(9).fill("");
export const fromString = (s: string): Board => s.split("").map((c) => (c === "X" || c === "O" ? c : "")) as Board;
export const toMove = (b: Board): "X" | "O" => (b.filter((c) => c === "X").length > b.filter((c) => c === "O").length ? "O" : "X");
export const other = (p: "X" | "O") => (p === "X" ? "O" : "X");
export const legalMoves = (b: Board) => b.flatMap((c, i) => (c === "" ? [i] : []));
export const play = (b: Board, i: number): Board => b.map((c, k) => (k === i ? toMove(b) : c)) as Board;

export function winner(b: Board): "X" | "O" | "draw" | null {
  for (const [a, c, d] of LINES) if (b[a] && b[a] === b[c] && b[a] === b[d]) return b[a] as "X" | "O";
  return b.every((c) => c !== "") ? "draw" : null;
}

export const PUZZLES = {
  empty: { name: "Empty board", board: "........." },
  win: { name: "X to move: win in one", board: "XX.OO...." },
  block: { name: "O to move: must block", board: "X.X.O...." },
  fork: { name: "X to move: set up a fork", board: "X.......O" },
  tricky: { name: "O to move after a corner", board: "X........" },
} as const;
