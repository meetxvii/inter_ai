"use client";

/**
 * Mini-interactives for explain.mdx: play tic-tac-toe against exact minimax
 * (with optional hints showing each move's minimax value), and count how many
 * positions plain minimax vs alpha-beta (with and without good move order) examine.
 * Ink only: win/draw/loss are spelled out, not colour-coded.
 */
import { useMemo, useState } from "react";
import { ExplainFigure } from "@/components/explain/ExplainFigure";
import { Bars, Choice, Readout, Side, Split, Story } from "@/components/explain/widgets";
import { type Board, PUZZLES, emptyBoard, fromString, legalMoves, play, toMove, winner } from "@/lib/games/tictactoe";
import { bestMove, moveValues, search } from "./algo";

function BoardView({ b, onMove, hints, label }: { b: Board; onMove?: (i: number) => void; hints?: (number | null)[]; label: string }) {
  return (
    <div className="grid aspect-square w-full max-w-[18rem] grid-cols-3 gap-1.5" role="grid" aria-label={label}>
      {b.map((c, i) => {
        const v = hints?.[i];
        const can = !!onMove && c === "" && !winner(b);
        return (
          <button
            key={i}
            type="button"
            disabled={!can}
            onClick={() => onMove?.(i)}
            className="flex flex-col items-center justify-center rounded-[4px] border border-rule bg-raised text-3xl font-bold disabled:cursor-default"
            aria-label={c ? `${c} in square ${i + 1}` : `Empty square ${i + 1}${v != null ? `, ${v > 0 ? "wins" : v < 0 ? "loses" : "draws"}` : ""}`}
          >
            {c}
            {!c && v != null && <span className="text-[11px] font-semibold text-ink-soft">{v > 0 ? "win" : v < 0 ? "lose" : "draw"}</span>}
          </button>
        );
      })}
    </div>
  );
}

/* ------------------------------------------------------------------ 1 */

/** You play X against a minimax O. */
export function PlayPerfectOpponent() {
  const [b, setB] = useState<Board>(emptyBoard);
  const [hints, setHints] = useState(false);
  const w = winner(b);
  const yourTurn = !w && toMove(b) === "X";
  const vals = useMemo(() => (hints && yourTurn ? moveValues(b) : undefined), [b, hints, yourTurn]);
  const move = (i: number) => {
    if (!yourTurn) return;
    let nb = play(b, i);
    if (!winner(nb)) {
      const reply = bestMove(nb);
      if (reply !== null) nb = play(nb, reply);
    }
    setB(nb);
  };
  return (
    <ExplainFigure title="Play against a perfect opponent" tryThis="Try to beat it. Then switch on the hints: they show where each of your moves leads if both sides play perfectly from there.">
      <Split ratio="1fr_1fr">
        <BoardView b={b} onMove={move} hints={vals} label="Tic-tac-toe board; you are X" />
        <Side>
          <label className="flex items-center gap-2 text-sm font-semibold text-ink-soft">
            <input type="checkbox" checked={hints} onChange={(e) => setHints(e.target.checked)} className="size-4 accent-[var(--ink)]" />
            Show what each move leads to
          </label>
          <Readout items={[{ label: "Result", value: w === "draw" ? "Draw" : w === "X" ? "You won!" : w === "O" ? "The computer won" : yourTurn ? "Your move (X)" : "…" }]} />
          <button type="button" className="btn self-start" onClick={() => setB(emptyBoard())}>
            New game
          </button>
          <Story minLines={7}>
            {w === "O"
              ? "You made a move that let O force a win, and minimax never misses a forced win."
              : w === "draw"
                ? "A draw: the best anyone can do against perfect play. Tic-tac-toe is a draw if both sides play well."
                : hints
                  ? "“Win”, “draw” and “lose” are minimax values: the result if both sides play perfectly after this move. The computer computes this for every move it considers, by searching every possible continuation to the end."
                  : "The computer (O) looks at every possible continuation of the game to the very end and picks the move that is best for it, assuming you also play your best."}
          </Story>
        </Side>
      </Split>
    </ExplainFigure>
  );
}

/* ------------------------------------------------------------------ 2 */

type PuzzleKey = keyof typeof PUZZLES;
const PUZZLE_KEYS = ["tricky", "fork", "block", "empty"] as const;

/** Positions examined to find the minimax value, with and without pruning. */
export function HowMuchPruningSaves() {
  const [pk, setPk] = useState<PuzzleKey>("tricky");
  const b = fromString(PUZZLES[pk].board);
  const stats = useMemo(() => {
    const pos = fromString(PUZZLES[pk].board);
    return { minimax: search(pos, "minimax"), ab: search(pos, "alphabeta"), ordered: search(pos, "ordered") };
  }, [pk]);
  const fmt = (n: number) => n.toLocaleString("en-US");
  return (
    <ExplainFigure title="How many positions does it look at?" tryThis="Compare the three counts for each position. The empty board is the full game: about half a million positions for plain minimax.">
      <div className="mb-3">
        <Choice label="Position" options={PUZZLE_KEYS} value={pk as (typeof PUZZLE_KEYS)[number]} onChange={setPk} format={(k) => PUZZLES[k].name.replace(/:.*/, "")} />
      </div>
      <Split ratio="1fr_1fr">
        <div className="flex flex-col items-start gap-2">
          <BoardView b={b} label={`Position: ${PUZZLES[pk].name}`} />
          <p className="text-xs text-ink-faint">{PUZZLES[pk].name}. {legalMoves(b).length} empty squares.</p>
        </div>
        <Side>
          <Bars
            values={[stats.minimax.nodes, stats.ab.nodes, stats.ordered.nodes].map((n) => Math.log10(n))}
            labels={["minimax", "alpha-beta", "+ good order"]}
            format={(v) => fmt(Math.round(10 ** v))}
            caption="Positions examined (log scale)"
            height={7}
          />
          <Readout items={[{ label: "Same answer from all three", value: stats.minimax.value > 0 ? "win" : stats.minimax.value < 0 ? "loss" : "draw" }, { label: "Alpha-beta looked at", value: `${((stats.ab.nodes / stats.minimax.nodes) * 100).toFixed(1)}% as many` }]} />
          <Story minLines={5}>Alpha-beta gets exactly the same answer as plain minimax, but skips branches that provably can’t change it. Trying promising moves first (centre, then corners) often lets it skip even more, as on the empty board, but a fixed rule of thumb can also backfire in particular positions. Real engines order moves using what earlier, shallower searches found.</Story>
        </Side>
      </Split>
    </ExplainFigure>
  );
}
