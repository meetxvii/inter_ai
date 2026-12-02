"use client";

import { useMemo, useState } from "react";
import { Note, PlaygroundFrame, PlaygroundLayout, Select, Stat, Stats } from "@/components/viz/Controls";
import { PUZZLES, fromString, play, toMove, winner, type Board } from "@/lib/games/tictactoe";
import { bestMove, moveValues, search } from "./algo";

const LABEL: Record<number, string> = { 1: "win", 0: "draw", [-1]: "loss" };

export default function Playground() {
  const [puzzle, setPuzzle] = useState<keyof typeof PUZZLES>("empty");
  const [history, setHistory] = useState<Board[]>([fromString(PUZZLES.empty.board)]);
  const board = history[history.length - 1];
  const result = winner(board);
  const values = useMemo(() => moveValues(board), [board]);
  const stats = useMemo(
    () => (result ? null : { plain: search(board, "minimax"), ab: search(board, "alphabeta"), ordered: search(board, "ordered") }),
    [board, result],
  );
  const push = (b: Board) => setHistory((h) => [...h, b]);
  const best = result ? null : bestMove(board);

  return (
    <PlaygroundFrame>
      <PlaygroundLayout
        settings={
          <>
            <Select label="Position" value={puzzle} options={Object.keys(PUZZLES) as (keyof typeof PUZZLES)[]} onChange={(p) => { setPuzzle(p); setHistory([fromString(PUZZLES[p].board)]); }} format={(p) => PUZZLES[p].name} />
            <button className="btn btn-primary" disabled={best === null} onClick={() => best !== null && push(play(board, best))}>
              Computer plays {toMove(board)}
            </button>
            <button className="btn" disabled={history.length === 1} onClick={() => setHistory((h) => h.slice(0, -1))}>
              Undo
            </button>
            <p className="col-span-2 text-xs leading-snug text-ink-faint lg:col-span-1">Click an empty square to play it yourself. Values update after every move.</p>
          </>
        }
        main={
          <>
            <div className="mx-auto grid max-w-[22rem] grid-cols-3 gap-1.5" role="grid" aria-label="Tic-tac-toe board">
              {board.map((c, i) => {
                const v = values[i];
                const tone = v === 1 ? "bg-[var(--fwd-wash)] border-fwd" : v === -1 ? "bg-[var(--bwd-wash)] border-bwd" : "border-rule";
                return (
                  <button
                    key={i}
                    className={`flex aspect-square flex-col items-center justify-center rounded-[4px] border-2 bg-raised ${c ? "border-rule" : tone} ${i === best ? "ring-2 ring-ink ring-offset-2 ring-offset-[var(--paper-raised)]" : ""}`}
                    disabled={c !== "" || result !== null}
                    onClick={() => push(play(board, i))}
                    aria-label={c ? `${c} at square ${i + 1}` : `Empty square ${i + 1}: ${v === null ? "" : LABEL[v]} for ${toMove(board)}`}
                  >
                    {c ? <span className="text-5xl font-extrabold">{c}</span> : v !== null && <span className={`text-sm font-semibold ${v === 1 ? "text-fwd" : v === -1 ? "text-bwd" : "text-ink-faint"}`}>{LABEL[v]}</span>}
                  </button>
                );
              })}
            </div>
            <Note>{result ? (result === "draw" ? "Game over: a draw, as perfect play always gives." : `Game over: ${result} wins.`) : `Each empty square shows the result for ${toMove(board)} if they play there and both sides then play perfectly. The ringed square is the computer's choice.`}</Note>
          </>
        }
        side={
          stats && (
            <>
              <table className="w-full text-sm">
                <caption className="rail-heading text-left">Positions searched to solve this position</caption>
                <tbody>
                  {[
                    ["Plain minimax", stats.plain.nodes],
                    ["Alpha-beta", stats.ab.nodes],
                    ["Alpha-beta + move ordering", stats.ordered.nodes],
                  ].map(([name, n]) => (
                    <tr key={name as string} className="border-t border-rule">
                      <td className="py-1">{name}</td>
                      <td className="text-right font-semibold">{(n as number).toLocaleString("en-US")}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
              <Stats>
                <Stat label="To move" value={toMove(board)} />
                <Stat label="Value" value={LABEL[stats.ab.value]} />
                <Stat label="Pruned away" value={`${(100 * (1 - stats.ordered.nodes / stats.plain.nodes)).toFixed(1)}%`} />
              </Stats>
              <Note>All three return the same value; pruning only skips positions that can’t change it.</Note>
            </>
          )
        }
      />
    </PlaygroundFrame>
  );
}
