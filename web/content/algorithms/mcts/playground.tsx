"use client";

import { useMemo, useState } from "react";
import { Note, PlaygroundFrame, PlaygroundLayout, Select, Slider, Stat, Stats } from "@/components/viz/Controls";
import { PlayerControls } from "@/components/viz/PlayerControls";
import { SeriesChart } from "@/components/viz/SeriesChart";
import { trailToArray } from "@/lib/engine/trail";
import { useStepper } from "@/lib/engine/useStepper";
import { bestMove as exactBest } from "@/lib/games/minimax";
import { PUZZLES, play, toMove, winner } from "@/lib/games/tictactoe";
import { usePalette } from "@/lib/viz/palette";
import { MAX_ITERATIONS, type Params, algo, bestMove, rootStats } from "./algo";

const keyOf = (b: string[]) => b.map((c) => c || ".").join("");

export default function Playground() {
  const [puzzle, setPuzzle] = useState<keyof typeof PUZZLES>("block");
  const [params, setParams] = useState<Params>({ board: PUZZLES.block.board, c: 1.4, seed: 1 });
  const run = useStepper(algo, params, { initialSpeed: 60 });
  const s = run.state;
  const palette = usePalette();
  const board = s.nodes[0].board;
  const stats = rootStats(s);
  const choice = bestMove(s);
  const truth = useMemo(() => (winner(board) ? null : exactBest(board)), [board]);
  const maxVisits = Math.max(1, ...stats.map((x) => x.visits));
  const trail = trailToArray(s.trail);
  const legal = board.flatMap((c, i) => (c === "" ? [i] : []));

  return (
    <PlaygroundFrame>
      <PlaygroundLayout
        settings={
          <>
            <Select label="Position" value={puzzle} options={Object.keys(PUZZLES) as (keyof typeof PUZZLES)[]} onChange={(p) => { setPuzzle(p); setParams((q) => ({ ...q, board: PUZZLES[p].board })); }} format={(p) => PUZZLES[p].name} />
            <Slider label="Exploration c" value={params.c} min={0.1} max={4} step={0.1} onChange={(c) => setParams((q) => ({ ...q, c }))} format={(v) => v.toFixed(1)} />
            <Select label="Seed" value={params.seed} options={[1, 2, 3, 4]} onChange={(seed) => setParams((q) => ({ ...q, seed }))} />
            <button className="btn" disabled={choice === null || winner(board) !== null} onClick={() => choice !== null && setParams((q) => ({ ...q, board: keyOf(play(board, choice)) }))}>
              Play MCTS’s move
            </button>
          </>
        }
        main={
          <>
            <div className="mx-auto grid max-w-[22rem] grid-cols-3 gap-1.5" role="grid" aria-label="Tic-tac-toe board with MCTS statistics">
              {board.map((c, i) => {
                const st = stats[i];
                return (
                  <div key={i} className={`relative flex aspect-square flex-col items-center justify-center overflow-hidden rounded-[4px] border-2 bg-raised ${i === choice ? "border-ink" : "border-rule"}`}>
                    {!c && st.visits > 0 && <div className="absolute inset-x-0 bottom-0 bg-fwd" style={{ height: `${(st.visits / maxVisits) * 100}%`, opacity: 0.18 }} />}
                    {c ? (
                      <span className="text-5xl font-extrabold">{c}</span>
                    ) : (
                      <>
                        <span className="relative text-lg font-bold">{st.visits}</span>
                        <span className="relative text-xs text-ink-soft">{st.visits ? `${(st.rate * 100).toFixed(0)}% for ${toMove(board)}` : "untried"}</span>
                      </>
                    )}
                  </div>
                );
              })}
            </div>
            <Note>Big number: visits. Small: share of playouts {toMove(board)} won (draws count half). Fill height ∝ visits. The ink-bordered square is MCTS’s current choice.</Note>
          </>
        }
        side={
          <>
            <p className="text-sm leading-relaxed text-ink-soft" aria-live="polite">
              {s.last ? <>Last iteration went {s.last.path.length - 1} level{s.last.path.length === 2 ? "" : "s"} deep, then a random playout ended in <span className="font-semibold text-ink">{s.last.result === "draw" ? "a draw" : `a win for ${s.last.result}`}</span>.</> : "Press Play: each step runs select → expand → simulate → backpropagate once."}
            </p>
            <SeriesChart
              series={legal.map((cell, k) => ({ label: `Square ${cell + 1}`, data: trail.map((t) => ({ x: t.iteration, y: t.visits[cell] })), color: cell === truth ? "var(--ink)" : palette.categorical[k % palette.categorical.length], dash: cell === truth ? undefined : "3 3" }))}
              height={140}
              xLabel="iteration (solid: the exact best move)"
              label="Visits per move over iterations"
            />
            <Stats>
              <Stat label="Iterations" value={`${s.iteration} / ${MAX_ITERATIONS}`} />
              <Stat label="Tree size" value={String(s.nodes.length)} />
              <Stat label="Matches minimax?" value={choice === null || truth === null ? "–" : choice === truth ? "Yes" : "Not yet"} />
            </Stats>
          </>
        }
        transport={<PlayerControls run={run} stepLabel="Iteration" />}
      />
    </PlaygroundFrame>
  );
}
