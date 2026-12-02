"use client";

/**
 * Mini-interactives for explain.mdx: judging moves by random playouts (and
 * where that misleads), then UCT tree search growing on the same position,
 * compared with the exact minimax answer.
 */
import { useEffect, useMemo, useState } from "react";
import { ExplainFigure } from "@/components/explain/ExplainFigure";
import { Choice, HBars, Range, Readout, Side, Split, Story } from "@/components/explain/widgets";
import { createRng } from "@/lib/engine/random";
import { moveValues } from "@/lib/games/minimax";
import { type Board, fromString, legalMoves, other, play, toMove, winner } from "@/lib/games/tictactoe";
import { DEFAULTS, type State, algo, bestMove, rootStats } from "./algo";

const POSITION = "X.X.O....";
const BOARD = fromString(POSITION);
const SQUARE = (i: number) => `square ${i + 1}`;

function MiniBoard({ b, highlight }: { b: Board; highlight?: number | null }) {
  return (
    <div className="grid aspect-square w-full max-w-[11rem] grid-cols-3 gap-1" aria-hidden="true">
      {b.map((c, i) => (
        <div key={i} className="flex items-center justify-center rounded-[3px] border bg-raised text-xl font-bold" style={{ borderColor: i === highlight ? "var(--ink)" : "var(--rule)", borderWidth: i === highlight ? 2 : 1 }}>
          {c || <span className="text-[10px] font-normal text-ink-faint">{i + 1}</span>}
        </div>
      ))}
    </div>
  );
}

/* ------------------------------------------------------------------ 1 */

const COUNTS = [5, 20, 100, 500, 2000];

/** Score each move by finishing the game at random many times. */
export function RandomPlayouts() {
  const [ci, setCi] = useState(1);
  const [seed, setSeed] = useState(1);
  const n = COUNTS[ci];
  const me = toMove(BOARD);
  const est = useMemo(() => {
    const rng = createRng(seed * 7 + n);
    return legalMoves(BOARD).map((m) => {
      let score = 0;
      for (let k = 0; k < n; k++) {
        let b = play(BOARD, m);
        while (!winner(b)) {
          const ms = legalMoves(b);
          b = play(b, ms[rng.int(ms.length)]);
        }
        const w = winner(b);
        score += w === "draw" ? 0.5 : w === me ? 1 : 0;
      }
      return { m, rate: score / n };
    });
  }, [n, seed, me]);
  const exact = useMemo(() => moveValues(BOARD), []);
  const top = est.reduce((a, b) => (b.rate > a.rate ? b : a), est[0]);
  return (
    <ExplainFigure title="Judging moves by playing randomly to the end" tryThis="Raise the number of random games. Does the best-looking move settle? Is it the move a person would play?">
      <Split ratio="1fr_1.2fr">
        <div className="flex flex-col items-start gap-2">
          <MiniBoard b={BOARD} highlight={top.m} />
          <p className="text-xs text-ink-faint">O to move. X threatens to complete the top row by playing square 2.</p>
        </div>
        <Side>
          <Range label="Random games per move:" value={ci} min={0} max={COUNTS.length - 1} onChange={setCi} format={(i) => String(COUNTS[i])} />
          <HBars
            rows={est.map((e) => ({ label: `${SQUARE(e.m)}${exact[e.m]! < 0 ? " (loses)" : exact[e.m]! === 0 ? " (draws)" : " (wins)"}`, value: e.rate, bold: e.m === top.m }))}
            max={1}
            format={(v) => `${(v * 100).toFixed(0)}%`}
          />
          <p className="text-xs text-ink-faint">Bars: O’s score from random games after each move. In brackets: the true result with perfect play.</p>
          <button type="button" className="btn self-start" onClick={() => setSeed(seed + 1)}>
            New random games
          </button>
          <Story minLines={4}>
            {top.m === 1
              ? "Random games point to square 2, the block, which is the only move that doesn’t lose. Here the averages got it right."
              : "Random games favour a move that actually loses. In random play X often fails to take its win, so moves that ignore the threat look fine. Averages of random games can mislead; a search that focuses on the opponent’s good replies fixes this."}
          </Story>
        </Side>
      </Split>
    </ExplainFigure>
  );
}

/* ------------------------------------------------------------------ 2 */

const TOTAL = 2000;
const PER_FRAME = 40;

/** UCT search on the same position, animated; compare its visits with the exact answer. */
export function TreeSearchGrows() {
  const [c, setC] = useState(1.4);
  const [run, setRun] = useState(0);
  return (
    <ExplainFigure title="Monte Carlo tree search, live" tryThis="Run it with the standard exploration setting, then with 0 (no exploration bonus) and with 4.">
      <div className="mb-3 flex flex-wrap items-center gap-3">
        <Choice label="Exploration constant c" options={[0, 1.4, 4] as const} value={c as 0 | 1.4 | 4} onChange={(v) => { setC(v); setRun(0); }} format={(v) => (v === 0 ? "c = 0 (greedy)" : v === 1.4 ? "c = 1.4 (standard)" : "c = 4 (curious)")} />
        <button type="button" className="btn btn-primary" onClick={() => setRun(run + 1)}>
          {run ? "Run again" : "Run search"}
        </button>
      </div>
      {run ? <Search key={`${c}-${run}`} c={c} seed={run} /> : <p className="text-sm text-ink-soft">Same position as above: O to move. The search will run {TOTAL} rounds of select, expand, play out at random, and update.</p>}
    </ExplainFigure>
  );
}

function Search({ c, seed }: { c: number; seed: number }) {
  const [s, setS] = useState<State>(() => algo.init({ ...DEFAULTS, board: POSITION, c, seed }));
  useEffect(() => {
    let cur = algo.init({ ...DEFAULTS, board: POSITION, c, seed });
    let raf = 0;
    const tick = () => {
      for (let i = 0; i < PER_FRAME && cur.iteration < TOTAL && !algo.isDone!(cur); i++) cur = algo.step(cur);
      setS(cur);
      if (cur.iteration < TOTAL && !algo.isDone!(cur)) raf = requestAnimationFrame(tick);
    };
    raf = requestAnimationFrame(tick);
    return () => cancelAnimationFrame(raf);
  }, [c, seed]);
  const stats = rootStats(s);
  const exact = moveValues(BOARD);
  const best = bestMove(s);
  const moves = legalMoves(BOARD);
  const maxVisits = Math.max(1, ...moves.map((m) => stats[m].visits));
  return (
    <Split ratio="1fr_1.2fr">
      <div className="flex flex-col items-start gap-2">
        <MiniBoard b={BOARD} highlight={best} />
        <Readout items={[{ label: "Rounds", value: `${s.iteration} / ${TOTAL}` }, { label: "Positions in the tree", value: String(s.nodes.length) }]} />
      </div>
      <Side>
        <p className="text-sm font-semibold">How often the search tried each move</p>
        <HBars rows={moves.map((m) => ({ label: `${SQUARE(m)}${exact[m]! < 0 ? " (loses)" : " (draws)"}`, value: stats[m].visits, bold: m === best }))} max={maxVisits} format={(v) => String(v)} />
        <Story minLines={5}>
          {s.iteration < 100
            ? "Early on, every move gets tried a few times."
            : c === 0
              ? `With no exploration bonus the search sticks with whichever move looked best early on. ${best === 1 ? "This time that happened to be the block." : "This time it locked onto a losing move."}`
              : c >= 4 && best === 1
                ? "A big exploration bonus keeps re-checking the weaker moves: it still picks the block, but spends far more of its effort on moves it already knows are bad."
                : best === 1
                ? "The search pours its effort into square 2, the block. Inside that branch it keeps finding good replies for X when O doesn’t block, so the other moves’ scores drop and they get fewer visits."
                : "Still exploring: the visit counts haven’t settled on the block yet."}
        </Story>
        <p className="text-xs text-ink-faint">Final choice = most-visited move. {other(toMove(BOARD))} replies are searched too, deeper in the tree.</p>
      </Side>
    </Split>
  );
}
