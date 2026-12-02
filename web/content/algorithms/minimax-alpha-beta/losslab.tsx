"use client";

import { useMemo, useState } from "react";
import { LabFrame, LossMatrix, SeriesChips, XYPlot, lossColors, pct } from "@/components/losslab/common";
import { Note, Slider } from "@/components/viz/Controls";
import { emptyBoard, legalMoves, play, toMove, winner, type Board } from "@/lib/games/tictactoe";
import { usePalette } from "@/lib/viz/palette";

const LINES = [[0, 1, 2], [3, 4, 5], [6, 7, 8], [0, 3, 6], [1, 4, 7], [2, 5, 8], [0, 4, 8], [2, 4, 6]];
const EVALS = ["zero", "lines", "threats", "position", "random"] as const;
type Ev = (typeof EVALS)[number];
const NAMES: Record<Ev, string> = { zero: "Zero (treat as draw)", lines: "Open lines", threats: "Two-in-a-row threats", position: "Square weights", random: "Random noise" };
const MAX_DEPTH = 7;

/** Heuristic score in (−1, 1) from the perspective of the player to move. */
function evaluate(kind: Ev, b: Board): number {
  const me = toMove(b);
  const opp = me === "X" ? "O" : "X";
  switch (kind) {
    case "zero":
      return 0;
    case "lines": {
      let s = 0;
      for (const L of LINES) {
        const cells = L.map((i) => b[i]);
        if (!cells.includes(opp)) s++;
        if (!cells.includes(me)) s--;
      }
      return s / 9;
    }
    case "threats": {
      let s = 0;
      for (const L of LINES) {
        const cells = L.map((i) => b[i]);
        const empty = cells.filter((c) => c === "").length;
        if (empty === 1 && cells.filter((c) => c === me).length === 2) s += 2;
        if (empty === 1 && cells.filter((c) => c === opp).length === 2) s -= 1;
      }
      return Math.max(-0.95, Math.min(0.95, s / 5));
    }
    case "position": {
      const w = [2, 1, 2, 1, 3, 1, 2, 1, 2];
      return b.reduce((s, c, i) => s + (c === me ? w[i] : c === opp ? -w[i] : 0), 0) / 16;
    }
    case "random": {
      let h = 7;
      for (const c of b.join("|")) h = (h * 31 + c.charCodeAt(0)) >>> 0;
      return ((h % 1000) / 1000 - 0.5) * 1.8;
    }
  }
}

function terminalValue(b: Board): number | null {
  const w = winner(b);
  if (!w) return null;
  return w === "draw" ? 0 : w === toMove(b) ? 1 : -1;
}

function negamax(b: Board, depth: number, alpha: number, beta: number, ev: Ev, ctr: { n: number }): number {
  ctr.n++;
  const t = terminalValue(b);
  if (t !== null) return t;
  if (depth === 0) return evaluate(ev, b);
  let best = -2;
  for (const m of legalMoves(b)) {
    const v = -negamax(play(b, m), depth - 1, -beta, -alpha, ev, ctr);
    if (v > best) best = v;
    if (v > alpha) alpha = v;
    if (alpha >= beta) break;
  }
  return best;
}

const exactMemo = new Map<string, number>();
function exact(b: Board): number {
  const k = b.map((c) => c || ".").join("");
  const hit = exactMemo.get(k);
  if (hit !== undefined) return hit;
  const t = terminalValue(b);
  const v = t !== null ? t : Math.max(...legalMoves(b).map((m) => -exact(play(b, m))));
  exactMemo.set(k, v);
  return v;
}

/** Mid-game positions (3–5 pieces) where some legal moves are worse than others. */
export function testPositions(): Board[] {
  const seen = new Set<string>();
  const out: Board[] = [];
  const walk = (b: Board) => {
    const k = b.map((c) => c || ".").join("");
    if (seen.has(k) || winner(b)) return;
    seen.add(k);
    const n = b.filter((c) => c).length;
    if (n >= 3 && n <= 5) {
      const vals = legalMoves(b).map((m) => -exact(play(b, m)));
      if (new Set(vals).size > 1) out.push(b);
    }
    if (n < 5) for (const m of legalMoves(b)) walk(play(b, m));
  };
  walk(emptyBoard());
  return out.filter((_, i) => i % 6 === 0);
}

export function evaluateAll(ev: Ev, depth: number, positions: Board[]) {
  let optimal = 0;
  let blunders = 0;
  let nodes = 0;
  for (const b of positions) {
    const ctr = { n: 0 };
    let bestMove = -1;
    let bestVal = -Infinity;
    for (const m of legalMoves(b)) {
      const v = -negamax(play(b, m), depth - 1, -2, 2, ev, ctr);
      if (v > bestVal + 1e-12) {
        bestVal = v;
        bestMove = m;
      }
    }
    nodes += ctr.n;
    const truth = exact(b);
    const got = -exact(play(b, bestMove));
    if (got === truth) optimal++;
    else blunders++;
  }
  return { optimal: optimal / positions.length, blunders: blunders / positions.length, nodes: nodes / positions.length };
}

export default function LossLab() {
  const palette = usePalette();
  const colors = lossColors(palette);
  const [depth, setDepth] = useState(2);
  const [sel, setSel] = useState<Ev>("threats");
  const positions = useMemo(() => testPositions(), []);
  const sweep = useMemo(() => EVALS.map((ev) => Array.from({ length: MAX_DEPTH }, (_, d) => evaluateAll(ev, d + 1, positions))), [positions]);
  const rows = EVALS.map((e, i) => ({ id: e, label: NAMES[e], color: colors[i] }));

  return (
    <LabFrame title="Evaluation functions at the search horizon" subtitle={`Depth-limited alpha-beta on tic-tac-toe: when the search stops before the game ends, an evaluation function scores the position. Scored on ${positions.length} mid-game positions against exact game values.`}>
      <div className="flex flex-col gap-6">
        <div className="grid grid-cols-[minmax(0,1fr)] gap-6 lg:grid-cols-[13rem_minmax(0,1.3fr)_minmax(0,1fr)] lg:gap-8">
          <fieldset className="grid grid-cols-2 content-start gap-x-4 gap-y-3 lg:grid-cols-1">
            <legend className="sr-only">Settings</legend>
            <Slider label="Search depth (plies)" value={depth} min={1} max={MAX_DEPTH} step={1} onChange={setDepth} />
            <div className="col-span-2 lg:col-span-1">
              <SeriesChips items={rows} selected={sel} onSelect={(id) => setSel(id as Ev)} />
            </div>
          </fieldset>
          <div className="min-w-0">
            <h4 className="rail-heading">Share of positions where the chosen move is optimal</h4>
            <XYPlot
              series={sweep.map((s, i) => ({ id: EVALS[i], data: s.map((r, d) => ({ x: d + 1, y: r.optimal })), color: colors[i], width: EVALS[i] === sel ? 2.75 : 1.3 }))}
              points={[{ x: depth, y: sweep[EVALS.indexOf(sel)][depth - 1].optimal, color: colors[EVALS.indexOf(sel)] }]}
              xRange={[1, MAX_DEPTH]}
              yRange={[0.4, 1]}
              height={210}
              xLabel="depth"
              label="Optimal-move rate against search depth for each evaluation function"
            />
          </div>
          <div className="flex min-w-0 flex-col gap-3">
            <h4 className="rail-heading">Why it matters</h4>
            <Note>
              Real games are too deep to search to the end, so play quality rests on the evaluation function at the horizon. A good one lets a shallow search play well; a bad one (random) needs depth to compensate. Every curve reaches 100% once the
              search sees every game to its end.
            </Note>
          </div>
        </div>
        <LossMatrix
          rowHeader="Evaluation"
          rows={rows}
          cols={[
            { id: "opt", label: "Optimal moves", better: "high", fmt: pct },
            { id: "bl", label: "Blunders", better: "low", fmt: pct, title: "Moves that throw away a win or a draw" },
            { id: "nodes", label: "Nodes / position", better: "low", fmt: (v) => v.toFixed(0) },
          ]}
          values={sweep.map((s) => [s[depth - 1].optimal, s[depth - 1].blunders, s[depth - 1].nodes])}
          selected={sel}
          onSelect={(id) => setSel(id as Ev)}
          caption={`At depth ${depth}`}
        />
      </div>
    </LabFrame>
  );
}
