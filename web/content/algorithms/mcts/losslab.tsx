"use client";

import { useMemo, useState } from "react";
import { LabFrame, LossMatrix, SeriesChips, XYPlot, lossColors, pct } from "@/components/losslab/common";
import { Note, Select } from "@/components/viz/Controls";
import { createRng, type Rng } from "@/lib/engine/random";
import { emptyBoard, legalMoves, other, play, toMove, winner, type Board } from "@/lib/games/tictactoe";
import { usePalette } from "@/lib/viz/palette";

const RULES = ["uct", "uct-low", "egreedy", "uniform"] as const;
type Rule = (typeof RULES)[number];
const NAMES: Record<Rule, string> = { uct: "UCB1, c = 1.4", "uct-low": "UCB1, c = 0.2", egreedy: "ε-greedy (ε = 0.2)", uniform: "Uniform (flat Monte Carlo)" };
const CHECKPOINTS = [25, 50, 100, 200, 400, 800];
const SEEDS = 2;

const key = (b: Board) => b.map((c) => c || ".").join("");
const memo = new Map<string, number>();
/** Exact negamax value for the player to move. */
function exact(b: Board): number {
  const k = key(b);
  const hit = memo.get(k);
  if (hit !== undefined) return hit;
  const w = winner(b);
  const v = w ? (w === "draw" ? 0 : w === toMove(b) ? 1 : -1) : Math.max(...legalMoves(b).map((m) => -exact(play(b, m))));
  memo.set(k, v);
  return v;
}

export function positions(): Board[] {
  const seen = new Set<string>();
  const out: Board[] = [];
  const walk = (b: Board) => {
    const k = key(b);
    if (seen.has(k) || winner(b)) return;
    seen.add(k);
    const n = b.filter((c) => c).length;
    if (n >= 2 && n <= 4 && new Set(legalMoves(b).map((m) => -exact(play(b, m)))).size > 1) out.push(b);
    if (n < 4) for (const m of legalMoves(b)) walk(play(b, m));
  };
  walk(emptyBoard());
  return out.filter((_, i) => i % 25 === 0);
}

interface N {
  board: Board;
  parent: number;
  move: number;
  children: number[];
  untried: number[];
  visits: number;
  wins: number;
}

function select(rule: Rule, nodes: N[], p: N, rng: Rng): number {
  const mean = (c: number) => nodes[c].wins / nodes[c].visits;
  if (rule === "uniform") return p.children[rng.int(p.children.length)];
  if (rule === "egreedy" && rng.next() < 0.2) return p.children[rng.int(p.children.length)];
  const c = rule === "uct" ? 1.4 : rule === "uct-low" ? 0.2 : 0;
  let best = p.children[0];
  let bv = -Infinity;
  for (const ch of p.children) {
    const v = mean(ch) + c * Math.sqrt(Math.log(p.visits) / nodes[ch].visits);
    if (v > bv) {
      bv = v;
      best = ch;
    }
  }
  return best;
}

/** Run MCTS, returning the robust-child and max-child moves at each checkpoint. */
export function runMcts(b: Board, rule: Rule, seed: number) {
  const rng = createRng(seed);
  const nodes: N[] = [{ board: b, parent: -1, move: -1, children: [], untried: legalMoves(b), visits: 0, wins: 0 }];
  const out: { robust: number; max: number }[] = [];
  for (let it = 1; it <= CHECKPOINTS[CHECKPOINTS.length - 1]; it++) {
    let i = 0;
    while (nodes[i].untried.length === 0 && nodes[i].children.length > 0) i = select(rule, nodes, nodes[i], rng);
    if (nodes[i].untried.length > 0) {
      const m = nodes[i].untried.splice(rng.int(nodes[i].untried.length), 1)[0];
      const nb = play(nodes[i].board, m);
      nodes.push({ board: nb, parent: i, move: m, children: [], untried: winner(nb) ? [] : legalMoves(nb), visits: 0, wins: 0 });
      nodes[i].children.push(nodes.length - 1);
      i = nodes.length - 1;
    }
    let sim = nodes[i].board;
    while (!winner(sim)) {
      const ms = legalMoves(sim);
      sim = play(sim, ms[rng.int(ms.length)]);
    }
    const result = winner(sim)!;
    for (let k = i; k !== -1; k = nodes[k].parent) {
      const mover = other(toMove(nodes[k].board));
      nodes[k].visits++;
      nodes[k].wins += result === "draw" ? 0.5 : result === mover ? 1 : 0;
    }
    if (CHECKPOINTS.includes(it)) {
      const ch = nodes[0].children;
      const robust = ch.reduce((a, c) => (nodes[c].visits > nodes[a].visits ? c : a), ch[0]);
      const mx = ch.reduce((a, c) => (nodes[c].wins / nodes[c].visits > nodes[a].wins / nodes[a].visits ? c : a), ch[0]);
      out.push({ robust: nodes[robust].move, max: nodes[mx].move });
    }
  }
  return out;
}

export default function LossLab() {
  const palette = usePalette();
  const colors = lossColors(palette);
  const [finalRule, setFinalRule] = useState<"robust" | "max">("robust");
  const [sel, setSel] = useState<Rule>("uct");
  const pos = useMemo(() => positions(), []);
  const results = useMemo(
    () =>
      RULES.map((rule) => {
        const robust = new Array(CHECKPOINTS.length).fill(0);
        const max = new Array(CHECKPOINTS.length).fill(0);
        for (const b of pos)
          for (let s = 1; s <= SEEDS; s++) {
            const truth = exact(b);
            runMcts(b, rule, s * 13).forEach((r, k) => {
              if (-exact(play(b, r.robust)) === truth) robust[k] += 1 / (pos.length * SEEDS);
              if (-exact(play(b, r.max)) === truth) max[k] += 1 / (pos.length * SEEDS);
            });
          }
        return { robust, max };
      }),
    [pos],
  );
  const rows = RULES.map((r, i) => ({ id: r, label: NAMES[r], color: colors[i] }));
  const last = CHECKPOINTS.length - 1;

  return (
    <LabFrame title="Selection rules and final-move rules" subtitle={`MCTS with random rollouts on ${pos.length} early tic-tac-toe positions where some moves lose value, scored against exact minimax. Averaged over ${SEEDS} seeds.`}>
      <div className="flex flex-col gap-6">
        <div className="grid grid-cols-[minmax(0,1fr)] gap-6 lg:grid-cols-[13rem_minmax(0,1.3fr)_minmax(0,1fr)] lg:gap-8">
          <fieldset className="grid grid-cols-2 content-start gap-x-4 gap-y-3 lg:grid-cols-1">
            <legend className="sr-only">Settings</legend>
            <Select label="Final move" value={finalRule} options={["robust", "max"] as const} onChange={setFinalRule} format={(v) => (v === "robust" ? "Most visits (robust child)" : "Best mean (max child)")} />
            <div className="col-span-2 lg:col-span-1">
              <SeriesChips items={rows} selected={sel} onSelect={(id) => setSel(id as Rule)} />
            </div>
          </fieldset>
          <div className="min-w-0">
            <h4 className="rail-heading">Optimal-move rate vs iteration budget</h4>
            <XYPlot
              series={results.map((r, i) => ({ id: RULES[i], data: r[finalRule].map((v, k) => ({ x: Math.log2(CHECKPOINTS[k]), y: v })), color: colors[i], width: RULES[i] === sel ? 2.75 : 1.3 }))}
              xRange={[Math.log2(25), Math.log2(800)]}
              yRange={[0.3, 1]}
              height={210}
              xLabel="log₂ iterations (25 → 800)"
              label="Share of positions where MCTS picks an optimal move, by iteration budget, per selection rule"
            />
          </div>
          <div className="flex min-w-0 flex-col gap-3">
            <h4 className="rail-heading">What is being compared</h4>
            <Note>
              The selection rule is the tree policy&rsquo;s objective: UCB1 adds an exploration bonus c·√(ln N / n) to each child&rsquo;s mean, trading off trying under-sampled moves against exploiting good ones. The final-move rule decides what to play when time runs out.
            </Note>
          </div>
        </div>
        <LossMatrix
          rowHeader="Selection rule"
          rows={rows}
          cols={[
            { id: "r100", label: "Robust @100", better: "high", fmt: pct },
            { id: "r800", label: "Robust @800", better: "high", fmt: pct },
            { id: "m100", label: "Max-child @100", better: "high", fmt: pct },
            { id: "m800", label: "Max-child @800", better: "high", fmt: pct },
          ]}
          values={results.map((r) => [r.robust[2], r.robust[last], r.max[2], r.max[last]])}
          selected={sel}
          onSelect={(id) => setSel(id as Rule)}
          caption="Share of positions where the chosen move keeps the game-theoretic value"
        />
      </div>
    </LabFrame>
  );
}
