"use client";

import { useMemo, useState } from "react";
import { LabFrame, LossMatrix, SeriesChips, lossColors } from "@/components/losslab/common";
import { Note, Select, Slider, Toggle } from "@/components/viz/Controls";
import { usePalette } from "@/lib/viz/palette";
import { COLS, GOAL, MAPS, ROWS, START, neighbours, presetWalls, type MapName } from "./algo";

const HS = ["zero", "chebyshev", "euclidean", "manhattan", "weighted"] as const;
type H = (typeof HS)[number];
const NAMES: Record<H, string> = { zero: "Zero (Dijkstra)", chebyshev: "Chebyshev", euclidean: "Euclidean", manhattan: "Manhattan", weighted: "Weighted Manhattan" };

const gr = (s: number) => Math.floor(s / COLS);
const gc = (s: number) => s % COLS;

function heuristic(kind: H, s: number, w: number): number {
  const dr = Math.abs(gr(s) - gr(GOAL));
  const dc = Math.abs(gc(s) - gc(GOAL));
  switch (kind) {
    case "zero":
      return 0;
    case "chebyshev":
      return Math.max(dr, dc);
    case "euclidean":
      return Math.hypot(dr, dc);
    case "manhattan":
      return dr + dc;
    case "weighted":
      return w * (dr + dc);
  }
}

/** Mud band across the middle (open only along the top two rows): entering a mud cell costs 5 instead of 1. */
export function costs(mud: boolean): number[] {
  return Array.from({ length: ROWS * COLS }, (_, s) => (mud && gr(s) >= 2 && gc(s) >= 8 && gc(s) <= 13 ? 5 : 1));
}

export function astar(walls: boolean[], cost: number[], hf: (s: number) => number) {
  const g = new Array(ROWS * COLS).fill(Infinity);
  const from = new Array(ROWS * COLS).fill(-1);
  const closed = new Array(ROWS * COLS).fill(false);
  g[START] = 0;
  const open = new Set([START]);
  let expanded = 0;
  while (open.size) {
    let cur = -1;
    for (const n of open) if (cur < 0 || g[n] + hf(n) < g[cur] + hf(cur) - 1e-9 || (Math.abs(g[n] + hf(n) - g[cur] - hf(cur)) < 1e-9 && hf(n) < hf(cur))) cur = n;
    open.delete(cur);
    if (closed[cur]) continue;
    closed[cur] = true;
    expanded++;
    if (cur === GOAL) break;
    for (const n of neighbours(cur, walls)) {
      const ng = g[cur] + cost[n];
      if (ng < g[n]) {
        g[n] = ng;
        from[n] = cur;
        closed[n] = false; // reopen if an inadmissible heuristic closed it too early
        open.add(n);
      }
    }
  }
  const path: number[] = [];
  if (g[GOAL] < Infinity) for (let s = GOAL; s !== -1; s = from[s]) path.unshift(s);
  return { cost: g[GOAL], expanded, path, closed };
}

/** Exact cost-to-go h*(s) by Dijkstra from the goal (costs are paid on entering a cell). */
function costToGo(walls: boolean[], cost: number[]): number[] {
  const d = new Array(ROWS * COLS).fill(Infinity);
  d[GOAL] = 0;
  const open = new Set([GOAL]);
  while (open.size) {
    let cur = -1;
    for (const n of open) if (cur < 0 || d[n] < d[cur]) cur = n;
    open.delete(cur);
    for (const n of neighbours(cur, walls)) {
      const nd = d[cur] + cost[cur];
      if (nd < d[n]) {
        d[n] = nd;
        open.add(n);
      }
    }
  }
  return d;
}

export default function LossLab() {
  const palette = usePalette();
  const colors = lossColors(palette);
  const [map, setMap] = useState<MapName>("open");
  const [mud, setMud] = useState(true);
  const [w, setW] = useState(3);
  const [sel, setSel] = useState<H>("manhattan");
  const walls = useMemo(() => presetWalls(map), [map]);
  const cost = useMemo(() => costs(mud), [mud]);
  const hstar = useMemo(() => costToGo(walls, cost), [walls, cost]);
  const runs = useMemo(() => HS.map((k) => astar(walls, cost, (s) => heuristic(k, s, w))), [walls, cost, w]);
  const opt = runs[0].cost;
  const free = Array.from({ length: ROWS * COLS }, (_, s) => s).filter((s) => !walls[s] && hstar[s] < Infinity);
  const admissible = (k: H) => free.every((s) => heuristic(k, s, w) <= hstar[s] + 1e-9);
  const consistent = (k: H) => free.every((s) => neighbours(s, walls).every((n) => heuristic(k, s, w) <= cost[n] + heuristic(k, n, w) + 1e-9));
  const run = runs[HS.indexOf(sel)];
  const rows = HS.map((k, i) => ({ id: k, label: k === "weighted" ? `Weighted ×${w}` : NAMES[k], color: colors[i] }));

  return (
    <LabFrame title="Path cost and heuristics" subtitle="A* on a 22×14 grid. The cost function defines what “shortest” means; the heuristic decides how much of the grid gets searched and whether the answer is still optimal.">
      <div className="flex flex-col gap-6">
        <div className="grid grid-cols-[minmax(0,1fr)] gap-6 lg:grid-cols-[13rem_minmax(0,1.4fr)_minmax(0,0.9fr)] lg:gap-8">
          <fieldset className="grid grid-cols-2 content-start gap-x-4 gap-y-3 lg:grid-cols-1">
            <legend className="sr-only">Settings</legend>
            <Select label="Map" value={map} options={Object.keys(MAPS) as MapName[]} onChange={setMap} format={(m) => MAPS[m]} />
            <Toggle label="Mud band (cost 5)" checked={mud} onChange={setMud} />
            <Slider label="Heuristic weight w =" value={w} min={1} max={5} step={0.5} onChange={setW} format={(v) => v.toFixed(1)} />
            <div className="col-span-2 lg:col-span-1">
              <SeriesChips items={rows} selected={sel} onSelect={(id) => setSel(id as H)} />
            </div>
          </fieldset>
          <div className="min-w-0">
            <svg viewBox={`0 0 ${COLS} ${ROWS}`} className="block w-full rounded-[4px] border border-rule bg-raised" role="img" aria-label={`A* search with the ${NAMES[sel]} heuristic`}>
              {Array.from({ length: ROWS * COLS }, (_, s) => {
                const fill = walls[s] ? "var(--ink)" : run.closed[s] ? "color-mix(in srgb, var(--ink) 14%, var(--paper-raised))" : cost[s] > 1 ? "color-mix(in srgb, var(--ink) 6%, var(--paper-raised))" : "transparent";
                return <rect key={s} x={gc(s)} y={gr(s)} width={1} height={1} fill={fill} stroke={cost[s] > 1 && !walls[s] ? "var(--ink-faint)" : "var(--rule)"} strokeWidth={0.03} strokeDasharray={cost[s] > 1 && !walls[s] ? "0.15 0.1" : undefined} />;
              })}
              <polyline points={run.path.map((s) => `${gc(s) + 0.5},${gr(s) + 0.5}`).join(" ")} fill="none" stroke={colors[HS.indexOf(sel)]} strokeWidth={0.28} strokeLinejoin="round" />
              <circle cx={gc(START) + 0.5} cy={gr(START) + 0.5} r={0.38} fill="var(--ink)" />
              <rect x={gc(GOAL) + 0.15} y={gr(GOAL) + 0.15} width={0.7} height={0.7} fill="var(--ink)" />
            </svg>
            <Note>Grey cells were expanded by the highlighted heuristic. Dashed outline = mud (entering costs 5). Circle = start, square = goal.</Note>
          </div>
          <div className="flex min-w-0 flex-col gap-3">
            <h4 className="rail-heading">Two properties</h4>
            <Note>
              <strong>Admissible</strong>: never overestimates the true remaining cost h*(s), so A* returns an optimal path. <strong>Consistent</strong>: h(s) ≤ cost(s→n) + h(n) on every edge, so no node needs reopening. Larger admissible heuristics expand
              fewer nodes; inflating past h* trades optimality for speed.
            </Note>
          </div>
        </div>
        <LossMatrix
          rowHeader="Heuristic"
          rows={rows}
          cols={[
            { id: "cost", label: "Path cost", better: "low", fmt: (v) => v.toFixed(0) },
            { id: "gap", label: "Optimality gap", better: "low", fmt: (v) => `${(v * 100).toFixed(1)}%` },
            { id: "exp", label: "Nodes expanded", better: "low", fmt: (v) => v.toFixed(0) },
            { id: "adm", label: "Admissible", better: "none", fmt: (v) => (v ? "yes" : "no") },
            { id: "con", label: "Consistent", better: "none", fmt: (v) => (v ? "yes" : "no") },
          ]}
          values={runs.map((r, i) => [r.cost, (r.cost - opt) / opt, r.expanded, admissible(HS[i]) ? 1 : 0, consistent(HS[i]) ? 1 : 0])}
          selected={sel}
          onSelect={(id) => setSel(id as H)}
          caption="Gap is relative to Dijkstra's optimal cost; admissibility and consistency checked exactly on every free cell"
        />
      </div>
    </LabFrame>
  );
}
