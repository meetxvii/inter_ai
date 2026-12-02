"use client";

/**
 * Mini-interactives for explain.mdx: three searches racing on the same map
 * (no guess / A* / over-eager guess), and a map you can draw walls on while
 * A* re-plans and shows g, h and f for any cell. Neutral greys only: explored
 * and frontier cells are search state, not data classes.
 */
import { useMemo, useState } from "react";
import { ExplainFigure } from "@/components/explain/ExplainFigure";
import { Choice, Range, Readout, Side, Story } from "@/components/explain/widgets";
import { COLS, GOAL, HEURISTICS, type Heuristic, MAPS, type MapName, ROWS, START, type State, algo, h, presetWalls, solve } from "./algo";

function Grid({ s, walls, onCell, onHover, label, compact = false }: { s: State; walls: boolean[]; onCell?: (i: number) => void; onHover?: (i: number) => void; label: string; compact?: boolean }) {
  const C = 10;
  const open = new Set(s.open);
  return (
    <svg viewBox={`0 0 ${COLS * C} ${ROWS * C}`} className={`block h-auto w-full rounded-[3px] border border-rule bg-raised ${onCell ? "cursor-pointer touch-none select-none" : ""}`} role="img" aria-label={label}>
      {walls.map((w, i) => {
        const x = (i % COLS) * C;
        const y = Math.floor(i / COLS) * C;
        const fill = w ? "var(--ink)" : s.closed[i] ? "var(--rule)" : open.has(i) ? "var(--ink-faint)" : "transparent";
        return (
          <rect
            key={i}
            x={x}
            y={y}
            width={C}
            height={C}
            fill={fill}
            fillOpacity={w ? 1 : open.has(i) ? 0.35 : 1}
            stroke="var(--rule)"
            strokeWidth={compact ? 0.15 : 0.3}
            onPointerDown={onCell ? () => onCell(i) : undefined}
            onPointerEnter={(e) => {
              onHover?.(i);
              if (onCell && e.buttons === 1) onCell(i);
            }}
          />
        );
      })}
      {s.path && (
        <polyline
          points={s.path.map((i) => `${(i % COLS) * C + C / 2},${Math.floor(i / COLS) * C + C / 2}`).join(" ")}
          fill="none"
          stroke="var(--ink)"
          strokeWidth={compact ? 2 : 2.5}
          strokeLinejoin="round"
          pointerEvents="none"
        />
      )}
      {[START, GOAL].map((i) => (
        <g key={i} pointerEvents="none">
          <circle cx={(i % COLS) * C + C / 2} cy={Math.floor(i / COLS) * C + C / 2} r={C * 0.42} fill="var(--paper-raised)" stroke="var(--ink)" strokeWidth={1.2} />
          <text x={(i % COLS) * C + C / 2} y={Math.floor(i / COLS) * C + C / 2 + 2.6} fontSize={7} textAnchor="middle" fontWeight={700} fill="var(--ink)">
            {i === START ? "S" : "G"}
          </text>
        </g>
      ))}
    </svg>
  );
}

function trace(walls: boolean[], heuristic: Heuristic): State[] {
  let s = algo.init({ walls, heuristic });
  const out = [s];
  while (!algo.isDone!(s)) {
    s = algo.step(s);
    out.push(s);
  }
  return out;
}

/* ------------------------------------------------------------------ 1 */

const RACERS: { k: Heuristic; title: string }[] = [
  { k: "zero", title: "No guess (Dijkstra)" },
  { k: "manhattan", title: "A* with a fair guess" },
  { k: "weighted", title: "Guess ×3 (greedy)" },
];

/** The same map searched three ways, step by step in lockstep. */
export function ThreeSearches() {
  const [map, setMap] = useState<MapName>("wall");
  const traces = useMemo(() => RACERS.map((r) => trace(presetWalls(map), r.k)), [map]);
  const longest = Math.max(...traces.map((t) => t.length - 1));
  const [t, setT] = useState(9999);
  const step = Math.min(t, longest);
  const walls = useMemo(() => presetWalls(map), [map]);
  return (
    <ExplainFigure title="Flood, focus, or rush?" tryThis="Drag the steps slider from 0 and watch the grey explored area grow in each panel. Compare how many squares each one explores and how long its route is.">
      <div className="mb-3">
        <Choice label="Map" options={Object.keys(MAPS) as MapName[]} value={map} onChange={(m) => { setMap(m); setT(9999); }} format={(m) => MAPS[m]} />
      </div>
      <div className="grid gap-3 sm:grid-cols-3">
        {RACERS.map((r, i) => {
          const tr = traces[i];
          const s = tr[Math.min(step, tr.length - 1)];
          const final = tr[tr.length - 1];
          return (
            <div key={r.k} className="min-w-0">
              <p className="mb-1 text-xs font-semibold">{r.title}</p>
              <Grid s={s} walls={walls} label={`${r.title}: ${s.expanded} squares explored`} compact />
              <p className="num mt-1 text-xs text-ink-soft">
                explored <b className="text-ink">{s.expanded}</b>
                {s.path ? (
                  <>
                    {" "}· route <b className="text-ink">{s.path.length - 1}</b> steps
                  </>
                ) : final.path ? " · searching…" : ""}
              </p>
            </div>
          );
        })}
      </div>
      <div className="mt-4 grid gap-4 sm:grid-cols-2">
        <Range label="Steps:" value={step} min={0} max={longest} onChange={setT} />
        <Story minLines={4}>
          With no guess, the search spreads evenly in every direction like a flood. A* leans toward the goal and explores far less, yet still finds the shortest route. Exaggerating the guess makes it rush even more. On these maps it still lands on a shortest route, but it no longer guarantees one: on some maps it settles for a longer path.
        </Story>
      </div>
      <div className="mt-2 flex flex-wrap gap-x-4 gap-y-1 text-xs text-ink-faint">
        <span className="flex items-center gap-1.5"><span className="inline-block size-3 rounded-[2px] bg-[var(--rule)]" /> explored</span>
        <span className="flex items-center gap-1.5"><span className="inline-block size-3 rounded-[2px] bg-[var(--ink-faint)] opacity-40" /> waiting to be explored (frontier)</span>
        <span className="flex items-center gap-1.5"><span className="inline-block size-3 rounded-[2px] bg-[var(--ink)]" /> wall</span>
      </div>
    </ExplainFigure>
  );
}

/* ------------------------------------------------------------------ 2 */

/** Paint walls; A* re-plans instantly. Hover a square to read its g, h and f. */
export function DrawYourOwnMaze() {
  const [walls, setWalls] = useState<boolean[]>(() => presetWalls("wall"));
  const [heuristic, setHeuristic] = useState<Heuristic>("manhattan");
  const [paint, setPaint] = useState<boolean | null>(null);
  const [hover, setHover] = useState<number | null>(null);
  const s = useMemo(() => solve({ walls, heuristic }), [walls, heuristic]);
  const edit = (i: number) => {
    if (i === START || i === GOAL) return;
    const value = paint ?? !walls[i];
    if (paint === null) setPaint(value);
    if (walls[i] !== value) setWalls(walls.map((w, k) => (k === i ? value : w)));
  };
  const g = hover !== null && Number.isFinite(s.g[hover]) ? s.g[hover] : null;
  const hv = hover !== null ? h(heuristic, hover) : null;
  return (
    <ExplainFigure title="Draw walls and watch A* re-plan" tryThis="Drag to draw walls (drag over a wall to erase). Try to make A* explore as much as possible. Hover any grey square to read its numbers.">
      <div className="mb-3">
        <Choice label="Guess" options={["manhattan", "zero", "weighted"] as const} value={heuristic as "manhattan" | "zero" | "weighted"} onChange={setHeuristic} format={(k) => HEURISTICS[k]} />
      </div>
      <div onPointerUp={() => setPaint(null)} onPointerLeave={() => setPaint(null)}>
        <Grid s={s} walls={walls} onCell={edit} onHover={setHover} label="Editable map with A*'s route and explored squares" />
      </div>
      <div className="mt-4 grid gap-4 sm:grid-cols-2">
        <Side>
          <Readout
            items={[
              { label: "Squares explored", value: String(s.expanded) },
              { label: "Route length", value: s.path ? `${s.path.length - 1} steps` : "no route!" },
            ]}
          />
          <div className="flex gap-2">
            <button type="button" className="btn" onClick={() => setWalls(new Array(ROWS * COLS).fill(false))}>
              Clear walls
            </button>
            <button type="button" className="btn" onClick={() => setWalls(presetWalls("maze"))}>
              Load a maze
            </button>
          </div>
        </Side>
        <Side>
          <Readout
            items={[
              { label: "g: steps from start", value: g === null ? "—" : String(g) },
              { label: "h: guess to goal", value: hv === null ? "—" : hv.toFixed(1) },
              { label: "f = g + h", value: g === null || hv === null ? "—" : (g + hv).toFixed(1) },
            ]}
          />
          <p className="text-xs text-ink-faint">A* always explores next the waiting square with the smallest f.</p>
        </Side>
      </div>
    </ExplainFigure>
  );
}
