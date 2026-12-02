"use client";

import { useMemo, useState } from "react";
import { Note, PlaygroundFrame, PlaygroundLayout, Select, Stat, Stats } from "@/components/viz/Controls";
import { PlayerControls } from "@/components/viz/PlayerControls";
import { useStepper } from "@/lib/engine/useStepper";
import { useHydrated } from "@/lib/viz/useHydrated";
import { COLS, GOAL, HEURISTICS, MAPS, ROWS, START, type Heuristic, type MapName, algo, presetWalls, solve } from "./algo";

const C = 26;

export default function Playground() {
  const [map, setMap] = useState<MapName>("wall");
  const [walls, setWalls] = useState<boolean[]>(() => presetWalls("wall"));
  const [heuristic, setHeuristic] = useState<Heuristic>("manhattan");
  const params = useMemo(() => ({ walls, heuristic }), [walls, heuristic]);
  const run = useStepper(algo, params, { initialSpeed: 60 });
  const s = run.state;
  const hydrated = useHydrated();
  const onPath = useMemo(() => new Set(s.path ?? []), [s.path]);
  const openSet = useMemo(() => new Set(s.open), [s.open]);
  const comparison = useMemo(() => (Object.keys(HEURISTICS) as Heuristic[]).map((k) => ({ k, r: solve({ walls, heuristic: k }) })), [walls]);

  const toggle = (cell: number) => {
    if (cell === START || cell === GOAL) return;
    setWalls((w) => w.map((v, i) => (i === cell ? !v : v)));
  };

  return (
    <PlaygroundFrame>
      <PlaygroundLayout
        settings={
          <>
            <Select label="Map" value={map} options={Object.keys(MAPS) as MapName[]} onChange={(m) => { setMap(m); setWalls(presetWalls(m)); }} format={(m) => MAPS[m]} />
            <Select label="Heuristic" value={heuristic} options={Object.keys(HEURISTICS) as Heuristic[]} onChange={setHeuristic} format={(k) => HEURISTICS[k]} />
            <p className="col-span-2 text-xs leading-snug text-ink-faint lg:col-span-1">Click cells to add or remove walls. Editing restarts the search.</p>
          </>
        }
        main={
          <>
            <svg viewBox={`0 0 ${COLS * C} ${ROWS * C}`} className="block w-full rounded-[4px] border border-rule bg-raised" role="img" aria-label={`A* search grid, ${s.expanded} cells expanded`}>
              {walls.map((wall, i) => {
                const x = (i % COLS) * C;
                const y = Math.floor(i / COLS) * C;
                const fill = wall ? "var(--ink)" : onPath.has(i) ? "var(--fwd)" : hydrated && s.closed[i] ? "var(--rule)" : "var(--paper-raised)";
                return (
                  <g key={i} onClick={() => toggle(i)} style={{ cursor: i === START || i === GOAL ? "default" : "pointer" }}>
                    <rect x={x} y={y} width={C} height={C} fill={fill} fillOpacity={onPath.has(i) ? 0.75 : 1} stroke="var(--rule)" strokeWidth={0.5} />
                    {hydrated && openSet.has(i) && <rect x={x + 3} y={y + 3} width={C - 6} height={C - 6} fill="none" stroke="var(--ink)" strokeWidth={1.5} />}
                    {i === s.current && <circle cx={x + C / 2} cy={y + C / 2} r={7} fill="none" stroke="var(--bwd)" strokeWidth={3} />}
                    {(i === START || i === GOAL) && (
                      <text x={x + C / 2} y={y + C / 2 + 5} textAnchor="middle" fontSize="14" fontWeight="800" fill="var(--ink)">
                        {i === START ? "S" : "G"}
                      </text>
                    )}
                  </g>
                );
              })}
            </svg>
            <Note>Grey: explored. Outlined: frontier (waiting to be explored). Orange ring: the cell just expanded. Blue: the path found.</Note>
          </>
        }
        side={
          <>
            <Stats>
              <Stat label="Expanded" value={String(s.expanded)} />
              <Stat label="Frontier" value={String(s.open.length)} />
              <Stat label="Path length" value={s.path ? String(s.path.length - 1) : s.exhausted ? "no path" : "…"} />
            </Stats>
            <table className="w-full text-sm">
              <caption className="rail-heading text-left">Every heuristic on this map</caption>
              <thead>
                <tr className="text-left text-xs text-ink-faint">
                  <th className="py-1 font-normal">Heuristic</th>
                  <th className="text-right font-normal">Expanded</th>
                  <th className="text-right font-normal">Path</th>
                </tr>
              </thead>
              <tbody>
                {comparison.map(({ k, r }) => (
                  <tr key={k} className={`border-t border-rule ${k === heuristic ? "font-semibold" : ""}`}>
                    <td className="py-1">{HEURISTICS[k]}</td>
                    <td className="text-right">{r.expanded}</td>
                    <td className="text-right">{r.path ? r.path.length - 1 : "–"}</td>
                  </tr>
                ))}
              </tbody>
            </table>
            <Note>Admissible heuristics (never overestimate) all find the shortest path; better guesses explore less. Weighted trades optimality for speed.</Note>
          </>
        }
        transport={<PlayerControls run={run} stepLabel="Expansion" />}
      />
    </PlaygroundFrame>
  );
}
