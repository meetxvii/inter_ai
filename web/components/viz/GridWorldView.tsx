"use client";

import { ACTIONS, isTerminal, isWall, type Grid } from "@/lib/rl/gridworld";
import { useHydrated } from "@/lib/viz/useHydrated";

interface Props {
  grid: Grid;
  /** Value per state (shaded: blue +, orange −). */
  values?: number[];
  /** Arrow per state (action index) or null. */
  policy?: (number | null)[];
  /** Per-state action probabilities, drawn as arrow lengths. */
  probs?: number[][];
  agent?: number | null;
  path?: number[];
  onCell?: (s: number) => void;
  label: string;
}

/** Gridworld drawn as SVG: walls ink, goal/pit marked, values shaded, policy as arrows. */
export function GridWorldView({ grid, values, policy, probs, agent, path = [], onCell, label }: Props) {
  const hydrated = useHydrated();
  const C = 56;
  const W = grid.cols * C;
  const H = grid.rows * C;
  const max = Math.max(1e-9, ...(values ?? [0]).map(Math.abs));
  const cx = (s: number) => (s % grid.cols) * C + C / 2;
  const cy = (s: number) => Math.floor(s / grid.cols) * C + C / 2;
  const dir = [[0, -1], [1, 0], [0, 1], [-1, 0]];
  return (
    <svg viewBox={`0 0 ${W} ${H}`} className="block w-full rounded-[4px] border border-rule bg-raised" role="img" aria-label={label}>
      {grid.cells.map((cell, s) => {
        const x = (s % grid.cols) * C;
        const y = Math.floor(s / grid.cols) * C;
        const v = values?.[s] ?? 0;
        return (
          <g key={s} onClick={onCell ? () => onCell(s) : undefined} style={onCell ? { cursor: "pointer" } : undefined}>
            <rect x={x} y={y} width={C} height={C} fill={isWall(grid, s) ? "var(--ink)" : "var(--paper-raised)"} stroke="var(--rule)" />
            {hydrated && values && !isWall(grid, s) && (
              <rect x={x} y={y} width={C} height={C} fill={v >= 0 ? "var(--fwd)" : "var(--bwd)"} fillOpacity={Math.min(1, Math.abs(v) / max) * 0.55} />
            )}
            {cell === "G" && <text x={x + C / 2} y={y + 16} textAnchor="middle" fontSize="11" fontWeight="700" fill="var(--ink)">goal +1</text>}
            {cell === "X" && <text x={x + C / 2} y={y + 16} textAnchor="middle" fontSize="11" fontWeight="700" fill="var(--ink)">pit −1</text>}
            {cell === "S" && <text x={x + C / 2} y={y + 16} textAnchor="middle" fontSize="10" fill="var(--ink-soft)">start</text>}
            {hydrated && values && !isWall(grid, s) && (
              <text x={x + C / 2} y={y + C - 7} textAnchor="middle" fontSize="10" fill="var(--ink-soft)">{v.toFixed(2)}</text>
            )}
          </g>
        );
      })}
      {hydrated && path.length > 1 && <polyline points={path.map((s) => `${cx(s)},${cy(s)}`).join(" ")} fill="none" stroke="var(--ink)" strokeWidth={2} strokeOpacity={0.5} />}
      {hydrated &&
        grid.cells.map((_, s) => {
          if (isWall(grid, s) || isTerminal(grid, s)) return null;
          if (probs) {
            return probs[s].map((p, a) => (
              <line key={`${s}-${a}`} x1={cx(s)} y1={cy(s)} x2={cx(s) + dir[a][0] * p * C * 0.4} y2={cy(s) + dir[a][1] * p * C * 0.4} stroke="var(--ink)" strokeWidth={2.5} strokeLinecap="round" />
            ));
          }
          const a = policy?.[s];
          if (a === null || a === undefined) return null;
          return (
            <text key={`p${s}`} x={cx(s)} y={cy(s) + 6} textAnchor="middle" fontSize="20" fontWeight="700" fill="var(--ink)">
              {ACTIONS[a]}
            </text>
          );
        })}
      {hydrated && agent !== null && agent !== undefined && <circle cx={cx(agent)} cy={cy(agent)} r={10} fill="var(--ink)" stroke="var(--paper-raised)" strokeWidth={2} />}
    </svg>
  );
}
