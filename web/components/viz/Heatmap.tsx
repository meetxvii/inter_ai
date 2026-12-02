"use client";

import { useHydrated } from "@/lib/viz/useHydrated";

interface Props {
  /** rows × cols */
  values: number[][];
  rowLabels?: string[];
  colLabels?: string[];
  /** "diverging": blue +, orange −, scaled by max |v|. "sequential": blue intensity for v ≥ 0. */
  mode?: "diverging" | "sequential";
  /** Fixed scale (max |v|); defaults to the data's. */
  scale?: number;
  /** Print the value in each cell. */
  showValues?: boolean;
  digits?: number;
  /** Outline these cells [row, col]. */
  highlight?: [number, number][];
  cellSize?: number;
  /** Makes cells clickable (e.g. painting pixels). */
  onCellClick?: (row: number, col: number) => void;
  label: string;
}

/** Matrix view for attention weights, hidden states, feature maps, Q-tables. */
export function Heatmap({ values, rowLabels, colLabels, mode = "diverging", scale, showValues = false, digits = 2, highlight = [], cellSize = 28, onCellClick, label }: Props) {
  const hydrated = useHydrated();
  const rows = values.length;
  const cols = rows ? values[0].length : 0;
  const max = scale ?? Math.max(1e-9, ...values.flat().map((v) => Math.abs(v)));
  const left = rowLabels ? 56 : 0;
  const top = colLabels ? 22 : 0;
  const W = left + cols * cellSize;
  const H = top + rows * cellSize;
  const fill = (v: number) => {
    const t = Math.min(1, Math.abs(v) / max);
    if (mode === "sequential") return { color: "var(--fwd)", opacity: t * 0.9 };
    return { color: v >= 0 ? "var(--fwd)" : "var(--bwd)", opacity: t * 0.9 };
  };
  const hl = new Set(highlight.map(([r, c]) => `${r},${c}`));
  return (
    <svg viewBox={`0 0 ${W} ${H}`} className="block w-full" style={{ maxWidth: W * 1.6 }} role="img" aria-label={label}>
      {colLabels?.map((c, j) => (
        <text key={`c${j}`} x={left + (j + 0.5) * cellSize} y={top - 7} textAnchor="middle" fontSize={Math.min(11, cellSize * 0.42)} fill="var(--ink-soft)">
          {c}
        </text>
      ))}
      {rowLabels?.map((r, i) => (
        <text key={`r${i}`} x={left - 6} y={top + (i + 0.5) * cellSize + 4} textAnchor="end" fontSize={Math.min(11, cellSize * 0.42)} fill="var(--ink-soft)">
          {r}
        </text>
      ))}
      {hydrated &&
        values.map((row, i) =>
          row.map((v, j) => {
            const f = fill(v);
            return (
              <g key={`${i}-${j}`} onClick={onCellClick ? () => onCellClick(i, j) : undefined} style={onCellClick ? { cursor: "pointer" } : undefined}>
                <rect x={left + j * cellSize} y={top + i * cellSize} width={cellSize} height={cellSize} fill="var(--paper-raised)" stroke="var(--rule)" strokeWidth={0.5} />
                <rect x={left + j * cellSize} y={top + i * cellSize} width={cellSize} height={cellSize} fill={f.color} fillOpacity={f.opacity} />
                {hl.has(`${i},${j}`) && (
                  <rect x={left + j * cellSize + 1} y={top + i * cellSize + 1} width={cellSize - 2} height={cellSize - 2} fill="none" stroke="var(--ink)" strokeWidth={2} />
                )}
                {showValues && (
                  <text x={left + (j + 0.5) * cellSize} y={top + (i + 0.5) * cellSize + 3.5} textAnchor="middle" fontSize={Math.min(10, cellSize * 0.34)} fill="var(--ink)">
                    {v.toFixed(digits)}
                  </text>
                )}
              </g>
            );
          }),
        )}
    </svg>
  );
}
