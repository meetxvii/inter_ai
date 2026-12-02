"use client";

import { useState, type ReactNode } from "react";
import { InlineMd } from "@/components/InlineMd";
import type { Palette } from "@/lib/viz/palette";
import { useHydrated } from "@/lib/viz/useHydrated";

/**
 * Series colours for loss labs. Blue and orange are reserved for data (class 1 / class 0,
 * forward / gradient), so losses are told apart by the other categorical hues, then ink.
 */
export function lossColors(p: Palette): string[] {
  return [
    p.categorical[2],
    p.categorical[3],
    p.categorical[4],
    p.categorical[5],
    p.ink,
    p.inkFaint,
  ];
}

/**
 * Frame for a loss lab. Labs train several models and print many numbers, so they render
 * after hydration only (server and browser V8 can disagree in the last float bits, and
 * it keeps the prerender cheap).
 */
export function LabFrame({
  title,
  subtitle,
  children,
  minHeight = 420,
}: {
  title: string;
  subtitle?: string;
  children: ReactNode;
  minHeight?: number;
}) {
  const hydrated = useHydrated();
  return (
    <div className="instrument p-4 sm:p-6">
      <div className="mb-5">
        <h3 className="text-base font-bold">{title}</h3>
        {subtitle && (
          <p className="mt-0.5 max-w-[80ch] text-sm leading-snug text-ink-soft">
            <InlineMd text={subtitle} />
          </p>
        )}
      </div>
      {hydrated ? (
        children
      ) : (
        <div
          style={{ minHeight }}
          aria-busy="true"
          className="text-sm text-ink-faint"
        >
          Loading lab…
        </div>
      )}
    </div>
  );
}

export interface MatrixRow {
  id: string;
  label: string;
  color?: string;
}

export interface MatrixCol {
  id: string;
  label: string;
  /** Which direction is better; bolds the best cell per column. "none" = informational. */
  better: "low" | "high" | "none";
  fmt?: (v: number) => string;
  title?: string;
}

const defaultFmt = (v: number) =>
  Number.isFinite(v)
    ? Math.abs(v) >= 100
      ? v.toFixed(0)
      : Math.abs(v) >= 10
        ? v.toFixed(1)
        : v.toFixed(3)
    : "–";

/**
 * Loss × metric matrix: one row per training loss (or variant), one column per metric.
 * The best value in each column is bold and underlined. The lesson it teaches: each loss
 * tends to win the metric it resembles.
 */
export function LossMatrix({
  rows,
  cols,
  values,
  selected,
  onSelect,
  rowHeader = "Trained with",
  caption,
  bestBy = "col",
}: {
  rows: MatrixRow[];
  cols: MatrixCol[];
  /** values[row][col] */
  values: number[][];
  selected?: string;
  onSelect?: (id: string) => void;
  rowHeader?: string;
  caption?: string;
  /** "col" (default): best value per metric column. "row": best per row, using the first column's direction (rows are settings, columns are methods). */
  bestBy?: "col" | "row";
}) {
  const rowBest = values.map((r) => {
    const dir = cols[0]?.better;
    const vals = r.filter(Number.isFinite);
    if (bestBy !== "row" || dir === "none" || !vals.length) return NaN;
    return dir === "low" ? Math.min(...vals) : Math.max(...vals);
  });
  const best = cols.map((c, j) => {
    if (c.better === "none") return NaN;
    const col = values.map((r) => r[j]).filter(Number.isFinite);
    return c.better === "low" ? Math.min(...col) : Math.max(...col);
  });
  return (
    <div className="overflow-x-auto">
      <table className="loss-matrix">
        {caption && (
          <caption className="rail-heading text-left">{caption}</caption>
        )}
        <thead>
          <tr>
            <th scope="col">{rowHeader}</th>
            {cols.map((c) => (
              <th key={c.id} scope="col" title={c.title}>
                {c.label}
                {c.better !== "none" && (
                  <span className="ml-0.5 font-normal">
                    {c.better === "low" ? "↓" : "↑"}
                  </span>
                )}
              </th>
            ))}
          </tr>
        </thead>
        <tbody>
          {rows.map((r, i) => (
            <tr key={r.id} aria-selected={selected === r.id}>
              <td>
                <button
                  type="button"
                  className="flex items-center gap-1.5 text-left font-semibold"
                  onClick={() => onSelect?.(r.id)}
                  disabled={!onSelect}
                >
                  {r.color && (
                    <span
                      aria-hidden="true"
                      className="inline-block h-[3px] w-3.5 shrink-0"
                      style={{ background: r.color }}
                    />
                  )}
                  {r.label}
                </button>
              </td>
              {cols.map((c, j) => {
                const v = values[i]?.[j] ?? NaN;
                const target = bestBy === "row" ? rowBest[i] : best[j];
                const isBest = Number.isFinite(v) && Math.abs(v - target) < 1e-9;
                return (
                  <td key={c.id} className={isBest ? "best num" : "num"}>
                    {(c.fmt ?? defaultFmt)(v)}
                  </td>
                );
              })}
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  );
}

/** Clickable legend: one chip per series; the selected one is highlighted everywhere. */
export function SeriesChips({
  items,
  selected,
  onSelect,
  label = "Highlight",
}: {
  items: { id: string; label: string; color: string }[];
  selected: string;
  onSelect: (id: string) => void;
  label?: string;
}) {
  return (
    <div role="group" aria-label={label} className="flex flex-wrap gap-1.5">
      {items.map((it) => (
        <button
          key={it.id}
          type="button"
          aria-pressed={selected === it.id}
          onClick={() => onSelect(it.id)}
          className={`flex h-8 items-center gap-1.5 rounded-[5px] border px-2.5 text-xs font-semibold ${selected === it.id ? "border-ink text-ink" : "border-rule text-ink-soft"}`}
        >
          <span
            aria-hidden="true"
            className="inline-block h-[3px] w-4"
            style={{ background: it.color }}
          />
          {it.label}
        </button>
      ))}
    </div>
  );
}

/** Minimal 2-D line plot with fixed axes (ROC, PR, calibration, learning curves). */
export function XYPlot({
  series,
  xRange,
  yRange,
  height = 180,
  xLabel,
  yLabel,
  points = [],
  label,
  diagonal = false,
  hlines = [],
}: {
  series: {
    id: string;
    data: { x: number; y: number }[];
    color: string;
    width?: number;
    dash?: string;
  }[];
  xRange: [number, number];
  yRange: [number, number];
  height?: number;
  xLabel?: string;
  yLabel?: string;
  points?: { x: number; y: number; color: string; r?: number }[];
  label: string;
  diagonal?: boolean;
  hlines?: { y: number; color?: string; dash?: string }[];
}) {
  const W = 300;
  const H = height;
  const pad = 6;
  const sx = (v: number) =>
    pad + ((v - xRange[0]) / (xRange[1] - xRange[0])) * (W - 2 * pad);
  const sy = (v: number) =>
    H -
    pad -
    ((Math.min(Math.max(v, yRange[0]), yRange[1]) - yRange[0]) /
      (yRange[1] - yRange[0])) *
      (H - 2 * pad);
  const d = (data: { x: number; y: number }[]) =>
    data
      .filter((p) => Number.isFinite(p.y) && Number.isFinite(p.x))
      .map(
        (p, i) =>
          `${i === 0 ? "M" : "L"}${sx(p.x).toFixed(1)},${sy(p.y).toFixed(1)}`,
      )
      .join("");
  return (
    <figure>
      <svg
        viewBox={`0 0 ${W} ${H}`}
        className="block w-full border-b border-l border-rule"
        role="img"
        aria-label={label}
      >
        {diagonal && (
          <line
            x1={sx(xRange[0])}
            y1={sy(yRange[0])}
            x2={sx(xRange[1])}
            y2={sy(yRange[1])}
            stroke="var(--rule)"
            strokeWidth={1.5}
          />
        )}
        {hlines.map((h, i) => (
          <line
            key={i}
            x1={0}
            x2={W}
            y1={sy(h.y)}
            y2={sy(h.y)}
            stroke={h.color ?? "var(--rule)"}
            strokeWidth={1.25}
            strokeDasharray={h.dash ?? "4 3"}
          />
        ))}
        {series.map((s) => (
          <path
            key={s.id}
            d={d(s.data)}
            fill="none"
            stroke={s.color}
            strokeWidth={s.width ?? 1.75}
            strokeDasharray={s.dash}
            strokeLinejoin="round"
          />
        ))}
        {points.map((p, i) => (
          <circle
            key={i}
            cx={sx(p.x)}
            cy={sy(p.y)}
            r={p.r ?? 4}
            fill={p.color}
            stroke="var(--paper-raised)"
            strokeWidth={1.5}
          />
        ))}
      </svg>
      {(xLabel || yLabel) && (
        <figcaption className="mt-1 flex justify-between gap-3 text-xs text-ink-faint">
          <span>{yLabel ? `↑ ${yLabel}` : ""}</span>
          <span>{xLabel ? `${xLabel} →` : ""}</span>
        </figcaption>
      )}
    </figure>
  );
}

/** Horizontal bars for a handful of labelled values (probabilities, per-item losses). */
export function Bars({
  items,
  max,
  fmt = (v: number) => v.toFixed(3),
  label,
}: {
  items: { label: string; value: number; color?: string; strong?: boolean }[];
  max?: number;
  fmt?: (v: number) => string;
  label: string;
}) {
  const m = max ?? Math.max(1e-9, ...items.map((i) => Math.abs(i.value)));
  return (
    <ul aria-label={label} className="space-y-1">
      {items.map((it) => (
        <li
          key={it.label}
          className="grid grid-cols-[minmax(4.5rem,auto)_1fr_3.5rem] items-center gap-2 text-xs"
        >
          <span className={it.strong ? "font-bold text-ink" : "text-ink-soft"}>
            {it.label}
          </span>
          <span className="relative h-3 bg-paper">
            <span
              className="absolute inset-y-0 left-0"
              style={{
                width: `${Math.min(100, (Math.abs(it.value) / m) * 100)}%`,
                background: it.color ?? "var(--ink-faint)",
              }}
            />
          </span>
          <span className="num text-right text-ink">{fmt(it.value)}</span>
        </li>
      ))}
    </ul>
  );
}

export const pct = (v: number) =>
  Number.isFinite(v) ? `${(v * 100).toFixed(1)}%` : "–";
export const f3 = (v: number) => (Number.isFinite(v) ? v.toFixed(3) : "–");
export const f2 = (v: number) => (Number.isFinite(v) ? v.toFixed(2) : "–");
export const int = (v: number) => (Number.isFinite(v) ? v.toFixed(0) : "–");

/** Tabs inside a lab ("Losses" / "Metrics" …). Only the active panel is mounted. */
export function LabTabs({
  tabs,
}: {
  tabs: { id: string; label: string; render: () => ReactNode }[];
}) {
  const [active, setActive] = useState(tabs[0].id);
  const tab = tabs.find((t) => t.id === active) ?? tabs[0];
  return (
    <div>
      <div
        role="tablist"
        aria-label="Lab views"
        className="-mt-2 mb-5 flex overflow-x-auto border-b border-rule"
      >
        {tabs.map((t) => (
          <button
            key={t.id}
            type="button"
            role="tab"
            aria-selected={t.id === tab.id}
            className="tab shrink-0"
            onClick={() => setActive(t.id)}
          >
            {t.label}
          </button>
        ))}
      </div>
      <div role="tabpanel">{tab.render()}</div>
    </div>
  );
}
