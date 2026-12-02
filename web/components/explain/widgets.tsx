"use client";

/**
 * Small shared pieces for explain.tsx mini-interactives. Everything here is
 * hydration-safe: numbers become strings via toFixed, data-dependent SVG is the
 * caller's job to gate behind useHydrated() (or to draw through PlaneView/canvas).
 */
import type { PointerEvent, ReactNode } from "react";
import type { Extent } from "@/components/viz/PlaneView";
import { useHydrated } from "@/lib/viz/useHydrated";

export interface XY {
  x: number;
  y: number;
}

/** Big labelled numbers under a figure. */
export function Readout({ items }: { items: { label: string; value: string }[] }) {
  return (
    <dl className="flex flex-wrap gap-x-6 gap-y-2">
      {items.map((it) => (
        <div key={it.label}>
          <dt className="text-xs text-ink-faint">{it.label}</dt>
          <dd className="num text-lg font-semibold">{it.value}</dd>
        </div>
      ))}
    </dl>
  );
}

/** Vertical bars (HTML, heights from toFixed strings). Values may be negative: bars then hang from a zero line. */
export function Bars({
  values,
  highlight,
  labels,
  caption,
  colors,
  format = (v: number) => v.toFixed(Math.abs(v) < 10 ? 1 : 0),
  height = 8,
}: {
  values: number[];
  highlight?: number;
  labels: string[];
  caption?: string;
  /** Per-bar fill (CSS colour); default ink for the highlight, rule for the rest. */
  colors?: (string | undefined)[];
  format?: (v: number) => string;
  /** Plot height in rem. */
  height?: number;
}) {
  const max = Math.max(...values.map(Math.abs), 1e-9);
  const hasNeg = values.some((v) => v < 0);
  return (
    <figure className="min-w-0">
      <div className="flex items-stretch gap-1 border-b border-rule" style={{ height: `${height}rem` }} role="img" aria-label={caption ?? labels.join(", ")}>
        {values.map((v, i) => {
          const fill = colors?.[i] ?? (i === highlight ? "var(--ink)" : "var(--rule)");
          const pct = `${((Math.abs(v) / max) * (hasNeg ? 50 : 100)).toFixed(1)}%`;
          const label = (
            <span className={`num text-[10px] leading-none ${i === highlight ? "font-bold text-ink" : "text-ink-faint"}`}>{format(v)}</span>
          );
          return (
            <div key={i} className="relative flex min-w-0 flex-1 flex-col items-center">
              {hasNeg ? (
                <>
                  <div className="flex w-full flex-1 flex-col items-center justify-end">
                    {v >= 0 && label}
                    {v >= 0 && <div className="mt-0.5 w-full rounded-t-[2px]" style={{ height: pct, background: fill }} />}
                  </div>
                  <div className="w-full border-t border-ink-faint" />
                  <div className="flex w-full flex-1 flex-col items-center justify-start">
                    {v < 0 && <div className="mb-0.5 w-full rounded-b-[2px]" style={{ height: pct, background: fill }} />}
                    {v < 0 && label}
                  </div>
                </>
              ) : (
                <div className="flex w-full flex-1 flex-col items-center justify-end">
                  {label}
                  <div className="mt-0.5 w-full rounded-t-[2px]" style={{ height: pct, background: fill }} />
                </div>
              )}
            </div>
          );
        })}
      </div>
      <div className="mt-1 flex gap-1 text-center text-[11px] text-ink-faint">
        {labels.map((l, i) => (
          <span key={i} className={`num min-w-0 flex-1 truncate ${i === highlight ? "font-bold text-ink" : ""}`}>
            {l}
          </span>
        ))}
      </div>
      {caption && <figcaption className="mt-1 text-xs text-ink-soft">{caption}</figcaption>}
    </figure>
  );
}

/** Horizontal bars with a label column; good for probabilities and scores. */
export function HBars({
  rows,
  max,
  format = (v: number) => v.toFixed(2),
}: {
  rows: { label: ReactNode; value: number; color?: string; bold?: boolean }[];
  max?: number;
  format?: (v: number) => string;
}) {
  const m = max ?? Math.max(...rows.map((r) => Math.abs(r.value)), 1e-9);
  return (
    <div className="grid grid-cols-[auto_minmax(0,1fr)_auto] items-center gap-x-2 gap-y-1.5 text-sm">
      {rows.map((r, i) => (
        <div key={i} className="contents">
          <span className={`truncate ${r.bold ? "font-semibold text-ink" : "text-ink-soft"}`}>{r.label}</span>
          <div className="h-3 rounded-[2px]" style={{ background: "var(--rule)" }}>
            <div className="h-full rounded-[2px]" style={{ width: `${((Math.min(Math.abs(r.value), m) / m) * 100).toFixed(1)}%`, background: r.color ?? "var(--ink)" }} />
          </div>
          <span className={`num text-right text-xs ${r.bold ? "font-semibold text-ink" : "text-ink-faint"}`}>{format(r.value)}</span>
        </div>
      ))}
    </div>
  );
}

/** Segmented choice (single select). */
export function Choice<T extends string | number>({
  options,
  value,
  onChange,
  label,
  format = String,
}: {
  options: readonly T[];
  value: T;
  onChange: (v: T) => void;
  label: string;
  format?: (v: T) => string;
}) {
  return (
    <div className="segmented max-w-full overflow-x-auto" role="group" aria-label={label}>
      {options.map((o) => (
        <button key={String(o)} type="button" aria-pressed={o === value} onClick={() => onChange(o)} className="whitespace-nowrap">
          {format(o)}
        </button>
      ))}
    </div>
  );
}

/** Labelled range input. */
export function Range({
  label,
  value,
  min,
  max,
  step = 1,
  onChange,
  format = (v: number) => String(v),
}: {
  label: string;
  value: number;
  min: number;
  max: number;
  step?: number;
  onChange: (v: number) => void;
  format?: (v: number) => string;
}) {
  return (
    <label className="flex min-w-0 flex-col gap-1">
      <span className="field-label">
        {label} <span className="num text-ink">{format(value)}</span>
      </span>
      <input type="range" min={min} max={max} step={step} value={value} onChange={(e) => onChange(Number(e.target.value))} className="h-9" />
    </label>
  );
}

/** A short narration line that changes with the widget's state. */
export function Story({ children, minLines = 3 }: { children: ReactNode; minLines?: number }) {
  return (
    <p className="text-sm leading-relaxed text-ink-soft" style={{ minHeight: `${minLines * 1.625}em` }} aria-live="polite">
      {children}
    </p>
  );
}

/** Wraps a plot so a pointer can drag things around in data coordinates (extent = [x0, x1, y0, y1]). */
export function DragSurface({
  extent,
  onDown,
  onMove,
  onUp,
  children,
}: {
  extent: Extent;
  onDown: (p: XY) => void;
  onMove: (p: XY) => void;
  onUp: () => void;
  children: ReactNode;
}) {
  const toData = (e: PointerEvent<HTMLDivElement>): XY => {
    const r = e.currentTarget.getBoundingClientRect();
    const [x0, x1, y0, y1] = extent;
    const mx = (x1 - x0) * 0.015;
    const my = (y1 - y0) * 0.015;
    const clamp = (v: number, lo: number, hi: number, m: number) => Math.min(hi - m, Math.max(lo + m, v));
    return {
      x: clamp(x0 + ((e.clientX - r.left) / r.width) * (x1 - x0), x0, x1, mx),
      y: clamp(y1 - ((e.clientY - r.top) / r.height) * (y1 - y0), y0, y1, my),
    };
  };
  return (
    <div
      className="cursor-grab touch-none select-none active:cursor-grabbing"
      onPointerDown={(e) => {
        onDown(toData(e));
        try {
          e.currentTarget.setPointerCapture(e.pointerId); // keep dragging when the pointer leaves the plot
        } catch {
          /* capture is best-effort */
        }
      }}
      onPointerMove={(e) => onMove(toData(e))}
      onPointerUp={onUp}
      onPointerCancel={onUp}
    >
      {children}
    </div>
  );
}

/** Two-up layout for figure + side panel; stacks on small screens. */
export function Split({ children, ratio = "1fr_0.8fr" }: { children: ReactNode; ratio?: "1fr_0.8fr" | "1fr_1fr" | "1.2fr_1fr" | "1fr_1.2fr" }) {
  const cls =
    ratio === "1fr_1fr"
      ? "sm:grid-cols-2"
      : ratio === "1.2fr_1fr"
        ? "sm:grid-cols-[minmax(0,1.2fr)_minmax(0,1fr)]"
        : ratio === "1fr_1.2fr"
          ? "sm:grid-cols-[minmax(0,1fr)_minmax(0,1.2fr)]"
          : "sm:grid-cols-[minmax(0,1fr)_minmax(0,0.8fr)]";
  return <div className={`grid gap-4 ${cls}`}>{children}</div>;
}

/** Column of controls/readouts in a Split. */
export function Side({ children }: { children: ReactNode }) {
  return <div className="flex min-w-0 flex-col gap-4">{children}</div>;
}

/** Fixed-size SVG chart frame drawn in its own pixel units (no stretch), shown only after hydration by the caller. */
export function SvgBox({ w, h, label, children }: { w: number; h: number; label: string; children: ReactNode }) {
  return (
    <svg viewBox={`0 0 ${w} ${h}`} className="block h-auto w-full" role="img" aria-label={label}>
      {children}
    </svg>
  );
}

export interface Scales {
  /** data → svg units */
  sx: (x: number) => number;
  sy: (y: number) => number;
  /** svg viewBox size */
  W: number;
  H: number;
  extent: Extent;
}

/**
 * SVG plot in data coordinates (y up) with a fixed aspect. `render` gets the
 * scales and runs after hydration only. Optional pointer handlers receive data
 * coordinates, so points can be dragged or placed.
 */
export function DataPlot({
  extent,
  aspect = 0.7,
  label,
  render,
  axes = true,
  onDown,
  onMove,
  onUp,
  className = "",
}: {
  extent: Extent;
  aspect?: number;
  label: string;
  render: (s: Scales) => ReactNode;
  axes?: boolean;
  onDown?: (p: XY) => void;
  onMove?: (p: XY) => void;
  onUp?: () => void;
  className?: string;
}) {
  const hydrated = useHydrated();
  const W = 420;
  const H = Math.round(W * aspect);
  const [x0, x1, y0, y1] = extent;
  const sx = (x: number) => ((x - x0) / (x1 - x0)) * W;
  const sy = (y: number) => ((y1 - y) / (y1 - y0)) * H;
  const toData = (e: PointerEvent<SVGSVGElement>): XY => {
    const r = e.currentTarget.getBoundingClientRect();
    return { x: x0 + ((e.clientX - r.left) / r.width) * (x1 - x0), y: y1 - ((e.clientY - r.top) / r.height) * (y1 - y0) };
  };
  const interactive = Boolean(onDown);
  return (
    <svg
      viewBox={`0 0 ${W} ${H}`}
      className={`block h-auto w-full rounded-[4px] border border-rule bg-raised ${interactive ? "cursor-pointer touch-none select-none" : ""} ${className}`}
      role="img"
      aria-label={label}
      onPointerDown={
        onDown
          ? (e) => {
              onDown(toData(e));
              try {
                e.currentTarget.setPointerCapture(e.pointerId);
              } catch {
                /* best-effort */
              }
            }
          : undefined
      }
      onPointerMove={onMove ? (e) => onMove(toData(e)) : undefined}
      onPointerUp={onUp}
      onPointerCancel={onUp}
    >
      {axes && x0 < 0 && x1 > 0 && <line x1={sx(0)} x2={sx(0)} y1={0} y2={H} stroke="var(--rule)" />}
      {axes && y0 < 0 && y1 > 0 && <line x1={0} x2={W} y1={sy(0)} y2={sy(0)} stroke="var(--rule)" />}
      {hydrated && render({ sx, sy, W, H, extent })}
    </svg>
  );
}

/** Path string for y = f(x) across the extent, clipped to a little outside the plot. */
export function curvePath(s: Scales, f: (x: number) => number, n = 160): string {
  const [x0, x1, y0, y1] = s.extent;
  const pad = (y1 - y0) * 0.5;
  let d = "";
  for (let i = 0; i <= n; i++) {
    const x = x0 + (i / n) * (x1 - x0);
    const y = Math.max(y0 - pad, Math.min(y1 + pad, f(x)));
    d += `${i === 0 ? "M" : "L"}${s.sx(x).toFixed(1)},${s.sy(y).toFixed(1)}`;
  }
  return d;
}
