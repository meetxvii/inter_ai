"use client";

export interface Series {
  label: string;
  data: { x: number; y: number }[];
  color?: string;
  dash?: string;
}

interface Props {
  series: Series[];
  height?: number;
  /** Fixed y range; defaults to [0, max]. */
  yRange?: [number, number];
  /** Vertical marker (e.g. the current k). */
  markerX?: number;
  xLabel?: string;
  label: string;
}

/** Small multi-series line chart in ink (series are distinguished by dash, not hue). */
export function SeriesChart({ series, height = 120, yRange, markerX, xLabel, label }: Props) {
  const W = 300;
  const H = height;
  const pad = 4;
  const all = series.flatMap((s) => s.data).filter((d) => Number.isFinite(d.y));
  const xMin = Math.min(...all.map((d) => d.x), markerX ?? Infinity);
  const xMax = Math.max(...all.map((d) => d.x), markerX ?? -Infinity, xMin + 1);
  const [yMin, yMax] = yRange ?? [0, Math.max(1e-6, ...all.map((d) => d.y))];
  const x = (v: number) => pad + ((v - xMin) / (xMax - xMin)) * (W - 2 * pad);
  const y = (v: number) => H - pad - ((Math.min(Math.max(v, yMin), yMax) - yMin) / (yMax - yMin)) * (H - 2 * pad);
  const line = (s: Series) =>
    s.data
      .filter((d) => Number.isFinite(d.y))
      .map((d, i) => `${i === 0 ? "M" : "L"}${x(d.x).toFixed(1)},${y(d.y).toFixed(1)}`)
      .join("");
  return (
    <figure>
      <svg viewBox={`0 0 ${W} ${H}`} preserveAspectRatio="none" className="block w-full border-b border-l border-rule" style={{ height: H }} role="img" aria-label={label}>
        {markerX !== undefined && <line x1={x(markerX)} x2={x(markerX)} y1={0} y2={H} stroke="var(--rule)" strokeWidth={2} vectorEffect="non-scaling-stroke" />}
        {series.map((s) => (
          <path key={s.label} d={line(s)} fill="none" stroke={s.color ?? "var(--ink)"} strokeWidth={1.75} strokeDasharray={s.dash} vectorEffect="non-scaling-stroke" />
        ))}
      </svg>
      <figcaption className="mt-2 flex flex-wrap gap-x-4 gap-y-1 text-xs text-ink-soft">
        {series.map((s) => (
          <span key={s.label} className="flex items-center gap-1.5">
            <svg width="16" height="4" aria-hidden="true">
              <line x1="0" y1="2" x2="16" y2="2" stroke={s.color ?? "var(--ink)"} strokeWidth="2" strokeDasharray={s.dash} />
            </svg>
            {s.label}
          </span>
        ))}
        {xLabel && <span className="ml-auto text-ink-faint">{xLabel}</span>}
      </figcaption>
    </figure>
  );
}
