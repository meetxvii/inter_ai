"use client";

interface Series {
  step: number;
  train: number;
  test?: number;
}

/** Train (solid) vs test (dashed) loss over steps. Ink only: loss curves aren't class data. */
export function LossChart({ data, height = 120 }: { data: Series[]; height?: number }) {
  const W = 300;
  const H = height;
  const pad = 4;
  const last = data[data.length - 1];
  const maxStep = Math.max(1, last?.step ?? 1);
  const maxLoss = Math.max(0.05, ...data.map((d) => Math.max(d.train, d.test ?? 0)).filter(Number.isFinite));
  const x = (s: number) => pad + (s / maxStep) * (W - 2 * pad);
  const y = (v: number) => H - pad - (Math.min(v, maxLoss) / maxLoss) * (H - 2 * pad);
  const line = (key: "train" | "test") =>
    data
      .filter((d) => d[key] !== undefined && Number.isFinite(d[key]))
      .map((d, i) => `${i === 0 ? "M" : "L"}${x(d.step).toFixed(1)},${y(d[key]!).toFixed(1)}`)
      .join("");

  return (
    <figure>
      <svg
        viewBox={`0 0 ${W} ${H}`}
        preserveAspectRatio="none"
        className="block w-full border-b border-l border-rule"
        style={{ height: H }}
        role="img"
        aria-label={last ? `Loss curve: train ${last.train.toFixed(3)}${last.test !== undefined ? `, test ${last.test.toFixed(3)}` : ""} at step ${last.step}` : "Loss curve"}
      >
        <path d={line("test")} fill="none" stroke="var(--ink-faint)" strokeWidth="1.5" strokeDasharray="4 3" vectorEffect="non-scaling-stroke" />
        <path d={line("train")} fill="none" stroke="var(--ink)" strokeWidth="1.75" vectorEffect="non-scaling-stroke" />
      </svg>
      <figcaption className="mt-2 flex gap-4 text-xs text-ink-soft">
        <span className="flex items-center gap-1.5">
          <svg width="16" height="4" aria-hidden="true">
            <line x1="0" y1="2" x2="16" y2="2" stroke="var(--ink)" strokeWidth="2" />
          </svg>
          Train loss
        </span>
        <span className="flex items-center gap-1.5">
          <svg width="16" height="4" aria-hidden="true">
            <line x1="0" y1="2" x2="16" y2="2" stroke="var(--ink-faint)" strokeWidth="2" strokeDasharray="4 3" />
          </svg>
          Test loss
        </span>
      </figcaption>
    </figure>
  );
}
