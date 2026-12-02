"use client";

import { useMemo, useState } from "react";
import { LabFrame, LossMatrix, SeriesChips, lossColors } from "@/components/losslab/common";
import { Note, Slider } from "@/components/viz/Controls";
import { PlaneView } from "@/components/viz/PlaneView";
import { makeCorrelated } from "@/lib/datasets/unlabeled2d";
import { median, type Pt } from "@/lib/ml/losses";
import { usePalette } from "@/lib/viz/palette";

const TRUE_ANGLE = Math.PI / 6;
const METHODS = ["pca", "l1", "yx", "xy"] as const;
type Method = (typeof METHODS)[number];
const NAMES: Record<Method, string> = { pca: "PCA (orthogonal L2)", l1: "Orthogonal L1", yx: "OLS y | x", xy: "OLS x | y" };

/** A fitted line: centre c and unit direction at angle θ, plus how residuals are measured. */
interface Line {
  c: Pt;
  theta: number;
  proj: (p: Pt) => Pt;
}

const orthProj = (c: Pt, th: number) => (p: Pt) => {
  const vx = Math.cos(th);
  const vy = Math.sin(th);
  const t = (p.x - c.x) * vx + (p.y - c.y) * vy;
  return { x: c.x + t * vx, y: c.y + t * vy };
};

function fitLine(m: Method, pts: Pt[]): Line {
  const n = pts.length;
  const mx = pts.reduce((s, p) => s + p.x, 0) / n;
  const my = pts.reduce((s, p) => s + p.y, 0) / n;
  let sxx = 0;
  let syy = 0;
  let sxy = 0;
  for (const p of pts) {
    sxx += (p.x - mx) ** 2;
    syy += (p.y - my) ** 2;
    sxy += (p.x - mx) * (p.y - my);
  }
  switch (m) {
    case "pca": {
      const c = { x: mx, y: my };
      const th = 0.5 * Math.atan2(2 * sxy, sxx - syy);
      return { c, theta: th, proj: orthProj(c, th) };
    }
    case "l1": {
      const c = { x: median(pts.map((p) => p.x)), y: median(pts.map((p) => p.y)) };
      const cost = (th: number) => pts.reduce((s, p) => s + Math.abs(-(p.x - c.x) * Math.sin(th) + (p.y - c.y) * Math.cos(th)), 0);
      let best = 0;
      for (let i = 0; i < 360; i++) if (cost((i / 360) * Math.PI) < cost(best)) best = (i / 360) * Math.PI;
      for (let step = Math.PI / 720; step > 1e-5; step /= 2) for (const d of [-step, step]) if (cost(best + d) < cost(best)) best += d;
      return { c, theta: best, proj: orthProj(c, best) };
    }
    case "yx": {
      const a = sxy / sxx;
      const c = { x: mx, y: my };
      return { c, theta: Math.atan(a), proj: (p) => ({ x: p.x, y: my + a * (p.x - mx) }) };
    }
    case "xy": {
      const a = sxy / syy; // x = mx + a (y − my)
      const c = { x: mx, y: my };
      return { c, theta: Math.atan2(1, a), proj: (p) => ({ x: mx + a * (p.y - my), y: p.y }) };
    }
  }
}

const angleDiff = (a: number, b: number) => {
  const d = Math.abs((((a - b) % Math.PI) + Math.PI) % Math.PI);
  return (Math.min(d, Math.PI - d) * 180) / Math.PI;
};

export default function LossLab() {
  const palette = usePalette();
  const colors = lossColors(palette);
  const [minor, setMinor] = useState(0.2);
  const [nOut, setNOut] = useState(0);
  const [sel, setSel] = useState<Method>("pca");

  const pts = useMemo(() => {
    const base = makeCorrelated({ n: 120, angle: TRUE_ANGLE, major: 0.55, minor, seed: 4 });
    const outliers = [
      [-0.9, 1.2],
      [-1.1, 1.0],
      [-0.7, 1.3],
      [-1.2, 1.25],
      [-0.95, 0.85],
      [-1.3, 1.1],
      [-0.8, 1.05],
      [-1.05, 1.35],
    ].slice(0, nOut);
    return [...base, ...outliers.map(([x, y]) => ({ x, y }))];
  }, [minor, nOut]);
  const lines = useMemo(() => METHODS.map((m) => fitLine(m, pts)), [pts]);

  const total = (() => {
    const n = pts.length;
    const mx = pts.reduce((s, p) => s + p.x, 0) / n;
    const my = pts.reduce((s, p) => s + p.y, 0) / n;
    return pts.reduce((s, p) => s + (p.x - mx) ** 2 + (p.y - my) ** 2, 0) / n;
  })();
  const values = lines.map((L) => {
    const proj = orthProj(L.c, L.theta);
    const vx = Math.cos(L.theta);
    const vy = Math.sin(L.theta);
    const n = pts.length;
    const t = pts.map((p) => (p.x - L.c.x) * vx + (p.y - L.c.y) * vy);
    const tm = t.reduce((a, b) => a + b, 0) / n;
    const evr = t.reduce((s, v) => s + (v - tm) ** 2, 0) / n / total;
    const d = pts.map((p) => Math.hypot(p.x - proj(p).x, p.y - proj(p).y));
    return [evr, d.reduce((s, v) => s + v * v, 0) / n, d.reduce((s, v) => s + v, 0) / n, angleDiff(L.theta, TRUE_ANGLE)];
  });
  const rows = METHODS.map((m, i) => ({ id: m, label: NAMES[m], color: colors[i] }));
  const selLine = lines[METHODS.indexOf(sel)];

  return (
    <LabFrame title="One cloud, four best lines" subtitle="Each line minimises a different error: squared or absolute, measured perpendicular to the line, vertically, or horizontally.">
      <div className="flex flex-col gap-6">
        <div className="grid grid-cols-[minmax(0,1fr)] gap-6 lg:grid-cols-[13rem_minmax(0,1.2fr)_minmax(0,1fr)] lg:gap-8">
          <fieldset className="grid grid-cols-2 content-start gap-x-4 gap-y-3 lg:grid-cols-1">
            <legend className="sr-only">Settings</legend>
            <Slider label="Spread across the axis" value={minor} min={0.02} max={0.45} step={0.01} onChange={setMinor} format={(v) => v.toFixed(2)} />
            <Slider label="Outliers (top left)" value={nOut} min={0} max={8} step={1} onChange={setNOut} />
          </fieldset>
          <div className="min-w-0">
            <PlaneView
              points={pts.map((p, i) => ({ x: p.x, y: p.y, color: palette.ink, r: 2.8, ring: i >= pts.length - nOut }))}
              contours={lines.map((L, i) => ({
                f: (x: number, y: number) => -(x - L.c.x) * Math.sin(L.theta) + (y - L.c.y) * Math.cos(L.theta),
                level: 0,
                color: colors[i],
                width: METHODS[i] === sel ? 3.25 : 1.4,
              }))}
              overlay={pts.map((p, i) => {
                const q = selLine.proj(p);
                return <line key={i} x1={p.x} y1={p.y} x2={q.x} y2={q.y} stroke="var(--bwd)" strokeOpacity={0.7} strokeWidth={1} vectorEffect="non-scaling-stroke" />;
              })}
              label={`Best-fit lines under four losses; residuals of ${NAMES[sel]} drawn in orange`}
            />
            <div className="mt-3">
              <SeriesChips items={rows} selected={sel} onSelect={(id) => setSel(id as Method)} />
            </div>
          </div>
          <div className="flex min-w-0 flex-col gap-3">
            <h4 className="rail-heading">What each line measures</h4>
            <Note>
              Orange segments are the residuals the highlighted method minimises: perpendicular for PCA and L1, vertical for OLS y | x, horizontal for OLS x | y. The true main axis of the cloud is at 30°.
            </Note>
            <Note>PCA is the line with the smallest squared perpendicular error, which is why it also captures the most variance: the two are the same objective.</Note>
          </div>
        </div>
        <LossMatrix
          rowHeader="Fitted by"
          rows={rows}
          cols={[
            { id: "evr", label: "Explained var.", better: "high", fmt: (v) => `${(v * 100).toFixed(1)}%`, title: "Variance of the projections onto the line / total variance" },
            { id: "mse", label: "Recon. MSE", better: "low", title: "Mean squared perpendicular distance" },
            { id: "mae", label: "Recon. MAE", better: "low", title: "Mean absolute perpendicular distance" },
            { id: "ang", label: "Angle error", better: "low", fmt: (v) => `${v.toFixed(1)}°`, title: "Angle between the line and the true 30° axis" },
          ]}
          values={values}
          selected={sel}
          onSelect={(id) => setSel(id as Method)}
          caption="Every line scored on every metric"
        />
      </div>
    </LabFrame>
  );
}
