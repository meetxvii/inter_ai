"use client";

/**
 * Mini-interactives for explain.mdx. Running example: people's height and
 * weight, summarised by one "body size" number; then test scores in 10 subjects.
 */
import { useMemo, useState } from "react";
import { ExplainFigure } from "@/components/explain/ExplainFigure";
import { Bars, Choice, DataPlot, HBars, Range, Readout, Side, Split, Story } from "@/components/explain/widgets";
import { makeCorrelated } from "@/lib/datasets/unlabeled2d";
import { createRng } from "@/lib/engine/random";
import { type XY, fitPca, pc1Angle, projectedVariance, reconstructionError, standardise } from "./algo";

/** Height (x) and weight (y), both already in comparable standardised units. */
const PEOPLE: XY[] = makeCorrelated({ n: 60, angle: 0.62, major: 0.55, minor: 0.14, seed: 8 });
const EXT: [number, number, number, number] = [-1.4, 1.4, -1.1, 1.1];

/* ------------------------------------------------------------------ 1 */

/** Rotate a line; each person is squashed onto it. Keep as much spread as possible. */
export function BestDirection() {
  const pca = useMemo(() => fitPca(PEOPLE), []);
  const [theta, setTheta] = useState(-0.4);
  const kept = projectedVariance(pca, theta) / pca.total;
  const lost = reconstructionError(PEOPLE, pca, theta) / pca.total;
  const vx = Math.cos(theta);
  const vy = Math.sin(theta);
  const proj = PEOPLE.map((p) => {
    const t = (p.x - pca.mean.x) * vx + (p.y - pca.mean.y) * vy;
    return { t, x: pca.mean.x + t * vx, y: pca.mean.y + t * vy };
  });
  return (
    <ExplainFigure title="One number to describe each person" tryThis="Turn the line until the dots on the strip below are as spread out as possible. Notice the grey lines get shortest at the same angle.">
      <Split ratio="1.2fr_1fr">
        <div className="flex min-w-0 flex-col gap-2">
          <DataPlot
            extent={EXT}
            aspect={0.78}
            axes={false}
            label="People by height and weight, each squashed onto a rotating line"
            render={(s) => (
              <>
                <line x1={s.sx(pca.mean.x - 3 * vx)} y1={s.sy(pca.mean.y - 3 * vy)} x2={s.sx(pca.mean.x + 3 * vx)} y2={s.sy(pca.mean.y + 3 * vy)} stroke="var(--ink)" strokeWidth={2} />
                {PEOPLE.map((p, i) => (
                  <line key={`l${i}`} x1={s.sx(p.x)} y1={s.sy(p.y)} x2={s.sx(proj[i].x)} y2={s.sy(proj[i].y)} stroke="var(--ink-faint)" strokeWidth={1} />
                ))}
                {PEOPLE.map((p, i) => (
                  <circle key={i} cx={s.sx(p.x)} cy={s.sy(p.y)} r={4} fill="var(--ink)" stroke="var(--paper-raised)" />
                ))}
                {proj.map((p, i) => (
                  <circle key={`p${i}`} cx={s.sx(p.x)} cy={s.sy(p.y)} r={2.2} fill="var(--ink-soft)" />
                ))}
                <text x={s.W - 6} y={s.H - 6} fontSize={11} textAnchor="end" fill="var(--ink-faint)">height →</text>
                <text x={6} y={14} fontSize={11} fill="var(--ink-faint)">↑ weight</text>
              </>
            )}
          />
          <DataPlot
            extent={[-1.6, 1.6, -1, 1]}
            aspect={0.1}
            axes={false}
            label="The single number kept for each person"
            render={(s) => (
              <>
                <line x1={0} x2={s.W} y1={s.sy(0)} y2={s.sy(0)} stroke="var(--rule)" />
                {proj.map((p, i) => (
                  <circle key={i} cx={s.sx(p.t)} cy={s.sy(0)} r={3} fill="var(--ink)" fillOpacity={0.6} />
                ))}
              </>
            )}
          />
          <p className="text-xs text-ink-faint">The strip: each person’s single number (their position along the line).</p>
        </div>
        <Side>
          <Range label="Angle of the line:" value={theta} min={-Math.PI / 2} max={Math.PI / 2} step={0.02} onChange={setTheta} format={(v) => `${((v * 180) / Math.PI).toFixed(0)}°`} />
          <Readout
            items={[
              { label: "Spread kept", value: `${(kept * 100).toFixed(0)}%` },
              { label: "Information lost", value: `${(lost * 100).toFixed(0)}%` },
            ]}
          />
          <Story>
            {kept > 0.97 * (pca.values[0] / pca.total)
              ? "This is the first principal component: the direction of greatest spread. Here it means ‘overall body size’: tall and heavy at one end, short and light at the other."
              : kept < 0.3
                ? "Along this direction everyone looks about the same: the strip is bunched up and the long grey lines show how much is thrown away."
                : "Better, but a different angle keeps more of the differences between people."}
          </Story>
          <button type="button" className="btn btn-primary self-start" onClick={() => setTheta(pc1Angle(pca) > Math.PI / 2 ? pc1Angle(pca) - Math.PI : pc1Angle(pca))}>
            Find PCA’s direction
          </button>
        </Side>
      </Split>
    </ExplainFigure>
  );
}

/* ------------------------------------------------------------------ 2 */

/** Height in metres and income in thousands: without rescaling, income takes over PC1. */
const RAW: XY[] = (() => {
  const rng = createRng(9);
  return Array.from({ length: 80 }, () => {
    const h = 1.72 + rng.normal() * 0.09; // metres
    const inc = 45 + rng.normal() * 18 + (h - 1.72) * 40; // thousands, weakly related to height
    return { x: h, y: inc };
  });
})();

export function ScaleFirst() {
  const [mode, setMode] = useState<"raw" | "std">("raw");
  const data = useMemo(() => (mode === "raw" ? RAW.map((p) => ({ x: p.x, y: p.y })) : standardise(RAW)), [mode]);
  const pca = useMemo(() => fitPca(data), [data]);
  const share = pca.values[0] / pca.total;
  const v = pca.vectors[0];
  return (
    <ExplainFigure title="Metres against thousands" tryThis="Switch between raw numbers and rescaled. What is PCA’s ‘most important direction’ made of?">
      <div className="mb-3">
        <Choice label="Units" options={["raw", "std"] as const} value={mode} onChange={setMode} format={(m) => (m === "raw" ? "Raw: metres and thousands" : "Rescaled first")} />
      </div>
      <Split>
        <div className="flex min-w-0 flex-col gap-3">
          <p className="text-sm font-semibold">PC1 is made of:</p>
          <HBars
            rows={[
              { label: "Height", value: v.x * v.x * 100 },
              { label: "Income", value: v.y * v.y * 100 },
            ]}
            max={100}
            format={(x) => `${x.toFixed(x < 1 && x > 0 ? 2 : 0)}%`}
          />
          <Readout items={[{ label: "Share of all spread on PC1", value: `${(share * 100).toFixed(share > 0.999 ? 2 : 0)}%` }]} />
        </div>
        <Side>
          <Story minLines={7}>
            {mode === "raw"
              ? "Height varies by a few centimetres, income by thousands. In raw numbers income’s spread is tens of thousands of times bigger, so PCA declares income the only thing that matters and says it ‘explains’ almost 100%. That says nothing about people; it’s just the units."
              : "After rescaling both to the same spread, PCA weighs them fairly. PC1 now mixes height and income (they are slightly related in this data), and explains a more honest share."}
          </Story>
        </Side>
      </Split>
    </ExplainFigure>
  );
}

/* ------------------------------------------------------------------ 3 */

const SUBJECTS = ["Maths", "Physics", "Chemistry", "Computing", "Biology", "English", "History", "French", "Art", "Music"];

/** 300 students' scores in 10 subjects, driven by 2 hidden traits plus noise. */
function scores(): number[][] {
  const rng = createRng(77);
  const load = SUBJECTS.map((_, j) => ({ g: 0.7, q: j < 5 ? 0.55 - j * 0.08 : -(0.35 + (j - 5) * 0.05) }));
  return Array.from({ length: 300 }, () => {
    const g = rng.normal();
    const q = rng.normal();
    return load.map((l) => l.g * g + l.q * q + rng.normal() * 0.45);
  });
}

/** Eigenvalues of a symmetric matrix by power iteration with deflation (fine for 10×10). */
function eigen(cov: number[][]): { values: number[]; vectors: number[][] } {
  const n = cov.length;
  let A = cov.map((r) => r.slice());
  const values: number[] = [];
  const vectors: number[][] = [];
  for (let k = 0; k < n; k++) {
    let v = Array.from({ length: n }, (_, i) => 1 / Math.sqrt(n) + (i === k ? 0.1 : 0));
    let lambda = 0;
    for (let it = 0; it < 500; it++) {
      const w = A.map((r) => r.reduce((s, a, j) => s + a * v[j], 0));
      const norm = Math.hypot(...w) || 1;
      lambda = norm;
      v = w.map((x) => x / norm);
    }
    values.push(lambda);
    vectors.push(v);
    A = A.map((r, i) => r.map((a, j) => a - lambda * v[i] * v[j]));
  }
  return { values, vectors };
}

export function HowManyComponents() {
  const { values, vectors } = useMemo(() => {
    const X = scores();
    const n = X.length;
    const mean = SUBJECTS.map((_, j) => X.reduce((s, r) => s + r[j], 0) / n);
    const cov = SUBJECTS.map((_, a) => SUBJECTS.map((_, b) => X.reduce((s, r) => s + (r[a] - mean[a]) * (r[b] - mean[b]), 0) / (n - 1)));
    return eigen(cov);
  }, []);
  const total = values.reduce((a, b) => a + b, 0);
  const [k, setK] = useState(2);
  const cum = values.slice(0, k).reduce((a, b) => a + b, 0) / total;
  // Eigenvector signs are arbitrary: orient PC1 so the loadings sum positive, PC2 so Maths is positive.
  const sign = (i: number) => Math.sign(i === 0 ? vectors[0].reduce((a, b) => a + b, 0) : vectors[i][0]) || 1;
  const pc = (i: number) => vectors[i].map((w, j) => ({ s: SUBJECTS[j], w: w * sign(i) }));
  return (
    <ExplainFigure title="Ten school subjects, how many numbers?" tryThis="Slide to keep 1, 2, then 3 components. Where does adding another stop paying off?">
      <Split>
        <div className="flex min-w-0 flex-col gap-3">
          <Bars values={values.map((v) => (v / total) * 100)} labels={values.map((_, i) => String(i + 1))} highlight={k - 1} colors={values.map((_, i) => (i < k ? "var(--ink)" : "var(--rule)"))} format={(v) => v.toFixed(0)} caption="% of all the differences between students captured by each component, PC1 to PC10 (a scree plot)" />
          <div className="grid grid-cols-2 gap-3 text-xs">
            {[0, 1].map((i) => (
              <div key={i}>
                <p className="mb-1 font-semibold">PC{i + 1} mixes:</p>
                {pc(i).map((r) => (
                  <div key={r.s} className="flex items-center gap-1.5">
                    <span className="w-16 truncate text-ink-soft">{r.s}</span>
                    <div className="relative h-2 flex-1">
                      <div className="absolute inset-y-0 left-1/2 border-l border-rule" />
                      <div className="absolute inset-y-0" style={{ background: r.w >= 0 ? "var(--fwd)" : "var(--bwd)", width: `${(Math.min(1, Math.abs(r.w) / 0.6) * 50).toFixed(1)}%`, ...(r.w >= 0 ? { left: "50%" } : { right: "50%" }) }} />
                    </div>
                  </div>
                ))}
              </div>
            ))}
          </div>
        </div>
        <Side>
          <Range label="Components kept:" value={k} min={1} max={10} onChange={setK} />
          <Readout items={[{ label: "Numbers per student", value: `${k} instead of 10` }, { label: "Differences kept", value: `${(cum * 100).toFixed(0)}%` }]} />
          <Story minLines={7}>
            PC1 weighs every subject positively (blue): it is an “all-round ability” score. PC2 is positive for the sciences and negative (orange) for languages and arts: a “sciences versus humanities” score. Two numbers capture most of what ten exam marks say; the rest is mostly day-to-day noise.
          </Story>
        </Side>
      </Split>
    </ExplainFigure>
  );
}
