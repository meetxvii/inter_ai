"use client";

import { useMemo, useState } from "react";
import { LabFrame, LossMatrix, SeriesChips, lossColors, pct } from "@/components/losslab/common";
import { Note, Slider } from "@/components/viz/Controls";
import { PlaneView } from "@/components/viz/PlaneView";
import { createRng } from "@/lib/engine/random";
import { silhouette } from "@/lib/ml/losses";
import { usePalette } from "@/lib/viz/palette";
import { TOPICS, VOCAB } from "./algo";

const LOSSES = ["contrastive", "triplet", "infonce", "cosine"] as const;
type LossId = (typeof LOSSES)[number];
const NAMES: Record<LossId, string> = { contrastive: "Contrastive (pairs)", triplet: "Triplet", infonce: "InfoNCE", cosine: "Cosine embedding" };
const TOPIC_KEYS = Object.keys(TOPICS);
const LABELS = VOCAB.map((v) => TOPIC_KEYS.indexOf(v.topic));
const N = VOCAB.length;
type E = number[]; // flat [x0, y0, x1, y1, …]

const d2 = (e: E, i: number, j: number) => (e[2 * i] - e[2 * j]) ** 2 + (e[2 * i + 1] - e[2 * j + 1]) ** 2;
const norm = (e: E, i: number) => Math.hypot(e[2 * i], e[2 * i + 1]) || 1e-9;
const cos = (e: E, i: number, j: number) => (e[2 * i] * e[2 * j] + e[2 * i + 1] * e[2 * j + 1]) / (norm(e, i) * norm(e, j));

export function lossValue(id: LossId, e: E, margin: number, temp: number): number {
  let s = 0;
  switch (id) {
    case "contrastive":
      for (let i = 0; i < N; i++)
        for (let j = i + 1; j < N; j++) s += LABELS[i] === LABELS[j] ? d2(e, i, j) : Math.max(0, margin - Math.sqrt(d2(e, i, j) + 1e-12)) ** 2;
      return s / ((N * (N - 1)) / 2);
    case "triplet": {
      let n = 0;
      for (let a = 0; a < N; a++)
        for (let p = 0; p < N; p++) {
          if (p === a || LABELS[p] !== LABELS[a]) continue;
          for (let q = 0; q < N; q++) {
            if (LABELS[q] === LABELS[a]) continue;
            s += Math.max(0, d2(e, a, p) - d2(e, a, q) + margin);
            n++;
          }
        }
      return s / n;
    }
    case "infonce": {
      // supervised contrastive form on cosine similarity
      let n = 0;
      for (let a = 0; a < N; a++) {
        const sims = Array.from({ length: N }, (_, k) => (k === a ? -Infinity : cos(e, a, k) / temp));
        const m = Math.max(...sims);
        const lse = m + Math.log(sims.reduce((acc, v) => acc + (Number.isFinite(v) ? Math.exp(v - m) : 0), 0));
        for (let p = 0; p < N; p++) {
          if (p === a || LABELS[p] !== LABELS[a]) continue;
          s += lse - sims[p];
          n++;
        }
      }
      return s / n;
    }
    case "cosine":
      for (let i = 0; i < N; i++) for (let j = i + 1; j < N; j++) s += LABELS[i] === LABELS[j] ? 1 - cos(e, i, j) : Math.max(0, cos(e, i, j) - (1 - margin));
      return s / ((N * (N - 1)) / 2);
  }
}

/** Adam on the embedding table with central-difference gradients (21 × 2 parameters: cheap and loss-agnostic). */
export function trainEmbeddings(id: LossId, margin: number, temp: number, steps: number): E {
  const rng = createRng(3);
  let e: E = Array.from({ length: 2 * N }, () => rng.normal() * 0.4);
  const m = new Array(2 * N).fill(0);
  const v = new Array(2 * N).fill(0);
  const h = 1e-4;
  for (let t = 1; t <= steps; t++) {
    const g = e.map((_, k) => {
      const up = e.slice();
      const dn = e.slice();
      up[k] += h;
      dn[k] -= h;
      return (lossValue(id, up, margin, temp) - lossValue(id, dn, margin, temp)) / (2 * h);
    });
    e = e.map((x, k) => {
      m[k] = 0.9 * m[k] + 0.1 * g[k];
      v[k] = 0.999 * v[k] + 0.001 * g[k] * g[k];
      return x - (0.05 * (m[k] / (1 - 0.9 ** t))) / (Math.sqrt(v[k] / (1 - 0.999 ** t)) + 1e-8);
    });
  }
  return e;
}

export function metrics(e: E) {
  let hits = 0;
  for (let a = 0; a < N; a++) {
    let best = -1;
    for (let k = 0; k < N; k++) if (k !== a && (best < 0 || d2(e, a, k) < d2(e, a, best))) best = k;
    if (LABELS[best] === LABELS[a]) hits++;
  }
  const u = Array.from({ length: N }, (_, i) => [e[2 * i] / norm(e, i), e[2 * i + 1] / norm(e, i)]);
  let align = 0;
  let na = 0;
  let unif = 0;
  let nu = 0;
  for (let i = 0; i < N; i++)
    for (let j = i + 1; j < N; j++) {
      const dd = (u[i][0] - u[j][0]) ** 2 + (u[i][1] - u[j][1]) ** 2;
      unif += Math.exp(-2 * dd);
      nu++;
      if (LABELS[i] === LABELS[j]) {
        align += dd;
        na++;
      }
    }
  const pts = Array.from({ length: N }, (_, i) => ({ x: e[2 * i], y: e[2 * i + 1] }));
  return { recall1: hits / N, sil: silhouette(pts, LABELS, 3), align: align / na, unif: Math.log(unif / nu) };
}

export default function LossLab() {
  const palette = usePalette();
  const colors = lossColors(palette);
  const [margin, setMargin] = useState(1);
  const [temp, setTemp] = useState(0.2);
  const [sel, setSel] = useState<LossId>("triplet");
  const embs = useMemo(() => LOSSES.map((l) => trainEmbeddings(l, margin, temp, 90)), [margin, temp]);
  const e = embs[LOSSES.indexOf(sel)];
  const scale = Math.max(...Array.from({ length: N }, (_, i) => norm(e, i))) / 1.25;
  const rows = LOSSES.map((l, i) => ({ id: l, label: NAMES[l], color: colors[i] }));

  return (
    <LabFrame title="Four ways to teach “similar”" subtitle="The same 21-word, 2-D embedding table trained from the same start with each metric-learning loss, using topic labels (animals, colours, numbers) as the similarity signal.">
      <div className="flex flex-col gap-6">
        <div className="grid grid-cols-[minmax(0,1fr)] gap-6 lg:grid-cols-[13rem_minmax(0,1fr)_minmax(0,1fr)] lg:gap-8">
          <fieldset className="grid grid-cols-2 content-start gap-x-4 gap-y-3 lg:grid-cols-1">
            <legend className="sr-only">Settings</legend>
            <Slider label="Margin m =" value={margin} min={0.2} max={2} step={0.1} onChange={setMargin} format={(v) => v.toFixed(1)} />
            <Slider label="InfoNCE temperature τ =" value={temp} min={0.05} max={1} step={0.05} onChange={setTemp} format={(v) => v.toFixed(2)} />
            <div className="col-span-2 lg:col-span-1">
              <SeriesChips items={rows} selected={sel} onSelect={(id) => setSel(id as LossId)} />
            </div>
          </fieldset>
          <div className="min-w-0">
            <PlaneView
              points={Array.from({ length: N }, (_, i) => ({ x: e[2 * i] / scale, y: e[2 * i + 1] / scale, color: palette.categorical[LABELS[i]], r: 5 }))}
              overlay={<circle cx={0} cy={0} r={1} fill="none" stroke="var(--rule)" vectorEffect="non-scaling-stroke" />}
              label={`Embeddings learned with ${NAMES[sel]}, coloured by topic`}
            />
            <p className="mt-2 flex flex-wrap gap-x-3 text-xs text-ink-soft">
              {TOPIC_KEYS.map((t, k) => (
                <span key={t} style={{ color: palette.categorical[k] }}>
                  ● {t}
                </span>
              ))}
              <span className="text-ink-faint">(colours are topic ids; plot rescaled to fit)</span>
            </p>
          </div>
          <div className="flex min-w-0 flex-col gap-3">
            <h4 className="rail-heading">What each loss asks for</h4>
            <Note>
              Contrastive: pull same-topic pairs together, push others at least m apart. Triplet: only the <em>ranking</em> matters, so each positive must be closer than each negative by m. InfoNCE: classify the positive among all others by cosine similarity, sharpened by τ. Cosine:
              same as contrastive, but on angles only.
            </Note>
            <Note>Cosine-based losses ignore vector length, so their points can sit anywhere along a direction: compare the spread from the centre.</Note>
          </div>
        </div>
        <LossMatrix
          rows={rows}
          cols={[
            { id: "r1", label: "Recall@1", better: "high", fmt: pct, title: "Is each word's nearest neighbour from the same topic?" },
            { id: "sil", label: "Silhouette", better: "high", title: "Cluster separation by topic (Euclidean)" },
            { id: "al", label: "Alignment", better: "low", title: "Mean squared distance between same-topic pairs after normalising to the unit circle" },
            { id: "un", label: "Uniformity", better: "low", title: "log mean exp(−2‖u−v‖²) over all pairs on the unit circle: lower = more spread out" },
          ]}
          values={embs.map((x) => {
            const m = metrics(x);
            return [m.recall1, m.sil, m.align, m.unif];
          })}
          selected={sel}
          onSelect={(id) => setSel(id as LossId)}
          caption="After 90 Adam steps from the same random start"
        />
      </div>
    </LabFrame>
  );
}
