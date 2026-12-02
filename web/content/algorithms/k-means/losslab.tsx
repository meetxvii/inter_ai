"use client";

import { useMemo, useState } from "react";
import { LabFrame, LossMatrix, SeriesChips, XYPlot, lossColors } from "@/components/losslab/common";
import { Note, Select, Slider } from "@/components/viz/Controls";
import { PlaneView, type PlanePoint } from "@/components/viz/PlaneView";
import { CLUSTER_DATASETS, makeClusters, type ClusterDataset } from "@/lib/datasets/unlabeled2d";
import { adjustedRand, cluster, type ClusterObjective } from "@/lib/ml/cluster";
import { calinskiHarabasz, daviesBouldin, inertia, silhouette, type Pt } from "@/lib/ml/losses";
import { usePalette } from "@/lib/viz/palette";

const OBJ: ClusterObjective[] = ["kmeans", "kmedians"];
const OBJ_NAMES: Record<ClusterObjective, string> = { kmeans: "k-means (L2²)", kmedians: "k-medians (L1)" };
const KS = [2, 3, 4, 5, 6, 7, 8];
export const OUTLIER_SPOTS: Pt[] = [
  [1.35, 1.35],
  [1.4, 1.2],
  [1.25, 1.45],
  [1.45, 1.4],
  [1.3, 1.25],
  [1.2, 1.35],
  [1.4, 1.5],
  [1.5, 1.3],
  [1.35, 1.2],
  [1.25, 1.3],
].map(([x, y]) => ({ x, y }));

export function score(points: Pt[], labels: number[], centers: Pt[], k: number, truth: number[]) {
  return {
    sse: inertia(points, labels, centers),
    sil: silhouette(points, labels, k),
    db: daviesBouldin(points, labels, centers),
    ch: calinskiHarabasz(points, labels, centers),
    ari: adjustedRand(truth, labels),
  };
}

export default function LossLab() {
  const palette = usePalette();
  const colors = lossColors(palette);
  const [dataset, setDataset] = useState<ClusterDataset>("blobs3");
  const [k, setK] = useState(3);
  const [nOut, setNOut] = useState(0);
  const [obj, setObj] = useState<ClusterObjective>("kmeans");

  const base = useMemo(() => makeClusters(dataset, { seed: 5 }), [dataset]);
  const points = useMemo(() => [...base, ...OUTLIER_SPOTS.slice(0, nOut)], [base, nOut]);
  const truth = useMemo(() => [...base.map((p) => p.truth ?? 0), ...OUTLIER_SPOTS.slice(0, nOut).map(() => 99)], [base, nOut]);

  const sweep = useMemo(
    () =>
      OBJ.map((o) =>
        KS.map((kk) => {
          const c = cluster(points, kk, o);
          return { k: kk, c, ...score(points, c.labels, c.centers, kk, truth) };
        }),
      ),
    [points, truth],
  );
  const cur = OBJ.map((o, i) => sweep[i].find((r) => r.k === k)!);
  const selRun = cur[OBJ.indexOf(obj)];
  const s = sweep[OBJ.indexOf(obj)];
  const norm = (f: (r: (typeof s)[number]) => number) => {
    const vals = s.map(f);
    const lo = Math.min(...vals);
    const hi = Math.max(...vals);
    return s.map((r, i) => ({ x: r.k, y: hi - lo > 1e-12 ? (vals[i] - lo) / (hi - lo) : 0.5 }));
  };
  const best = {
    sil: s.reduce((a, b) => (b.sil > a.sil ? b : a)).k,
    db: s.reduce((a, b) => (b.db < a.db ? b : a)).k,
    ch: s.reduce((a, b) => (b.ch > a.ch ? b : a)).k,
  };

  const pts: PlanePoint[] = points.map((p, i) => ({ x: p.x, y: p.y, color: palette.categorical[selRun.c.labels[i] % palette.categorical.length], r: 3, ring: i >= base.length }));
  const centres: PlanePoint[] = selRun.c.centers.map((c, j) => ({ x: c.x, y: c.y, color: palette.categorical[j % palette.categorical.length], r: 7, hollow: true, ring: true }));

  return (
    <LabFrame title="Objectives and the indices that judge them" subtitle="k-means and k-medians run for every k from 2 to 8 (best of 4 seeded restarts each), scored with internal and external indices.">
      <div className="flex flex-col gap-6">
        <div className="grid grid-cols-[minmax(0,1fr)] gap-6 lg:grid-cols-[13rem_minmax(0,1.1fr)_minmax(0,1fr)] lg:gap-8">
          <fieldset className="grid grid-cols-2 content-start gap-x-4 gap-y-3 lg:grid-cols-1">
            <legend className="sr-only">Settings</legend>
            <Select label="Data" value={dataset} options={Object.keys(CLUSTER_DATASETS) as ClusterDataset[]} onChange={setDataset} format={(d) => CLUSTER_DATASETS[d]} />
            <Slider label="k =" value={k} min={2} max={8} step={1} onChange={setK} />
            <Slider label="Outliers (top right)" value={nOut} min={0} max={10} step={1} onChange={setNOut} />
          </fieldset>
          <div className="min-w-0">
            <PlaneView extent={[-1.6, 1.6, -1.6, 1.6]} points={[...pts, ...centres]} label={`${OBJ_NAMES[obj]} clustering with k = ${k}; hollow rings are centres`} />
            <div className="mt-3">
              <SeriesChips items={OBJ.map((o, i) => ({ id: o, label: OBJ_NAMES[o], color: colors[i] }))} selected={obj} onSelect={(id) => setObj(id as ClusterObjective)} />
            </div>
            <div className="mt-2">
              <Note>Colours are cluster ids. Hollow rings mark the centres: means for k-means, coordinate-wise medians for k-medians. Ringed dots are the outliers.</Note>
            </div>
          </div>
          <div className="flex min-w-0 flex-col gap-3">
            <h4 className="rail-heading">Indices vs k for {OBJ_NAMES[obj]} (each scaled to 0–1)</h4>
            <XYPlot
              series={[
                { id: "sse", data: norm((r) => r.sse), color: palette.inkFaint, dash: "4 3" },
                { id: "sil", data: norm((r) => r.sil), color: colors[0], width: 2.25 },
                { id: "db", data: norm((r) => r.db), color: colors[1], width: 2.25 },
                { id: "ch", data: norm((r) => r.ch), color: colors[2], width: 2.25 },
              ]}
              points={[{ x: k, y: norm((r) => r.sil)[k - 2].y, color: colors[0] }]}
              xRange={[2, 8]}
              yRange={[-0.05, 1.05]}
              height={190}
              xLabel="k"
              label="Inertia, silhouette, Davies-Bouldin and Calinski-Harabasz against k"
            />
            <p className="flex flex-wrap gap-x-3 text-xs text-ink-soft">
              <span>┅ inertia (always falls)</span>
              <span style={{ color: colors[0] }}>━ silhouette ↑ best k = {best.sil}</span>
              <span style={{ color: colors[1] }}>━ Davies–Bouldin ↓ best k = {best.db}</span>
              <span style={{ color: colors[2] }}>━ Calinski–Harabasz ↑ best k = {best.ch}</span>
            </p>
          </div>
        </div>
        <LossMatrix
          rowHeader="Objective"
          rows={OBJ.map((o, i) => ({ id: o, label: OBJ_NAMES[o], color: colors[i] }))}
          cols={[
            { id: "sse", label: "Inertia", better: "low", title: "Sum of squared distances to the centres" },
            { id: "sil", label: "Silhouette", better: "high" },
            { id: "db", label: "Davies–Bouldin", better: "low" },
            { id: "ch", label: "Calinski–H.", better: "high" },
            { id: "ari", label: "ARI vs truth", better: "high", title: "Adjusted Rand index against the generating groups (outliers count as their own group)" },
          ]}
          values={cur.map((r) => [r.sse, r.sil, r.db, r.ch, r.ari])}
          selected={obj}
          onSelect={(id) => setObj(id as ClusterObjective)}
          caption={`Both objectives at k = ${k}`}
        />
      </div>
    </LabFrame>
  );
}
