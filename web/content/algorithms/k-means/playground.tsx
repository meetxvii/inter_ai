"use client";

import { useCallback, useMemo, useState } from "react";
import { Note, PlaygroundFrame, PlaygroundLayout, Select, Slider, Stat, Stats } from "@/components/viz/Controls";
import { PlaneView, type PlanePoint } from "@/components/viz/PlaneView";
import { PlayerControls } from "@/components/viz/PlayerControls";
import { SeriesChart } from "@/components/viz/SeriesChart";
import { CLUSTER_DATASETS, type ClusterDataset } from "@/lib/datasets/unlabeled2d";
import { trailToArray } from "@/lib/engine/trail";
import { useStepper } from "@/lib/engine/useStepper";
import { mix, usePalette } from "@/lib/viz/palette";
import { DEFAULTS, type Init, type Params, algo, nearestCentroid, runToEnd } from "./algo";

const EXTENT: [number, number, number, number] = [-1.5, 1.5, -1.5, 1.5];

export default function Playground() {
  const [params, setParams] = useState<Params>(DEFAULTS);
  const set = <K extends keyof Params>(key: K) => (value: Params[K]) => setParams((p) => ({ ...p, [key]: value }));
  const run = useStepper(algo, params, { initialSpeed: 4 });
  const s = run.state;
  const palette = usePalette();
  const colors = palette.categorical;
  const { centroids } = s;

  const shade = useCallback((x: number, y: number) => mix(palette.raised, colors[nearestCentroid({ x, y }, centroids)], 0.16), [centroids, colors, palette]);
  const points = useMemo<PlanePoint[]>(
    () => [
      ...s.data.map((p, i) => (s.assign[i] < 0 ? { x: p.x, y: p.y, color: palette.inkFaint, hollow: true, r: 3 } : { x: p.x, y: p.y, color: colors[s.assign[i]], r: 3.2 })),
      ...centroids.map((c, j) => ({ x: c.x, y: c.y, color: colors[j], ring: true, r: 7 })),
    ],
    [s.data, s.assign, centroids, colors, palette],
  );
  const elbow = useMemo(() => [1, 2, 3, 4, 5, 6, 7, 8].map((k) => ({ x: k, y: runToEnd({ ...params, k, init: "plusplus" }).inertia })), [params]);
  const trail = trailToArray(s.trail);
  const phaseText =
    s.phase === "init" ? "Centroids placed. Next: assign every point to its nearest centroid." :
    s.phase === "assigned" ? (s.converged ? "Converged: no point changed cluster." : "Points assigned. Next: move each centroid to the mean of its points.") :
    "Centroids moved. Next: reassign points to the nearest centroid.";

  return (
    <PlaygroundFrame>
      <PlaygroundLayout
        settings={
          <>
            <Select label="Dataset" value={params.dataset} options={Object.keys(CLUSTER_DATASETS) as ClusterDataset[]} onChange={set("dataset")} format={(d) => CLUSTER_DATASETS[d]} />
            <Slider label="Clusters k =" value={params.k} min={1} max={6} step={1} onChange={set("k")} />
            <Select label="Initialisation" value={params.init} options={["random", "plusplus"] as Init[]} onChange={set("init")} format={(i) => (i === "random" ? "Random points" : "k-means++")} />
            <Select label="Seed" value={params.seed} options={[1, 2, 3, 4, 5, 6, 7, 8]} onChange={set("seed")} />
            <p className="col-span-2 text-xs leading-snug text-ink-faint lg:col-span-1">Try several seeds: random starts can get stuck.</p>
          </>
        }
        main={
          <>
            <PlaneView
              extent={EXTENT}
              shade={shade}
              points={points}
              resolution={70}
              overlay={s.paths.map((path, j) => (
                <polyline key={j} points={path.map((c) => `${c.x},${c.y}`).join(" ")} fill="none" stroke={colors[j]} strokeWidth={2} strokeDasharray="4 3" vectorEffect="non-scaling-stroke" />
              ))}
              label={`k-means with k = ${params.k}, iteration ${s.iteration}`}
            />
            <Note>Large ringed dots are centroids; dashed lines are their paths. Tinted regions show which centroid is nearest.</Note>
          </>
        }
        side={
          <>
            <p className="text-sm leading-relaxed text-ink-soft" aria-live="polite">
              <span className="font-semibold text-ink">{s.phase === "assigned" ? "Assign" : s.phase === "updated" ? "Update" : "Start"}.</span> {phaseText}
            </p>
            <SeriesChart series={[{ label: "Inertia (within-cluster squared distance)", data: trail.map((t) => ({ x: t.iteration, y: t.inertia })) }]} xLabel="iteration" label="Inertia over iterations" />
            <SeriesChart series={[{ label: "Final inertia for each k (elbow)", data: elbow }]} markerX={params.k} xLabel="k from 1 to 8" label="Elbow chart: final inertia for k from 1 to 8" />
            <Stats>
              <Stat label="Iteration" value={String(s.iteration)} />
              <Stat label="Inertia" value={s.inertia.toFixed(1)} />
              <Stat label="Status" value={s.converged ? "Converged" : "Running"} />
            </Stats>
          </>
        }
        transport={<PlayerControls run={run} stepLabel="Half-step" />}
      />
    </PlaygroundFrame>
  );
}
