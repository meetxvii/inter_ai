"use client";

import { useCallback, useMemo, useState } from "react";
import { Note, PlaygroundFrame, PlaygroundLayout, Select, Slider, Stat, Stats, Toggle } from "@/components/viz/Controls";
import { DecisionBoundary } from "@/components/viz/DecisionBoundary";
import { PlayerControls } from "@/components/viz/PlayerControls";
import { SeriesChart } from "@/components/viz/SeriesChart";
import { DATASETS_2D, type Dataset2D } from "@/lib/datasets/classification2d";
import { trailToArray } from "@/lib/engine/trail";
import { useStepper } from "@/lib/engine/useStepper";
import { predictTree } from "@/lib/ml/tree";
import { DEFAULTS, MAX_TREES, type Params, algo, forestProb } from "./algo";

export default function Playground() {
  const [params, setParams] = useState<Params>(DEFAULTS);
  const set = <K extends keyof Params>(key: K) => (value: Params[K]) => setParams((p) => ({ ...p, [key]: value }));
  const run = useStepper(algo, params, { initialSpeed: 4 });
  const s = run.state;
  const { trees } = s;
  const last = trees[trees.length - 1];
  const predict = useCallback((x: number, y: number) => forestProb(trees, x, y), [trees]);
  const predictLast = useCallback((x: number, y: number) => (last ? predictTree(last, x, y) : 0.5), [last]);
  const trail = useMemo(() => trailToArray(s.trail), [s.trail]);

  return (
    <PlaygroundFrame>
      <PlaygroundLayout
        settings={
          <>
            <Select label="Dataset" value={params.dataset} options={Object.keys(DATASETS_2D) as Dataset2D[]} onChange={set("dataset")} format={(d) => DATASETS_2D[d]} />
            <Slider label="Noise" value={params.noise} min={0} max={0.4} step={0.02} onChange={set("noise")} format={(v) => v.toFixed(2)} />
            <Slider label="Max depth per tree" value={params.maxDepth} min={2} max={12} step={1} onChange={set("maxDepth")} />
            <Toggle label="Bootstrap samples" checked={params.bootstrap} onChange={set("bootstrap")} />
            <Toggle label="Random feature per split" checked={params.randomFeature} onChange={set("randomFeature")} />
            <p className="col-span-2 text-xs leading-snug text-ink-faint lg:col-span-1">Changing a setting starts a new forest.</p>
          </>
        }
        main={
          <>
            <DecisionBoundary predict={predict} points={s.train} resolution={70} label={`Random forest of ${trees.length} trees`} />
            <Note>The forest’s averaged vote. Step to add a tree; each one sees a different bootstrap sample.</Note>
          </>
        }
        side={
          <>
            <div className="grid grid-cols-[7rem_1fr] items-start gap-3">
              <DecisionBoundary predict={predictLast} points={[]} resolution={40} label="Boundary of the newest tree alone" />
              <Note>{last ? `Tree ${trees.length} on its own: jagged and overconfident. The average on the left is far steadier.` : "Press step to grow the first tree."}</Note>
            </div>
            <SeriesChart
              series={[
                { label: "Test accuracy", data: trail.map((t) => ({ x: t.trees, y: t.test })) },
                { label: "Out-of-bag estimate", data: trail.filter((t) => t.oob !== null).map((t) => ({ x: t.trees, y: t.oob! })), color: "var(--ink-faint)", dash: "4 3" },
                { label: "One full tree (test)", data: [{ x: 1, y: s.singleTreeAcc }, { x: Math.max(2, trees.length), y: s.singleTreeAcc }], color: "var(--bwd)", dash: "2 3" },
              ]}
              yRange={[0.5, 1]}
              xLabel="number of trees"
              label="Accuracy as trees are added"
            />
            <Stats>
              <Stat label="Trees" value={`${trees.length} / ${MAX_TREES}`} />
              <Stat label="Test accuracy" value={trees.length ? `${(s.testAcc * 100).toFixed(0)}%` : "–"} />
              <Stat label="Out-of-bag" value={s.oobAcc === null ? "–" : `${(s.oobAcc * 100).toFixed(0)}%`} />
            </Stats>
          </>
        }
        transport={<PlayerControls run={run} stepLabel="Trees" />}
      />
    </PlaygroundFrame>
  );
}
