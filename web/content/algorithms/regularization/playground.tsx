"use client";

import { useCallback, useMemo, useState } from "react";
import { Note, PlaygroundFrame, PlaygroundLayout, Select, Slider, Stat, Stats, Toggle } from "@/components/viz/Controls";
import { DecisionBoundary } from "@/components/viz/DecisionBoundary";
import { PlayerControls } from "@/components/viz/PlayerControls";
import { SeriesChart } from "@/components/viz/SeriesChart";
import { DATASETS_2D, type Dataset2D } from "@/lib/datasets/classification2d";
import { trailToArray } from "@/lib/engine/trail";
import { useStepper } from "@/lib/engine/useStepper";
import { usePalette } from "@/lib/viz/palette";
import { DEFAULTS, type Params, accuracy, algo, prob } from "./algo";

export default function Playground() {
  const [params, setParams] = useState<Params>(DEFAULTS);
  const set = <K extends keyof Params>(key: K) => (value: Params[K]) => setParams((p) => ({ ...p, [key]: value }));
  const run = useStepper(algo, params, { initialSpeed: 60 });
  const s = run.state;
  const palette = usePalette();
  const shown = s.stopped ? s.best.net : s.net;
  const predict = useCallback((x: number, y: number) => prob(shown, x, y), [shown]);
  const contours = useMemo(() => [{ f: predict, level: 0.5, color: palette.ink, width: 2 }], [predict, palette]);
  const trail = useMemo(() => trailToArray(s.trail), [s.trail]);
  const testPoints = useMemo(() => s.test.slice(0, 120).map((p) => ({ x: p.x, y: p.y, color: p.label === 1 ? palette.fwd : palette.bwd, hollow: true, r: 2.5 })), [s.test, palette]);

  return (
    <PlaygroundFrame>
      <PlaygroundLayout
        settings={
          <>
            <Select label="Dataset" value={params.dataset} options={Object.keys(DATASETS_2D) as Dataset2D[]} onChange={set("dataset")} format={(d) => DATASETS_2D[d]} />
            <Slider label="Noise" value={params.noise} min={0} max={0.4} step={0.02} onChange={set("noise")} format={(v) => v.toFixed(2)} />
            <Select label="L2 weight decay" value={params.l2} options={[0, 0.001, 0.01, 0.05]} onChange={set("l2")} format={(v) => (v === 0 ? "Off" : String(v))} />
            <Select label="Dropout rate" value={params.dropout} options={[0, 0.2, 0.4, 0.6]} onChange={set("dropout")} format={(v) => (v === 0 ? "Off" : String(v))} />
            <Toggle label="Early stopping" checked={params.earlyStopping} onChange={set("earlyStopping")} />
            <p className="col-span-2 text-xs leading-snug text-ink-faint lg:col-span-1">Only 40 training points (filled). Hollow points are test data.</p>
          </>
        }
        main={
          <>
            <DecisionBoundary predict={predict} points={s.train} extraPoints={testPoints} contours={contours} label={`Boundary after ${s.step} steps`} />
            <Note>{s.stopped ? `Early stopping kicked in: showing the weights from step ${s.best.step}, where test loss was lowest.` : "Watch the boundary bend around individual noisy points when nothing holds it back."}</Note>
          </>
        }
        side={
          <>
            <SeriesChart
              series={[
                { label: "Train loss", data: trail.map((t) => ({ x: t.step, y: t.train })) },
                { label: "Test loss", data: trail.map((t) => ({ x: t.step, y: t.test })), color: "var(--bwd)", dash: "5 4" },
              ]}
              yRange={[0, 1.2]}
              markerX={s.best.step}
              height={150}
              xLabel="step (grey: best test loss)"
              label="Train and test loss"
            />
            <Stats>
              <Stat label="Train accuracy" value={`${(accuracy(shown, s.train) * 100).toFixed(0)}%`} />
              <Stat label="Test accuracy" value={`${(accuracy(shown, s.test) * 100).toFixed(0)}%`} />
              <Stat label="Best step" value={String(s.best.step)} />
            </Stats>
          </>
        }
        transport={<PlayerControls run={run} />}
      />
    </PlaygroundFrame>
  );
}
