"use client";

import { useMemo, useState } from "react";
import { Note, PlaygroundFrame, PlaygroundLayout, Select, Slider, Stat, Stats } from "@/components/viz/Controls";
import { FunctionPlot } from "@/components/viz/FunctionPlot";
import { PlayerControls } from "@/components/viz/PlayerControls";
import { SeriesChart } from "@/components/viz/SeriesChart";
import { DATASETS_1D, type Dataset1D } from "@/lib/datasets/regression1d";
import { trailToArray } from "@/lib/engine/trail";
import { useStepper } from "@/lib/engine/useStepper";
import { leafIntervals } from "@/lib/ml/tree";
import { DEFAULTS, MAX_TREES, type Params, algo, ensemblePredict } from "./algo";

export default function Playground() {
  const [params, setParams] = useState<Params>(DEFAULTS);
  const set = <K extends keyof Params>(key: K) => (value: Params[K]) => setParams((p) => ({ ...p, [key]: value }));
  const run = useStepper(algo, params, { initialSpeed: 4 });
  const s = run.state;
  const trail = useMemo(() => trailToArray(s.trail), [s.trail]);
  const last = s.trees[s.trees.length - 1];
  const residualPoints = s.lastResiduals ? s.train.map((p, i) => ({ x: p.x, y: s.lastResiduals![i] })) : [];
  const steps = last ? leafIntervals(last, -1.1, 1.1).map((l) => ({ x0: l.x0, x1: l.x1, y: l.value, color: "var(--fwd)" })) : [];

  return (
    <PlaygroundFrame>
      <PlaygroundLayout
        settings={
          <>
            <Select label="Dataset" value={params.dataset} options={Object.keys(DATASETS_1D) as Dataset1D[]} onChange={set("dataset")} format={(d) => DATASETS_1D[d]} />
            <Slider label="Noise" value={params.noise} min={0} max={0.5} step={0.05} onChange={set("noise")} format={(v) => v.toFixed(2)} />
            <Select label="Learning rate" value={params.lr} options={[0.03, 0.1, 0.3, 1]} onChange={set("lr")} />
            <Select label="Tree depth" value={params.depth} options={[1, 2, 3, 4]} onChange={set("depth")} format={(d) => (d === 1 ? "1 (stumps)" : String(d))} />
            <Select label="Subsample" value={params.subsample} options={[1, 0.5]} onChange={set("subsample")} format={(v) => (v === 1 ? "All rows" : "50% per tree")} />
            <p className="col-span-2 text-xs leading-snug text-ink-faint lg:col-span-1">Changing a setting starts again from the flat mean.</p>
          </>
        }
        main={
          <>
            <FunctionPlot
              points={s.train}
              residualsTo={(x) => ensemblePredict(s, x)}
              curves={[{ f: (x) => ensemblePredict(s, x), color: "var(--fwd)" }]}
              label={`Boosted ensemble of ${s.trees.length} trees`}
            />
            <Note>
              <span className="font-semibold text-fwd">Blue</span>: the ensemble so far. <span className="font-semibold text-bwd">Orange</span>: what it still gets wrong.
            </Note>
          </>
        }
        side={
          <>
            <div>
              <FunctionPlot points={residualPoints} curves={[]} steps={steps} extent={[-1.1, 1.1, -1.2, 1.2]} label="Residuals the newest tree was fitted to, and its step-shaped fit" />
              <Note>{last ? `Tree ${s.trees.length} was trained on these residuals (dots). Its blue steps get added at ${params.lr} × strength.` : "Press step: the first tree will fit the residuals of the flat mean."}</Note>
            </div>
            <SeriesChart
              series={[
                { label: "Train MSE", data: trail.map((t) => ({ x: t.trees, y: t.train })) },
                { label: "Test MSE", data: trail.map((t) => ({ x: t.trees, y: t.test })), color: "var(--ink-faint)", dash: "4 3" },
              ]}
              xLabel="number of trees"
              label="Train and test error as trees are added"
            />
            <Stats>
              <Stat label="Trees" value={`${s.trees.length} / ${MAX_TREES}`} />
              <Stat label="Train MSE" value={s.trainMse.toFixed(3)} />
              <Stat label="Test MSE" value={s.testMse.toFixed(3)} />
            </Stats>
          </>
        }
        transport={<PlayerControls run={run} stepLabel="Trees" />}
      />
    </PlaygroundFrame>
  );
}
