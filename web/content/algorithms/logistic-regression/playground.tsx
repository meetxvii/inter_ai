"use client";

import { useCallback, useMemo, useState } from "react";
import { Note, PlaygroundFrame, PlaygroundLayout, Select, Slider, Stat, Stats } from "@/components/viz/Controls";
import { DecisionBoundary } from "@/components/viz/DecisionBoundary";
import { LossChart } from "@/components/viz/LossChart";
import { PlayerControls } from "@/components/viz/PlayerControls";
import { DATASETS_2D, type Dataset2D } from "@/lib/datasets/classification2d";
import { trailToArray } from "@/lib/engine/trail";
import { useStepper } from "@/lib/engine/useStepper";
import { usePalette } from "@/lib/viz/palette";
import { DEFAULTS, FEATURE_NAMES, type Features, type Params, algo, prob } from "./algo";

export default function Playground() {
  const [params, setParams] = useState<Params>(DEFAULTS);
  const set = <K extends keyof Params>(key: K) => (value: Params[K]) => setParams((p) => ({ ...p, [key]: value }));
  const run = useStepper(algo, params, { initialSpeed: 60 });
  const s = run.state;
  const palette = usePalette();
  const { w } = s;
  const f = s.params.features;
  const predict = useCallback((x: number, y: number) => prob(w, x, y, f), [w, f]);
  const contours = useMemo(() => [{ f: predict, level: 0.5, color: palette.ink, width: 2 }], [predict, palette]);
  const trail = useMemo(() => trailToArray(s.trail), [s.trail]);

  return (
    <PlaygroundFrame>
      <PlaygroundLayout
        settings={
          <>
            <Select label="Dataset" value={params.dataset} options={Object.keys(DATASETS_2D) as Dataset2D[]} onChange={set("dataset")} format={(d) => DATASETS_2D[d]} />
            <Slider label="Noise" value={params.noise} min={0} max={0.3} step={0.02} onChange={set("noise")} format={(v) => v.toFixed(2)} />
            <Select label="Features" value={params.features} options={["raw", "quadratic"] as Features[]} onChange={set("features")} format={(v) => (v === "raw" ? "Raw: x, y" : "Quadratic: + x², y², xy")} />
            <Select label="L2 penalty" value={params.l2} options={[0, 0.001, 0.01, 0.1]} onChange={set("l2")} format={(v) => (v === 0 ? "None" : String(v))} />
            <Select label="Learning rate" value={params.lr} options={[0.1, 0.3, 1, 3, 10]} onChange={set("lr")} />
            <p className="col-span-2 text-xs leading-snug text-ink-faint lg:col-span-1">Changing a setting restarts training.</p>
          </>
        }
        main={
          <>
            <DecisionBoundary predict={predict} points={s.train} contours={contours} label={`Logistic regression on ${DATASETS_2D[params.dataset]} after ${s.step} steps`} />
            <Note>Shading is P(class 1): <span className="font-semibold text-bwd">orange</span> class 0, <span className="font-semibold text-fwd">blue</span> class 1. The ink line is where P = 0.5.</Note>
          </>
        }
        side={
          <>
            <LossChart data={trail} />
            <Stats>
              <Stat label="Step" value={String(s.step)} />
              <Stat label="Train accuracy" value={`${(s.trainAcc * 100).toFixed(0)}%`} />
              <Stat label="Test accuracy" value={`${(s.testAcc * 100).toFixed(0)}%`} />
            </Stats>
            <div>
              <h3 className="rail-heading">Weights</h3>
              <dl className="grid grid-cols-3 gap-x-3 gap-y-1 text-sm">
                {FEATURE_NAMES[f].map((name, k) => (
                  <div key={name} className="flex justify-between gap-2 border-b border-rule py-1">
                    <dt className="text-ink-faint">{name}</dt>
                    <dd className={`font-semibold ${w[k] > 0 ? "text-fwd" : w[k] < 0 ? "text-bwd" : ""}`}>{w[k].toFixed(2)}</dd>
                  </div>
                ))}
              </dl>
            </div>
          </>
        }
        transport={<PlayerControls run={run} />}
      />
    </PlaygroundFrame>
  );
}
