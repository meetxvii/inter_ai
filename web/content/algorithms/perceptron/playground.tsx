"use client";

import { useCallback, useMemo, useState } from "react";
import { Note, PlaygroundFrame, PlaygroundLayout, Select, Slider, Stat, Stats } from "@/components/viz/Controls";
import { DecisionBoundary } from "@/components/viz/DecisionBoundary";
import { PlayerControls } from "@/components/viz/PlayerControls";
import { SeriesChart } from "@/components/viz/SeriesChart";
import { DATASETS_2D, type Dataset2D } from "@/lib/datasets/classification2d";
import { trailToArray } from "@/lib/engine/trail";
import { useStepper } from "@/lib/engine/useStepper";
import { usePalette } from "@/lib/viz/palette";
import { DEFAULTS, MAX_EPOCHS, type Params, algo, score } from "./algo";

export default function Playground() {
  const [params, setParams] = useState<Params>(DEFAULTS);
  const set = <K extends keyof Params>(key: K) => (value: Params[K]) => setParams((p) => ({ ...p, [key]: value }));
  const run = useStepper(algo, params, { initialSpeed: 15 });
  const s = run.state;
  const palette = usePalette();
  const { w } = s;
  const zero = w[0] === 0 && w[1] === 0;
  const predict = useCallback((x: number, y: number) => (zero ? 0.5 : score(w, x, y) > 0 ? 0.85 : 0.15), [w, zero]);
  const contours = useMemo(() => (zero ? [] : [{ f: (x: number, y: number) => score(w, x, y), level: 0, color: palette.ink, width: 2.25 }]), [w, zero, palette]);
  const ringed = useMemo(() => new Set(s.last ? [s.last.index] : []), [s.last]);
  const norm = Math.hypot(w[0], w[1]) || 1;
  const trail = trailToArray(s.trail);

  return (
    <PlaygroundFrame>
      <PlaygroundLayout
        settings={
          <>
            <Select label="Dataset" value={params.dataset} options={Object.keys(DATASETS_2D) as Dataset2D[]} onChange={set("dataset")} format={(d) => DATASETS_2D[d]} />
            <Slider label="Noise" value={params.noise} min={0} max={0.3} step={0.02} onChange={set("noise")} format={(v) => v.toFixed(2)} />
            <Select label="Learning rate" value={params.lr} options={[0.01, 0.1, 1]} onChange={set("lr")} />
            <Select label="Seed (visit order)" value={params.seed} options={[1, 2, 3, 4, 5]} onChange={set("seed")} />
          </>
        }
        main={
          <>
            <DecisionBoundary
              predict={predict}
              points={s.train}
              contours={contours}
              ringed={ringed}
              overlay={zero ? null : <line x1={0} y1={0} x2={(w[0] / norm) * 0.6} y2={(w[1] / norm) * 0.6} stroke="var(--ink)" strokeWidth={2.5} vectorEffect="non-scaling-stroke" />}
              label={`Perceptron boundary after epoch ${s.epoch}`}
            />
            <Note>The ringed point is the one just visited. The short ink arrow from the centre is the weight vector, always at right angles to the boundary.</Note>
          </>
        }
        side={
          <>
            <p className="text-sm leading-relaxed text-ink-soft" aria-live="polite">
              {s.last ? (s.last.updated ? <><span className="font-semibold text-bwd">Mistake:</span> the weights moved toward the ringed point.</> : <><span className="font-semibold text-fwd">Correct:</span> nothing changes.</>) : "Press Play: the perceptron starts with all weights at zero."}
            </p>
            <SeriesChart series={[{ label: "Mistakes per epoch", data: trail.map((t) => ({ x: t.epoch, y: t.mistakes })) }]} xLabel="epoch" label="Mistakes per epoch" />
            <Stats>
              <Stat label="Epoch" value={`${s.epoch} / ${MAX_EPOCHS}`} />
              <Stat label="Mistakes so far" value={String(s.mistakesThisEpoch)} />
              <Stat label="Status" value={s.converged ? "Converged" : s.epoch >= MAX_EPOCHS ? "Gave up" : "Learning"} />
            </Stats>
          </>
        }
        transport={<PlayerControls run={run} stepLabel="Sample" />}
      />
    </PlaygroundFrame>
  );
}
