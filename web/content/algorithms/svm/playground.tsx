"use client";

import { useCallback, useMemo, useState } from "react";
import { Note, PlaygroundFrame, PlaygroundLayout, Select, Slider, Stat, Stats } from "@/components/viz/Controls";
import { DecisionBoundary } from "@/components/viz/DecisionBoundary";
import { PlayerControls } from "@/components/viz/PlayerControls";
import { DATASETS_2D, type Dataset2D } from "@/lib/datasets/classification2d";
import { useStepper } from "@/lib/engine/useStepper";
import { usePalette } from "@/lib/viz/palette";
import { DEFAULTS, type Kernel, type Params, accuracy, algo, decision, linearW, supportVectors } from "./algo";

export default function Playground() {
  const [params, setParams] = useState<Params>(DEFAULTS);
  const set = <K extends keyof Params>(key: K) => (value: Params[K]) => setParams((p) => ({ ...p, [key]: value }));
  const run = useStepper(algo, params, { initialSpeed: 4 });
  const s = run.state;
  const palette = usePalette();
  const { alpha, b } = s;
  const f = useCallback((x: number, y: number) => decision({ alpha, b, y: s.y, train: s.train, params: s.params }, x, y), [alpha, b, s.y, s.train, s.params]);
  const predict = useCallback((x: number, y: number) => 1 / (1 + Math.exp(-2 * f(x, y))), [f]);
  const trained = s.passes > 0;
  const contours = useMemo(
    () =>
      trained
        ? [
            { f, level: 0, color: palette.ink, width: 2.25 },
            { f, level: 1, color: palette.inkFaint, width: 1.25 },
            { f, level: -1, color: palette.inkFaint, width: 1.25 },
          ]
        : [],
    [f, trained, palette],
  );
  const sv = useMemo(() => new Set(supportVectors(s)), [s]);
  const w = params.kernel === "linear" ? linearW(s) : null;
  const margin = w && Math.hypot(...w) > 1e-9 ? 2 / Math.hypot(...w) : null;

  return (
    <PlaygroundFrame>
      <PlaygroundLayout
        settings={
          <>
            <Select label="Dataset" value={params.dataset} options={Object.keys(DATASETS_2D) as Dataset2D[]} onChange={set("dataset")} format={(d) => DATASETS_2D[d]} />
            <Slider label="Noise" value={params.noise} min={0} max={0.3} step={0.02} onChange={set("noise")} format={(v) => v.toFixed(2)} />
            <Select label="Kernel" value={params.kernel} options={["linear", "rbf"] as Kernel[]} onChange={set("kernel")} format={(k) => (k === "linear" ? "Linear" : "RBF (Gaussian)")} />
            <Select label="C (violation cost)" value={params.C} options={[0.1, 1, 10, 100]} onChange={set("C")} />
            {params.kernel === "rbf" && <Select label="γ (reach)" value={params.gamma} options={[0.5, 2, 8, 32]} onChange={set("gamma")} />}
            <p className="col-span-2 text-xs leading-snug text-ink-faint lg:col-span-1">Changing a setting restarts training.</p>
          </>
        }
        main={
          <>
            <DecisionBoundary predict={predict} points={s.train} contours={contours} ringed={sv} resolution={60} label={`SVM with ${sv.size} support vectors after ${s.passes} passes`} />
            <Note>Thick ink line: the boundary f = 0. Thin grey lines: the margins f = ±1. Ringed points are support vectors, the only ones that matter.</Note>
          </>
        }
        side={
          <>
            <Stats>
              <Stat label="Support vectors" value={`${sv.size} of ${s.train.length}`} />
              <Stat label="Train accuracy" value={trained ? `${(accuracy(s, s.train) * 100).toFixed(0)}%` : "–"} />
              <Stat label="Test accuracy" value={trained ? `${(accuracy(s, s.test) * 100).toFixed(0)}%` : "–"} />
            </Stats>
            <Stats>
              <Stat label="SMO passes" value={String(s.passes)} />
              <Stat label="α updated last pass" value={String(s.lastChanged)} />
              <Stat label="Margin width" value={margin ? margin.toFixed(3) : params.kernel === "rbf" ? "curved" : "–"} />
            </Stats>
            <Note>
              {params.kernel === "linear"
                ? "Lower C to widen the street and let more points inside it; raise it to fit the boundary tightly."
                : "γ sets how far each support vector’s influence reaches. Large γ with large C draws an island around single points."}
            </Note>
            {run.done && <Note>Converged: {s.quietPasses} passes in a row changed nothing.</Note>}
          </>
        }
        transport={<PlayerControls run={run} stepLabel="Pass" />}
      />
    </PlaygroundFrame>
  );
}
