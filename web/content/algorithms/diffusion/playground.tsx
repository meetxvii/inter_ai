"use client";

import { useMemo, useState } from "react";
import { Note, PlaygroundFrame, PlaygroundLayout, Select, Slider, Stat, Stats } from "@/components/viz/Controls";
import { PlaneView, type PlanePoint } from "@/components/viz/PlaneView";
import { PlayerControls } from "@/components/viz/PlayerControls";
import { DATASETS_2D, type Dataset2D } from "@/lib/datasets/classification2d";
import { useStepper } from "@/lib/engine/useStepper";
import { usePalette } from "@/lib/viz/palette";
import { ALPHA_BAR, DEFAULTS, T, type Params, algo, nearestDistance, noised } from "./algo";

const EXTENT: [number, number, number, number] = [-2.5, 2.5, -2.5, 2.5];

export default function Playground() {
  const [params, setParams] = useState<Params>(DEFAULTS);
  const set = <K extends keyof Params>(key: K) => (value: Params[K]) => setParams((p) => ({ ...p, [key]: value }));
  const [forwardT, setForwardT] = useState(30);
  const run = useStepper(algo, params, { initialSpeed: 15 });
  const s = run.state;
  const palette = usePalette();
  const forward = useMemo(() => noised(s.data, forwardT, 5), [s.data, forwardT]);
  const dataPts: PlanePoint[] = s.data.map(([x, y]) => ({ x, y, color: palette.inkFaint, r: 2 }));
  const nearestMedian = useMemo(() => {
    const d = s.samples.map((p) => nearestDistance(s.data, p)).sort((a, b) => a - b);
    return d[Math.floor(d.length / 2)];
  }, [s.samples, s.data]);

  return (
    <PlaygroundFrame>
      <PlaygroundLayout
        settings={
          <>
            <Select label="Training data" value={params.dataset} options={Object.keys(DATASETS_2D) as Dataset2D[]} onChange={set("dataset")} format={(d) => DATASETS_2D[d]} />
            <Select label="Sampler" value={params.sampler} options={["ddim", "ddpm"] as const} onChange={set("sampler")} format={(v) => (v === "ddim" ? "DDIM (deterministic)" : "DDPM (stochastic)")} />
            <Select label="Denoiser smoothing" value={params.smoothing} options={[1, 2, 4, 8]} onChange={set("smoothing")} format={(v) => (v === 1 ? "Off (exact denoiser)" : `×${v}`)} />
            <Select label="Seed" value={params.seed} options={[1, 2, 3]} onChange={set("seed")} />
          </>
        }
        main={
          <>
            <h3 className="rail-heading">Reverse process: noise → data (t = {Math.max(s.t + 1, 0)} of {T})</h3>
            <PlaneView
              extent={EXTENT}
              points={[...dataPts, ...s.samples.map(([x, y]) => ({ x, y, color: palette.fwd, r: 2.6 }))]}
              overlay={s.trails.map((tr, i) => <polyline key={i} points={tr.map(([x, y]) => `${x},${y}`).join(" ")} fill="none" stroke="var(--fwd)" strokeOpacity={0.35} strokeWidth={1} vectorEffect="non-scaling-stroke" />)}
              label={`Reverse diffusion, ${T - Math.max(s.t + 1, 0)} of ${T} denoising steps done`}
            />
            <Note>Grey: training points. <span className="font-semibold text-fwd">Blue</span>: 300 samples that started as pure noise; faint lines trace a few of their paths.</Note>
          </>
        }
        side={
          <>
            <div>
              <h3 className="rail-heading">Forward process at t = {forwardT}</h3>
              <PlaneView extent={EXTENT} points={forward.map(([x, y]) => ({ x, y, color: palette.ink, r: 2 }))} resolution={10} label={`Training data noised to step ${forwardT}`} />
              <Slider label="Noise step t" value={forwardT} min={0} max={T - 1} step={1} onChange={setForwardT} />
              <Note>Signal kept: √ᾱ = {Math.sqrt(ALPHA_BAR[forwardT]).toFixed(2)}; noise: {Math.sqrt(1 - ALPHA_BAR[forwardT]).toFixed(2)}.</Note>
            </div>
            <Stats>
              <Stat label="Steps left" value={String(Math.max(s.t + 1, 0))} />
              <Stat label="Median distance to a training point" value={nearestMedian.toFixed(3)} />
              <Stat label="Smoothing" value={params.smoothing === 1 ? "off" : `×${params.smoothing}`} />
            </Stats>
            <Note>With the exact denoiser the distance falls to ≈ 0: every sample is a copy of a training point. Smoothing lets samples land in between.</Note>
          </>
        }
        transport={<PlayerControls run={run} stepLabel="Denoising step" />}
      />
    </PlaygroundFrame>
  );
}
