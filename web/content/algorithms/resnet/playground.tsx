"use client";

import { useMemo, useState } from "react";
import { Note, PlaygroundFrame, PlaygroundLayout, Select, Slider, Stat, Stats } from "@/components/viz/Controls";
import { FunctionPlot } from "@/components/viz/FunctionPlot";
import { PlayerControls } from "@/components/viz/PlayerControls";
import { SeriesChart } from "@/components/viz/SeriesChart";
import { trailToArray } from "@/lib/engine/trail";
import { useStepper } from "@/lib/engine/useStepper";
import { DEFAULTS, type Params, type PlainAct, algo, gradientProfile, runPlain, runResid } from "./algo";

const lg = (v: number) => Math.log10(Math.max(v, 1e-12));

export default function Playground() {
  const [params, setParams] = useState<Params>(DEFAULTS);
  const set = <K extends keyof Params>(key: K) => (value: Params[K]) => setParams((p) => ({ ...p, [key]: value }));
  const run = useStepper(algo, params, { initialSpeed: 15 });
  const s = run.state;
  const profile = useMemo(() => gradientProfile(params), [params]);
  const trail = useMemo(() => trailToArray(s.trail), [s.trail]);
  const L = params.depth;

  return (
    <PlaygroundFrame>
      <PlaygroundLayout
        settings={
          <>
            <Slider label="Depth (blocks)" value={params.depth} min={4} max={40} step={2} onChange={set("depth")} />
            <Select label="Plain stack activation" value={params.plainAct} options={["tanh", "relu"] as PlainAct[]} onChange={set("plainAct")} format={(a) => (a === "relu" ? "ReLU" : "tanh")} />
            <Select label="Learning rate" value={params.lr} options={[0.003, 0.01, 0.03]} onChange={set("lr")} />
            <Select label="Seed" value={params.seed} options={[1, 2, 3]} onChange={set("seed")} />
          </>
        }
        main={
          <>
            <h3 className="rail-heading">Gradient reaching each block, at initialisation</h3>
            <SeriesChart
              series={[
                { label: "Residual", data: profile.resid.map((v, l) => ({ x: l + 1, y: lg(v) })), color: "var(--fwd)" },
                { label: "Plain", data: profile.plain.map((v, l) => ({ x: l + 1, y: lg(v) })), color: "var(--bwd)", dash: "5 4" },
              ]}
              height={170}
              xLabel="block (1 = nearest the input)"
              label="log10 gradient norm per block, plain vs residual"
            />
            <Note>Plain: the gradient is multiplied by every layer’s slope on the way down and fades. Residual: the shortcut carries it straight through.</Note>
            <h3 className="rail-heading mt-5">Fits after {s.step} steps</h3>
            <FunctionPlot
              points={s.xs.map((x, i) => ({ x, y: s.ys[i] }))}
              curves={[
                { f: (x) => runPlain(s.plain.p, L, params.plainAct, x), color: "var(--bwd)", width: 2, dash: "6 4" },
                { f: (x) => runResid(s.resid.p, L, x), color: "var(--fwd)" },
              ]}
              label="Plain (dashed orange) and residual (blue) fits"
            />
          </>
        }
        side={
          <>
            <SeriesChart
              series={[
                { label: "Residual loss", data: trail.map((t) => ({ x: t.step, y: t.resid })), color: "var(--fwd)" },
                { label: "Plain loss", data: trail.map((t) => ({ x: t.step, y: t.plain })), color: "var(--bwd)", dash: "5 4" },
              ]}
              yRange={[0, 0.4]}
              height={150}
              xLabel="training step"
              label="Training loss, plain vs residual"
            />
            <Stats>
              <Stat label="Depth" value={`${L} blocks`} />
              <Stat label="Plain loss" value={s.plainLoss.toFixed(3)} />
              <Stat label="Residual loss" value={s.residLoss.toFixed(3)} />
            </Stats>
            <Note>Same data, same optimizer, same depth. At small depth they’re close; deep, the plain net struggles.</Note>
          </>
        }
        transport={<PlayerControls run={run} />}
      />
    </PlaygroundFrame>
  );
}
