"use client";

import { useState } from "react";
import { Note, PlaygroundFrame, PlaygroundLayout, Select, Slider, Stat, Stats } from "@/components/viz/Controls";
import { GridWorldView } from "@/components/viz/GridWorldView";
import { PlayerControls } from "@/components/viz/PlayerControls";
import { SeriesChart } from "@/components/viz/SeriesChart";
import { trailToArray } from "@/lib/engine/trail";
import { useStepper } from "@/lib/engine/useStepper";
import { LAYOUTS } from "@/lib/rl/gridworld";
import { DEFAULTS, TOL, type Params, algo, greedyPolicy } from "./algo";

export default function Playground() {
  const [params, setParams] = useState<Params>(DEFAULTS);
  const set = <K extends keyof Params>(key: K) => (value: Params[K]) => setParams((p) => ({ ...p, [key]: value }));
  const run = useStepper(algo, params, { initialSpeed: 4 });
  const s = run.state;
  const policy = s.sweep > 0 ? greedyPolicy(s.grid, s.V, params.slip, params.gamma) : undefined;
  const trail = trailToArray(s.trail);

  return (
    <PlaygroundFrame>
      <PlaygroundLayout
        settings={
          <>
            <Select label="World" value={params.layout} options={Object.keys(LAYOUTS) as (keyof typeof LAYOUTS)[]} onChange={set("layout")} format={(k) => LAYOUTS[k].name} />
            <Slider label="Discount γ" value={params.gamma} min={0.5} max={1} step={0.01} onChange={set("gamma")} format={(v) => v.toFixed(2)} />
            <Slider label="Slip probability" value={params.slip} min={0} max={0.6} step={0.05} onChange={set("slip")} format={(v) => v.toFixed(2)} />
            <Slider label="Living reward" value={params.stepCost} min={-1} max={0.1} step={0.02} onChange={set("stepCost")} format={(v) => v.toFixed(2)} />
          </>
        }
        main={
          <>
            <GridWorldView grid={s.grid} values={s.V} policy={policy} label={`Gridworld values after ${s.sweep} sweeps`} />
            <Note>Number in each square: its value V(s). Arrows: the greedy policy. With slip, a move goes sideways with that probability.</Note>
          </>
        }
        side={
          <>
            <SeriesChart series={[{ label: "Largest change per sweep (log10)", data: trail.map((t) => ({ x: t.sweep, y: Math.log10(Math.max(t.delta, 1e-12)) })) }]} yRange={[-6, 1]} xLabel="sweep" label="Convergence: largest value change per sweep" />
            <Stats>
              <Stat label="Sweeps" value={String(s.sweep)} />
              <Stat label="Largest change" value={Number.isFinite(s.delta) ? s.delta.toExponential(1) : "–"} />
              <Stat label="Converged" value={s.delta < TOL ? "Yes" : "No"} />
            </Stats>
          </>
        }
        transport={<PlayerControls run={run} stepLabel="Sweep" />}
      />
    </PlaygroundFrame>
  );
}
