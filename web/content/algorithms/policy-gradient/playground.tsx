"use client";

import { useMemo, useState } from "react";
import { Note, PlaygroundFrame, PlaygroundLayout, Select, Slider, Stat, Stats, Toggle } from "@/components/viz/Controls";
import { GridWorldView } from "@/components/viz/GridWorldView";
import { PlayerControls } from "@/components/viz/PlayerControls";
import { SeriesChart } from "@/components/viz/SeriesChart";
import { trailToArray } from "@/lib/engine/trail";
import { useStepper } from "@/lib/engine/useStepper";
import { LAYOUTS } from "@/lib/rl/gridworld";
import { DEFAULTS, MAX_EPISODES, type Params, algo, softmax } from "./algo";

export default function Playground() {
  const [params, setParams] = useState<Params>(DEFAULTS);
  const set = <K extends keyof Params>(key: K) => (value: Params[K]) => setParams((p) => ({ ...p, [key]: value }));
  const run = useStepper(algo, params, { initialSpeed: 15 });
  const s = run.state;
  const probs = s.theta.map(softmax);
  const trail = useMemo(() => trailToArray(s.trail), [s.trail]);
  const avg = trail.map((t, i) => {
    const w = trail.slice(Math.max(0, i - 29), i + 1);
    return { x: t.episode, y: w.reduce((a, b) => a + b.ret, 0) / w.length };
  });
  const recent = trail.slice(-50).map((t) => t.ret);
  const sd = recent.length > 1 ? Math.sqrt(recent.reduce((a, r) => a + (r - recent.reduce((x, y) => x + y, 0) / recent.length) ** 2, 0) / recent.length) : 0;

  return (
    <PlaygroundFrame>
      <PlaygroundLayout
        settings={
          <>
            <Select label="World" value={params.layout} options={Object.keys(LAYOUTS) as (keyof typeof LAYOUTS)[]} onChange={set("layout")} format={(k) => LAYOUTS[k].name} />
            <Select label="Learning rate" value={params.lr} options={[0.05, 0.1, 0.3, 1]} onChange={set("lr")} />
            <Slider label="Discount γ" value={params.gamma} min={0.8} max={0.99} step={0.01} onChange={set("gamma")} format={(v) => v.toFixed(2)} />
            <Toggle label="Baseline (average return)" checked={params.baseline} onChange={set("baseline")} />
            <Select label="Seed" value={params.seed} options={[1, 2, 3]} onChange={set("seed")} />
          </>
        }
        main={
          <>
            <GridWorldView grid={s.grid} probs={probs} path={s.lastPath} label={`Policy after ${s.episode} episodes`} />
            <Note>Each square’s four strokes are the policy’s action probabilities (longer = more likely). The line is the last episode.</Note>
          </>
        }
        side={
          <>
            <SeriesChart
              series={[
                { label: "Return per episode", data: trail.map((t) => ({ x: t.episode, y: t.ret })), color: "var(--ink-faint)" },
                { label: "Average of last 30", data: avg },
              ]}
              yRange={[-3, 1]}
              xLabel="episode"
              label="Return per episode"
            />
            <Stats>
              <Stat label="Episode" value={`${s.episode} / ${MAX_EPISODES}`} />
              <Stat label="Last return" value={s.lastReturn.toFixed(2)} />
              <Stat label="Spread (last 50)" value={sd.toFixed(2)} />
            </Stats>
          </>
        }
        transport={<PlayerControls run={run} stepLabel="Episode" />}
      />
    </PlaygroundFrame>
  );
}
