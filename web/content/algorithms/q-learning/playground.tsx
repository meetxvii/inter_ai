"use client";

import { useMemo, useState } from "react";
import { Note, PlaygroundFrame, PlaygroundLayout, Select, Slider, Stat, Stats } from "@/components/viz/Controls";
import { GridWorldView } from "@/components/viz/GridWorldView";
import { PlayerControls } from "@/components/viz/PlayerControls";
import { SeriesChart } from "@/components/viz/SeriesChart";
import { trailToArray } from "@/lib/engine/trail";
import { useStepper } from "@/lib/engine/useStepper";
import { LAYOUTS } from "@/lib/rl/gridworld";
import { DEFAULTS, MAX_EPISODES, type Params, algo, greedy } from "./algo";

export default function Playground() {
  const [params, setParams] = useState<Params>(DEFAULTS);
  const set = <K extends keyof Params>(key: K) => (value: Params[K]) => setParams((p) => ({ ...p, [key]: value }));
  const run = useStepper(algo, params, { initialSpeed: 60, maxHistory: 2000 });
  const s = run.state;
  const values = s.Q.map((q, i) => (s.visited[i] ? Math.max(...q) : 0));
  const trail = useMemo(() => trailToArray(s.trail), [s.trail]);
  const avg = trail.map((t, i) => {
    const w = trail.slice(Math.max(0, i - 19), i + 1);
    return { x: t.episode, y: w.reduce((a, b) => a + b.ret, 0) / w.length };
  });

  return (
    <PlaygroundFrame>
      <PlaygroundLayout
        settings={
          <>
            <Select label="World" value={params.layout} options={Object.keys(LAYOUTS) as (keyof typeof LAYOUTS)[]} onChange={set("layout")} format={(k) => LAYOUTS[k].name} />
            <Slider label="Learning rate α" value={params.alpha} min={0.05} max={1} step={0.05} onChange={set("alpha")} format={(v) => v.toFixed(2)} />
            <Slider label="Discount γ" value={params.gamma} min={0.5} max={0.99} step={0.01} onChange={set("gamma")} format={(v) => v.toFixed(2)} />
            <Slider label="Exploration ε" value={params.epsilon} min={0} max={0.5} step={0.05} onChange={set("epsilon")} format={(v) => v.toFixed(2)} />
            <Slider label="Slip" value={params.slip} min={0} max={0.4} step={0.05} onChange={set("slip")} format={(v) => v.toFixed(2)} />
            <Select label="Seed" value={params.seed} options={[1, 2, 3]} onChange={set("seed")} />
          </>
        }
        main={
          <>
            <GridWorldView grid={s.grid} values={values} policy={greedy(s)} agent={s.agent} path={s.path} label={`Q-learning after ${s.episode} episodes`} />
            <Note>Dot: the agent; line: this episode so far. Squares show the best Q value, arrows the greedy action (only where the agent has been).</Note>
          </>
        }
        side={
          <>
            <SeriesChart
              series={[
                { label: "Return per episode", data: trail.map((t) => ({ x: t.episode, y: t.ret })), color: "var(--ink-faint)" },
                { label: "Average of last 20", data: avg },
              ]}
              yRange={[-5, 1]}
              xLabel="episode"
              label="Return per episode"
            />
            <Stats>
              <Stat label="Episode" value={`${s.episode} / ${MAX_EPISODES}`} />
              <Stat label="Steps taken" value={String(s.steps)} />
              <Stat label="This episode" value={s.episodeReturn.toFixed(2)} />
            </Stats>
          </>
        }
        transport={<PlayerControls run={run} stepLabel="Action" />}
      />
    </PlaygroundFrame>
  );
}
