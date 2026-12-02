"use client";

import { useMemo, useState } from "react";
import { Note, PlaygroundFrame, PlaygroundLayout, Select, Stat, Stats } from "@/components/viz/Controls";
import { FunctionPlot } from "@/components/viz/FunctionPlot";
import { Histogram } from "@/components/viz/Histogram";
import { PlayerControls } from "@/components/viz/PlayerControls";
import { SeriesChart } from "@/components/viz/SeriesChart";
import { createRng } from "@/lib/engine/random";
import { trailToArray } from "@/lib/engine/trail";
import { useStepper } from "@/lib/engine/useStepper";
import { DEFAULTS, TARGETS, type Params, type Target, algo, discriminate, generate, sampleReal } from "./algo";

const RANGE: [number, number] = [-4, 4];

export default function Playground() {
  const [params, setParams] = useState<Params>(DEFAULTS);
  const set = <K extends keyof Params>(key: K) => (value: Params[K]) => setParams((p) => ({ ...p, [key]: value }));
  const run = useStepper(algo, params, { initialSpeed: 60, maxHistory: 1500 });
  const s = run.state;
  const real = useMemo(() => {
    const rng = createRng(11);
    return Array.from({ length: 3000 }, () => sampleReal(params.target, rng));
  }, [params.target]);
  const fake = useMemo(() => {
    const rng = createRng(12);
    return Array.from({ length: 3000 }, () => generate(s.G, rng.normal()));
  }, [s.G]);
  const trail = trailToArray(s.trail);

  return (
    <PlaygroundFrame>
      <PlaygroundLayout
        settings={
          <>
            <Select label="Real data" value={params.target} options={Object.keys(TARGETS) as Target[]} onChange={set("target")} format={(k) => TARGETS[k].name} />
            <Select label="Learning rate" value={params.lr} options={[0.001, 0.003, 0.01]} onChange={set("lr")} />
            <Select label="D steps per G step" value={params.dSteps} options={[1, 2, 5]} onChange={set("dSteps")} />
            <Select label="Seed" value={params.seed} options={[1, 2, 3, 4]} onChange={set("seed")} />
          </>
        }
        main={
          <>
            <h3 className="rail-heading">Real (bars) vs generated (line)</h3>
            <Histogram values={real} compare={fake} range={RANGE} bins={60} height={120} color="var(--ink-faint)" compareColor="var(--fwd)" label="Histogram of real data and generated samples" />
            <p className="mt-1 flex justify-between text-xs text-ink-faint"><span>−4</span><span>0</span><span>4</span></p>
            <h3 className="rail-heading mt-4">Discriminator’s belief that x is real</h3>
            <FunctionPlot points={[]} extent={[-4, 4, -0.05, 1.05]} curves={[{ f: (x) => discriminate(s.D, x), color: "var(--bwd)" }, { f: () => 0.5, color: "var(--rule)", width: 1, dash: "4 4" }]} label="Discriminator output D(x) across the number line" />
            <Note>Where the generator overshoots, D drops below 0.5 and pushes it away; at equilibrium D is a flat 0.5 over the data.</Note>
          </>
        }
        side={
          <>
            <SeriesChart
              series={[
                { label: "Discriminator loss", data: trail.map((t) => ({ x: t.step, y: t.d })), color: "var(--bwd)" },
                { label: "Generator loss", data: trail.map((t) => ({ x: t.step, y: t.g })), color: "var(--fwd)", dash: "5 4" },
              ]}
              yRange={[0, 2]}
              height={150}
              xLabel="step"
              label="Discriminator and generator losses"
            />
            <Stats>
              <Stat label="Step" value={String(s.step)} />
              <Stat label="D loss" value={Number.isFinite(s.dLoss) ? s.dLoss.toFixed(3) : "–"} />
              <Stat label="G loss" value={Number.isFinite(s.gLoss) ? s.gLoss.toFixed(3) : "–"} />
            </Stats>
            <Note>At the ideal equilibrium D = 0.5 everywhere: D loss → log 4 ≈ 1.386 (summed over real + fake, /2 here ≈ 0.69) and G loss → log 2 ≈ 0.69.</Note>
          </>
        }
        transport={<PlayerControls run={run} />}
      />
    </PlaygroundFrame>
  );
}
