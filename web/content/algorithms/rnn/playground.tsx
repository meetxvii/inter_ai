"use client";

import { useMemo, useState } from "react";
import { Note, PlaygroundFrame, PlaygroundLayout, Select, Slider, Stat, Stats, Toggle } from "@/components/viz/Controls";
import { Heatmap } from "@/components/viz/Heatmap";
import { SeriesChart } from "@/components/viz/SeriesChart";
import { runRnn } from "@/lib/ml/recurrent";

const lg = (v: number) => Math.log10(Math.max(v, 1e-14));

export default function Playground() {
  const [rho, setRho] = useState(0.9);
  const [linear, setLinear] = useState(false);
  const [seed, setSeed] = useState(1);
  const r = useMemo(() => runRnn({ rho, linear, seed }), [rho, linear, seed]);
  const transposed = r.hidden[0].map((_, i) => r.hidden.map((h) => h[i]));
  const lastVisible = r.memory.reduce((last, m, t) => (m > 0.01 ? t : last), 3);

  return (
    <PlaygroundFrame>
      <PlaygroundLayout
        settings={
          <>
            <Slider label="Recurrent scale ρ" value={rho} min={0.3} max={1.5} step={0.05} onChange={setRho} format={(v) => v.toFixed(2)} />
            <Toggle label="Linear (no tanh)" checked={linear} onChange={setLinear} />
            <Select label="Seed" value={seed} options={[1, 2, 3]} onChange={setSeed} />
            <p className="col-span-2 text-xs leading-snug text-ink-faint lg:col-span-1">A pulse enters at step 3. ρ scales an orthogonal recurrent matrix, so it alone decides how much of the state carries over.</p>
          </>
        }
        main={
          <>
            <h3 className="rail-heading">Hidden state over time (8 units × 40 steps)</h3>
            <Heatmap values={transposed} rowLabels={transposed.map((_, i) => `h${i + 1}`)} cellSize={12} scale={linear ? undefined : 1} highlight={[[0, 3]]} label="Hidden state heatmap: rows are units, columns are time steps" />
            <Note>Blue positive, orange negative. The outlined column is the pulse.</Note>
            <SeriesChart series={[{ label: "Trace of the pulse in the state (log10)", data: r.memory.map((m, t) => ({ x: t, y: lg(m) })) }]} yRange={[-8, 1]} markerX={3} height={130} xLabel="time step" label="How much of the pulse remains in the hidden state" />
          </>
        }
        side={
          <>
            <SeriesChart series={[{ label: "‖∂h₄₀ / ∂hₜ‖ (log10)", data: r.gradient.map((g, t) => ({ x: t, y: lg(g) })), color: "var(--bwd)" }]} yRange={[-10, 10]} height={150} xLabel="time step t" label="Gradient flowing back through time from the last step" />
            <Note>Reading right to left: the gradient’s size as it travels back through time. Falling = vanishing, rising = exploding.</Note>
            <Stats>
              <Stat label="ρ" value={rho.toFixed(2)} />
              <Stat label="Pulse visible until" value={`step ${lastVisible}`} />
              <Stat label="Gradient at t=0" value={r.gradient[0].toExponential(0)} />
            </Stats>
          </>
        }
      />
    </PlaygroundFrame>
  );
}
