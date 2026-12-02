"use client";

import { useMemo, useState } from "react";
import { Note, PlaygroundFrame, PlaygroundLayout, Select, Slider, Stat, Stats } from "@/components/viz/Controls";
import { Histogram } from "@/components/viz/Histogram";
import { SeriesChart } from "@/components/viz/SeriesChart";
import { INITS, deepStats, type DeepAct, type Init } from "@/lib/ml/deepstats";

const lg = (v: number) => Math.log10(Math.max(v, 1e-12));

export default function Playground() {
  const [init, setInit] = useState<Init>("xavier");
  const [act, setAct] = useState<DeepAct>("tanh");
  const [depth, setDepth] = useState(12);
  const [layer, setLayer] = useState(6);
  const stats = useMemo(() => deepStats({ depth, width: 48, batch: 64, act, init, batchNorm: false }), [depth, act, init]);
  const L = stats[Math.min(layer, depth) - 1];
  const range: [number, number] = act === "tanh" ? [-1.05, 1.05] : [-3 * Math.max(L.std, 1e-6), 3 * Math.max(L.std, 1e-6)];

  return (
    <PlaygroundFrame>
      <PlaygroundLayout
        settings={
          <>
            <Select label="Initialisation" value={init} options={Object.keys(INITS) as Init[]} onChange={setInit} format={(k) => INITS[k]} />
            <Select label="Activation" value={act} options={["tanh", "relu", "linear"] as DeepAct[]} onChange={setAct} format={(a) => (a === "relu" ? "ReLU" : a)} />
            <Slider label="Depth" value={depth} min={2} max={20} step={1} onChange={setDepth} />
            <Slider label="Inspect layer" value={Math.min(layer, depth)} min={1} max={depth} step={1} onChange={setLayer} />
          </>
        }
        main={
          <>
            <SeriesChart
              series={[
                { label: "Activation spread (log10 std)", data: stats.map((s, i) => ({ x: i + 1, y: lg(s.std) })) },
                { label: "Gradient size (log10)", data: stats.map((s, i) => ({ x: i + 1, y: lg(s.gradNorm / 8) })), color: "var(--bwd)", dash: "5 4" },
              ]}
              yRange={[-8, 3]}
              height={200}
              markerX={Math.min(layer, depth)}
              xLabel="layer"
              label="Activation spread and gradient size per layer, log scale"
            />
            <Note>Flat lines mean the signal keeps its scale. Falling = vanishing, rising = exploding. The grey marker is the layer shown in the histogram.</Note>
          </>
        }
        side={
          <>
            <div>
              <h3 className="rail-heading">Activations at layer {Math.min(layer, depth)}</h3>
              <Histogram values={L.sample} range={range} label={`Histogram of layer ${layer} activations`} />
              <p className="mt-1 flex justify-between text-xs text-ink-faint">
                <span>{range[0].toPrecision(2)}</span>
                <span>{range[1].toPrecision(2)}</span>
              </p>
            </div>
            <Stats>
              <Stat label="Std here" value={L.std.toExponential(1)} />
              <Stat label={act === "relu" ? "Dead (zero)" : "Saturated"} value={`${((act === "relu" ? L.zeroFrac : L.sample.filter((v) => Math.abs(v) > 0.97).length / L.sample.length) * 100).toFixed(0)}%`} />
              <Stat label="Clone units" value={`${L.identicalUnits} / 47`} />
            </Stats>
            <Note>{init === "zeros" ? "Every unit is an exact copy of the first: they'll get identical gradients and never become different." : "Clone units counts units identical to the first across the whole batch; random init should keep it at 0."}</Note>
          </>
        }
      />
    </PlaygroundFrame>
  );
}
