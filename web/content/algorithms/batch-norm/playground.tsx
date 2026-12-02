"use client";

import { useMemo, useState } from "react";
import { Note, PlaygroundFrame, PlaygroundLayout, Select, Slider, Stat, Stats } from "@/components/viz/Controls";
import { Histogram } from "@/components/viz/Histogram";
import { SeriesChart } from "@/components/viz/SeriesChart";
import { createRng } from "@/lib/engine/random";
import { deepStats, type DeepAct } from "@/lib/ml/deepstats";

const lg = (v: number) => Math.log10(Math.max(v, 1e-12));

/** Spread of one unit's batch mean across many batches drawn from N(0, 1). */
function batchMeanNoise(batch: number): number[] {
  const rng = createRng(3);
  return Array.from({ length: 400 }, () => {
    let s = 0;
    for (let i = 0; i < batch; i++) s += rng.normal();
    return s / batch;
  });
}

export default function Playground() {
  const [act, setAct] = useState<DeepAct>("tanh");
  const [scale, setScale] = useState(0.3);
  const [batch, setBatch] = useState(64);
  const [depth, setDepth] = useState(12);
  const [layer, setLayer] = useState(12);
  const plain = useMemo(() => deepStats({ depth, width: 40, batch, act, init: "xavier", scale, batchNorm: false }), [depth, batch, act, scale]);
  const bn = useMemo(() => deepStats({ depth, width: 40, batch, act, init: "xavier", scale, batchNorm: true }), [depth, batch, act, scale]);
  const noise = useMemo(() => batchMeanNoise(batch), [batch]);
  const l = Math.min(layer, depth) - 1;
  const range: [number, number] = act === "tanh" ? [-1.05, 1.05] : [-0.5, 3.5];

  return (
    <PlaygroundFrame>
      <PlaygroundLayout
        settings={
          <>
            <Select label="Activation" value={act} options={["tanh", "relu"] as DeepAct[]} onChange={setAct} format={(a) => (a === "relu" ? "ReLU" : "tanh")} />
            <Slider label="Init scale ×" value={scale} min={0.1} max={3} step={0.1} onChange={setScale} format={(v) => v.toFixed(1)} />
            <Select label="Batch size" value={batch} options={[4, 16, 64, 128]} onChange={setBatch} />
            <Slider label="Depth" value={depth} min={2} max={20} step={1} onChange={setDepth} />
            <Slider label="Inspect layer" value={Math.min(layer, depth)} min={1} max={depth} step={1} onChange={setLayer} />
          </>
        }
        main={
          <>
            <SeriesChart
              series={[
                { label: "With batch norm", data: bn.map((s, i) => ({ x: i + 1, y: lg(s.std) })), color: "var(--fwd)" },
                { label: "Without", data: plain.map((s, i) => ({ x: i + 1, y: lg(s.std) })), color: "var(--ink-faint)", dash: "5 4" },
              ]}
              yRange={[-8, 2]}
              height={200}
              markerX={l + 1}
              xLabel="layer"
              label="Activation spread per layer with and without batch norm, log scale"
            />
            <Note>The init is Xavier multiplied by the scale slider. Away from 1, the plain network’s signal drifts; batch norm pulls every layer back.</Note>
          </>
        }
        side={
          <>
            <div>
              <h3 className="rail-heading">Layer {l + 1}: with BN (bars) vs without (line)</h3>
              <Histogram values={bn[l].sample} compare={plain[l].sample} compareColor="var(--ink-faint)" range={range} label={`Activation histograms at layer ${l + 1}`} />
            </div>
            <div>
              <h3 className="rail-heading">One unit’s batch mean over 400 batches (B = {batch})</h3>
              <Histogram values={noise} range={[-1, 1]} color="var(--bwd)" height={60} label="Distribution of batch means" />
              <Note>Smaller batches give noisier statistics: that noise mildly regularises, but too much hurts.</Note>
            </div>
            <Stats>
              <Stat label="Std with BN" value={bn[l].std.toFixed(2)} />
              <Stat label="Std without" value={plain[l].std.toExponential(1)} />
              <Stat label="Batch-mean noise" value={`±${(1 / Math.sqrt(batch)).toFixed(2)}`} />
            </Stats>
          </>
        }
      />
    </PlaygroundFrame>
  );
}
