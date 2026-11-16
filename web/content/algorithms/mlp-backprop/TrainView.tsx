"use client";

import { useCallback, useMemo, useState } from "react";
import { DecisionBoundary } from "@/components/viz/DecisionBoundary";
import { LossChart } from "@/components/viz/LossChart";
import { PlayerControls } from "@/components/viz/PlayerControls";
import { DATASETS_2D, type Dataset2D } from "@/lib/datasets/classification2d";
import { useStepper } from "@/lib/engine/useStepper";
import { DEFAULT_TRAIN, type Activation, type TrainParams, predict, trailToArray, trainAlgo } from "./algo";
import { NetworkDiagram } from "./NetworkDiagram";

const LEARNING_RATES = [0.003, 0.01, 0.03, 0.1, 0.3, 1, 3];
const BATCH_SIZES = [1, 4, 16, 64, 200];
const L2S = [0, 0.0001, 0.001, 0.01, 0.1];

function Select<T extends string | number>({
  label,
  value,
  options,
  onChange,
  format = String,
}: {
  label: string;
  value: T;
  options: readonly T[];
  onChange: (v: T) => void;
  format?: (v: T) => string;
}) {
  return (
    <label className="flex flex-col gap-1">
      <span className="field-label">{label}</span>
      <select
        className="select"
        value={String(value)}
        onChange={(e) => onChange(options.find((o) => String(o) === e.target.value) as T)}
      >
        {options.map((o) => (
          <option key={String(o)} value={String(o)}>
            {format(o)}
          </option>
        ))}
      </select>
    </label>
  );
}

function Stat({ label, value }: { label: string; value: string }) {
  return (
    <div>
      <dt className="text-xs text-ink-faint">{label}</dt>
      <dd className="num text-lg font-semibold">{value}</dd>
    </div>
  );
}

export function TrainView({ active = true }: { active?: boolean }) {
  const [params, setParams] = useState<TrainParams>(DEFAULT_TRAIN);
  const set = <K extends keyof TrainParams>(key: K) => (value: TrainParams[K]) => setParams((p) => ({ ...p, [key]: value }));
  const run = useStepper(trainAlgo, params, { initialSpeed: 60 });
  // A hidden tab shouldn't keep training in the background.
  if (!active && run.playing) run.pause();
  const s = run.state;

  const net = s.net;
  const predictFn = useCallback((x: number, y: number) => predict(net, x, y), [net]);
  const trail = useMemo(() => trailToArray(s.trail), [s.trail]);
  const diverged = trainAlgo.isDone!(s);

  return (
    <div className="grid grid-cols-[minmax(0,1fr)] gap-6 lg:grid-cols-[13rem_minmax(0,1fr)_minmax(0,1fr)] lg:gap-8">
      <fieldset className="grid grid-cols-2 content-start gap-x-4 gap-y-3 lg:grid-cols-1">
        <legend className="sr-only">Settings</legend>
        <Select label="Dataset" value={params.dataset} options={Object.keys(DATASETS_2D) as Dataset2D[]} onChange={set("dataset")} format={(d) => DATASETS_2D[d]} />
        <label className="flex flex-col gap-1">
          <span className="field-label">Noise {params.noise.toFixed(2)}</span>
          <input type="range" min={0} max={0.3} step={0.02} value={params.noise} onChange={(e) => set("noise")(Number(e.target.value))} className="h-9" />
        </label>
        <Select label="Hidden layers" value={params.hiddenLayers} options={[1, 2, 3]} onChange={set("hiddenLayers")} />
        <Select label="Neurons per layer" value={params.width} options={[1, 2, 3, 4, 5, 6, 7, 8]} onChange={set("width")} />
        <Select label="Activation" value={params.activation} options={["tanh", "relu", "sigmoid"] as Activation[]} onChange={set("activation")} format={(a) => (a === "relu" ? "ReLU" : a)} />
        <Select label="Learning rate" value={params.lr} options={LEARNING_RATES} onChange={set("lr")} />
        <Select label="Batch size" value={params.batchSize} options={BATCH_SIZES} onChange={set("batchSize")} format={(b) => (b >= params.n ? `${b} (full batch)` : String(b))} />
        <Select label="L2 penalty" value={params.l2} options={L2S} onChange={set("l2")} format={(v) => (v === 0 ? "None" : String(v))} />
        <p className="col-span-2 text-xs leading-snug text-ink-faint lg:col-span-1">Changing a setting restarts training.</p>
      </fieldset>

      {/* On narrow screens the transport sits right under the settings, so Play and the plot share a screen. */}
      <div className="order-2 min-w-0 lg:order-none">
        <DecisionBoundary
          predict={predictFn}
          points={s.train}
          label={`Decision boundary on ${DATASETS_2D[params.dataset]} after ${s.step} steps, train accuracy ${(s.trainAcc * 100).toFixed(0)}%`}
        />
        <p className="mt-2 text-xs text-ink-soft">
          Background shows the prediction: <span className="font-semibold text-bwd">orange</span> class 0,{" "}
          <span className="font-semibold text-fwd">blue</span> class 1, pale where unsure.
        </p>
      </div>

      <div className="order-3 flex min-w-0 flex-col gap-5 lg:order-none">
        <div>
          <NetworkDiagram net={net} />
          <p className="mt-1 text-xs text-ink-soft">Edge colour is the weight’s sign, thickness its size.</p>
        </div>
        <LossChart data={trail} />
        <dl className="grid grid-cols-3 gap-3">
          <Stat label="Epoch" value={String(s.epoch)} />
          <Stat label="Train accuracy" value={`${(s.trainAcc * 100).toFixed(0)}%`} />
          <Stat label="Test accuracy" value={`${(s.testAcc * 100).toFixed(0)}%`} />
        </dl>
      </div>

      <div className="order-1 lg:order-none lg:col-span-3">
        <PlayerControls run={run} />
        {diverged && (
          <p role="status" className="mt-3 text-sm font-semibold text-bwd">
            Training diverged: the weights blew up. Lower the learning rate and press reset.
          </p>
        )}
      </div>
    </div>
  );
}
