"use client";

/**
 * Mini-interactives for explain.mdx: normalising one batch by hand (with the
 * learnable scale and shift), batch norm rescuing a badly scaled deep network,
 * and how noisy batch statistics get as batches shrink.
 */
import { useMemo, useState } from "react";
import { ExplainFigure } from "@/components/explain/ExplainFigure";
import { Bars, Choice, DataPlot, Range, Readout, Side, Split, Story } from "@/components/explain/widgets";
import { createRng } from "@/lib/engine/random";
import { type DeepAct, deepStats } from "@/lib/ml/deepstats";

/* ------------------------------------------------------------------ 1 */

/** Eight values one neuron produced for a batch of eight examples. */
const BATCH = [212, 180, 251, 199, 230, 171, 264, 205];

export function NormaliseOneBatch() {
  const [stage, setStage] = useState(0);
  const [gamma, setGamma] = useState(1);
  const [beta, setBeta] = useState(0);
  const mean = BATCH.reduce((a, b) => a + b, 0) / BATCH.length;
  const sd = Math.sqrt(BATCH.reduce((a, b) => a + (b - mean) ** 2, 0) / BATCH.length);
  const centred = BATCH.map((v) => v - mean);
  const z = centred.map((v) => v / sd);
  const out = z.map((v) => gamma * v + beta);
  const shown = stage === 0 ? BATCH : stage === 1 ? centred : stage === 2 ? z : out;
  const ext: [number, number, number, number] = stage === 0 ? [150, 280, 0, 1] : stage === 1 ? [-60, 60, 0, 1] : [-3.2, 3.2, 0, 1];
  const steps = ["Raw outputs", "Subtract the batch average", "Divide by the batch spread", "Learned scale γ and shift β"];
  return (
    <ExplainFigure title="Normalising one neuron’s outputs for one batch" tryThis="Step through the four stages. At the last one, move γ and β: the network can undo the normalisation if that helps it.">
      <div className="mb-3 flex flex-wrap gap-2">
        {steps.map((t, i) => (
          <button key={t} type="button" className="btn" aria-pressed={stage === i} onClick={() => setStage(i)} style={stage === i ? { background: "var(--ink)", color: "var(--paper)", borderColor: "var(--ink)" } : undefined}>
            {i + 1}. {t}
          </button>
        ))}
      </div>
      <Split ratio="1.2fr_1fr">
        <DataPlot
          extent={ext}
          aspect={0.28}
          axes={false}
          label={`The eight values at stage: ${steps[stage]}`}
          render={(s) => (
            <>
              <line x1={0} x2={s.W} y1={s.sy(0.5)} y2={s.sy(0.5)} stroke="var(--rule)" />
              {stage > 0 && <line x1={s.sx(0)} x2={s.sx(0)} y1={8} y2={s.H - 8} stroke="var(--ink-faint)" strokeDasharray="3 3" />}
              {shown.map((v, i) => (
                <g key={i}>
                  <circle cx={s.sx(v)} cy={s.sy(0.5)} r={6} fill="var(--ink)" fillOpacity={0.8} />
                  <text x={s.sx(v)} y={s.sy(0.5) - (i % 2 ? 14 : -22)} fontSize={10} textAnchor="middle" fill="var(--ink-soft)">
                    {stage === 0 ? v : stage === 1 ? Math.round(v) : v.toFixed(1)}
                  </text>
                </g>
              ))}
            </>
          )}
        />
        <Side>
          {stage === 3 && (
            <>
              <Range label="Scale γ:" value={gamma} min={0.2} max={3} step={0.1} onChange={setGamma} format={(v) => v.toFixed(1)} />
              <Range label="Shift β:" value={beta} min={-2} max={2} step={0.1} onChange={setBeta} format={(v) => v.toFixed(1)} />
            </>
          )}
          <Readout items={[{ label: "Batch average", value: stage === 0 ? mean.toFixed(1) : "0" }, { label: "Batch spread", value: stage < 2 ? sd.toFixed(1) : stage === 2 ? "1" : gamma.toFixed(1) }]} />
          <Story>
            {stage === 0
              ? "This neuron’s outputs happen to be around 200 with a spread of about 30. The next layer would have to cope with whatever range this is, and that range keeps changing as training goes on."
              : stage === 1
                ? "Subtract the batch’s average: now the values are centred on zero."
                : stage === 2
                  ? "Divide by the batch’s spread (standard deviation): now the spread is 1. Every neuron hands the next layer numbers in the same comfortable range."
                  : "Finally multiply by γ and add β, two numbers the network learns. If the best range isn’t ‘average 0, spread 1’, it can learn a better one."}
          </Story>
        </Side>
      </Split>
    </ExplainFigure>
  );
}

/* ------------------------------------------------------------------ 2 */

/** A 20-layer network started with badly scaled weights, with and without batch norm. */
export function Rescue() {
  const [act, setAct] = useState<DeepAct>("tanh");
  const [scale, setScale] = useState(3);
  const plain = useMemo(() => deepStats({ depth: 20, width: 40, batch: 48, act, init: "xavier", scale, batchNorm: false }), [act, scale]);
  const bn = useMemo(() => deepStats({ depth: 20, width: 40, batch: 48, act, init: "xavier", scale, batchNorm: true }), [act, scale]);
  const lg = (v: number) => Math.max(0, Math.log10(Math.max(v, 1e-30)) + 4);
  const labels = plain.map((_, i) => (i === 0 || (i + 1) % 5 === 0 ? String(i + 1) : ""));
  const sat = (st: typeof plain) => (act === "tanh" ? st[st.length - 1].sample.filter((v) => Math.abs(v) > 0.99).length / st[st.length - 1].sample.length : 0);
  return (
    <ExplainFigure title="Batch norm rescuing a badly started network" tryThis="Set the starting weights 3× too big, then 0.3× too small. Compare the two rows of bars.">
      <div className="mb-3">
        <Choice label="Activation" options={["tanh", "relu"] as const} value={act} onChange={(v) => setAct(v)} format={(a) => (a === "tanh" ? "tanh" : "ReLU")} />
      </div>
      <Split ratio="1.2fr_1fr">
        <div className="flex min-w-0 flex-col gap-4">
          <Bars values={plain.map((s) => lg(s.std))} labels={labels} highlight={19} format={() => ""} caption="Without batch norm: output spread per layer (log scale)" height={5} />
          <Bars values={bn.map((s) => lg(s.std))} labels={labels} highlight={19} format={() => ""} caption="With batch norm: output spread per layer (log scale)" height={5} />
        </div>
        <Side>
          <Range label="Starting weights, times the right size:" value={scale} min={0.3} max={4} step={0.1} onChange={setScale} format={(v) => `${v.toFixed(1)}×`} />
          <Readout
            items={[
              { label: "Layer 20 spread, plain", value: plain[19].std.toPrecision(2) },
              { label: "Layer 20 spread, batch norm", value: bn[19].std.toPrecision(2) },
              ...(act === "tanh" ? [{ label: "Saturated neurons, plain", value: `${(sat(plain) * 100).toFixed(0)}%` }] : []),
            ]}
          />
          <Story minLines={5}>
            Without batch norm, a starting scale that is a little off compounds layer after layer. With batch norm, every layer’s inputs are re-centred and re-scaled, so the spread stays steady whatever the starting weights.
          </Story>
        </Side>
      </Split>
    </ExplainFigure>
  );
}

/* ------------------------------------------------------------------ 3 */

/** Batch averages wobble more as batches get smaller. */
export function SmallBatchWobble() {
  const [b, setB] = useState(8);
  const means = useMemo(() => {
    const rng = createRng(b * 7 + 1);
    return Array.from({ length: 30 }, () => {
      let s = 0;
      for (let i = 0; i < b; i++) s += rng.normal();
      return s / b;
    });
  }, [b]);
  const spread = Math.sqrt(means.reduce((a, m) => a + m * m, 0) / means.length);
  return (
    <ExplainFigure title="Small batches give wobbly statistics" tryThis="Slide the batch size from 64 down to 2.">
      <Split ratio="1.2fr_1fr">
        <DataPlot
          extent={[-1.6, 1.6, 0, 1]}
          aspect={0.3}
          axes={false}
          label="Batch averages from 30 batches, around a true average of zero"
          render={(s) => (
            <>
              <line x1={s.sx(0)} x2={s.sx(0)} y1={4} y2={s.H - 4} stroke="var(--ink)" strokeWidth={2} />
              {means.map((m, i) => (
                <circle key={i} cx={s.sx(Math.max(-1.55, Math.min(1.55, m)))} cy={s.sy(0.15 + (0.7 * i) / 29)} r={4} fill="var(--ink)" fillOpacity={0.6} />
              ))}
              <text x={s.sx(0) + 5} y={12} fontSize={11} fill="var(--ink-soft)">true average</text>
            </>
          )}
        />
        <Side>
          <Range label="Batch size:" value={b} min={2} max={64} onChange={setB} />
          <Readout items={[{ label: "Typical error of a batch average", value: spread.toFixed(2) }]} />
          <Story>
            {b <= 4
              ? "With only a handful of examples, each batch’s average is way off. Batch norm would rescale every batch differently: noisy training, and results that depend on what else happened to be in the batch."
              : "With bigger batches, each batch’s average is close to the true one, and batch norm’s rescaling is stable."}
          </Story>
        </Side>
      </Split>
    </ExplainFigure>
  );
}
