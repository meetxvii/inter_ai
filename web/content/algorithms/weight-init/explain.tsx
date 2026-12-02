"use client";

/**
 * Mini-interactives for explain.mdx: repeated multiplication (the core of the
 * problem), signal strength through a deep random network for each starting
 * scale, and the symmetry trap of all-equal weights.
 */
import { useMemo, useState } from "react";
import { ExplainFigure } from "@/components/explain/ExplainFigure";
import { Bars, Choice, Range, Readout, Side, Split, Story } from "@/components/explain/widgets";
import { Histogram } from "@/components/viz/Histogram";
import { INITS, type DeepAct, type Init, deepStats } from "@/lib/ml/deepstats";

/* ------------------------------------------------------------------ 1 */

/** Multiply a signal by the same factor at each of 50 layers. */
export function FiftyMultiplications() {
  const [k, setK] = useState(0.9);
  const vals = Array.from({ length: 51 }, (_, i) => k ** i);
  const end = vals[50];
  const fmt = (v: number) => (v >= 1e4 || v < 1e-3 ? v.toExponential(1) : v.toPrecision(3));
  return (
    <ExplainFigure title="Fifty layers is fifty multiplications" tryThis="Try 0.9, 1.0 and 1.1. How sensitive is the end result to a small change?">
      <Split ratio="1.2fr_1fr">
        <Bars
          values={vals.filter((_, i) => i % 5 === 0).map((v) => Math.max(0, Math.log10(v) + 3))}
          labels={vals.filter((_, i) => i % 5 === 0).map((_, i) => String(i * 5))}
          highlight={10}
          format={() => ""}
          caption="Signal strength after each layer (log scale: each step up is ×10). Layer number below."
        />
        <Side>
          <Range label="Each layer multiplies the signal by" value={k} min={0.7} max={1.3} step={0.05} onChange={setK} format={(v) => v.toFixed(2)} />
          <Readout items={[{ label: "Signal after 50 layers", value: fmt(end) }]} />
          <Story minLines={5}>
            {k < 0.98
              ? `Shrinking by ${((1 - k) * 100).toFixed(0)}% per layer leaves ${fmt(end)} after 50 layers: the signal has vanished.`
              : k > 1.02
                ? `Growing by ${((k - 1) * 100).toFixed(0)}% per layer gives ${fmt(end)} after 50 layers: the signal has exploded.`
                : "Right around 1, the signal arrives at roughly the strength it started with. That’s the target for initialisation."}
          </Story>
        </Side>
      </Split>
    </ExplainFigure>
  );
}

/* ------------------------------------------------------------------ 2 */

const INIT_KEYS: Init[] = ["small", "large", "xavier", "he"];

/** Signal (activation spread) and learning signal (gradient) at each layer of a deep random network. */
export function SignalThroughLayers() {
  const [act, setAct] = useState<DeepAct>("relu");
  const [init, setInit] = useState<Init>("small");
  const stats = useMemo(() => deepStats({ depth: 20, width: 40, batch: 48, act, init, batchNorm: false }), [act, init]);
  const first = stats[0].std;
  const last = stats[stats.length - 1];
  const good = (act === "relu" && init === "he") || (act === "tanh" && init === "xavier");
  const range: [number, number] = act === "relu" ? [0, Math.max(0.05, last.std * 4)] : [-1.05, 1.05];
  return (
    <ExplainFigure title="Twenty layers, four ways to start" tryThis="For ReLU, try every starting scale. Then switch to tanh and find the one that works there.">
      <div className="mb-3 flex flex-wrap gap-3">
        <Choice label="Activation" options={["relu", "tanh"] as const} value={act} onChange={(v) => setAct(v)} format={(a) => (a === "relu" ? "ReLU" : "tanh")} />
        <Choice label="Starting weights" options={INIT_KEYS} value={init} onChange={setInit} format={(i) => INITS[i].split(" (")[0]} />
      </div>
      <Split ratio="1.2fr_1fr">
        <div className="flex min-w-0 flex-col gap-3">
          <Bars
            values={stats.map((s) => Math.max(0, Math.log10(Math.max(s.std, 1e-30)) + 6))}
            labels={stats.map((_, i) => (i === 0 || (i + 1) % 5 === 0 ? String(i + 1) : ""))}
            highlight={stats.length - 1}
            format={() => ""}
            caption="Spread of each layer’s outputs (log scale), layer 1 to 20"
            height={6}
          />
          <div>
            <p className="mb-1 text-xs text-ink-faint">Layer 20’s outputs (histogram)</p>
            <Histogram values={last.sample} range={range} height={60} color="var(--ink)" label="Histogram of the last layer's outputs" />
          </div>
        </div>
        <Side>
          <Readout
            items={[
              { label: "Layer 20 spread vs layer 1", value: `${(last.std / Math.max(first, 1e-30)).toPrecision(2)}×` },
              { label: "Learning signal at layer 1", value: stats[0].gradNorm > 1e6 ? "exploded" : stats[0].gradNorm < 1e-6 ? "vanished" : stats[0].gradNorm.toPrecision(2) },
            ]}
          />
          <Story minLines={7}>
            {init === "small"
              ? "Weights of 0.01 shrink the signal at every layer. By layer 20 every neuron outputs (almost) zero: the network says the same thing for every input, and the learning signal coming back is just as faint."
              : init === "large"
                ? act === "tanh"
                  ? "Weights of 1 make every sum huge, so every tanh neuron is pinned at −1 or +1 (the two spikes in the histogram). Saturated neurons have zero slope: nothing learns."
                  : "Weights of 1 multiply the signal several times over at every layer: by layer 20 the numbers are astronomically large."
                : good
                  ? `${INITS[init].split(" (")[0]} matches ${act === "relu" ? "ReLU" : "tanh"}: the spread stays roughly level all the way through, so every layer has a useful signal to work with, and learning signal flows back.`
                  : act === "relu"
                    ? "Xavier is tuned for activations that keep both halves of the signal. ReLU zeroes half, so the spread halves-ish every layer and slowly fades. He initialisation doubles the variance to compensate."
                    : "He initialisation is a little too strong for tanh: the spread grows until neurons start to saturate."}
          </Story>
        </Side>
      </Split>
    </ExplainFigure>
  );
}

/* ------------------------------------------------------------------ 3 */

/** All-equal weights: every hidden unit computes the same thing, forever. */
export function IdenticalTwins() {
  const [init, setInit] = useState<"zeros" | "xavier">("zeros");
  const stats = useMemo(() => deepStats({ depth: 3, width: 12, batch: 16, act: "tanh", init, batchNorm: false }), [init]);
  const l1 = stats[0];
  return (
    <ExplainFigure title="Why not start every weight at zero?" tryThis="Compare all-zero and random starting weights.">
      <div className="mb-3">
        <Choice label="Starting weights" options={["zeros", "xavier"] as const} value={init} onChange={setInit} format={(i) => (i === "zeros" ? "All the same (zero)" : "Small random")} />
      </div>
      <Readout
        items={[
          { label: "Hidden units in layer 1", value: "12" },
          { label: "…that behave identically to unit 1", value: String(l1.identicalUnits) },
        ]}
      />
      <p className="mt-3 text-sm leading-relaxed text-ink-soft">
        {init === "zeros"
          ? "Every unit starts with the same weights, so every unit computes the same output, receives the same blame, and gets the same update. They stay identical clones forever: twelve units doing the work of one. Random starting weights break the tie."
          : "Every unit starts slightly different, so each computes something different, gets different blame, and can specialise in a different pattern."}
      </p>
    </ExplainFigure>
  );
}
