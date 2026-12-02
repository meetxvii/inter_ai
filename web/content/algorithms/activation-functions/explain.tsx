"use client";

/**
 * Mini-interactives for explain.mdx: why a network needs a bend, what each
 * activation looks like (and its slope), and how the slope decides whether
 * gradients survive a deep stack.
 */
import { useMemo, useState } from "react";
import { ExplainFigure } from "@/components/explain/ExplainFigure";
import { Bars, Choice, DataPlot, Range, Readout, Side, Split, Story, curvePath } from "@/components/explain/widgets";
import { createRng } from "@/lib/engine/random";
import { ACTS, type ActName, df, f, gradientByLayer } from "./algo";

/* ------------------------------------------------------------------ 1 */

type Bend = "none" | "relu" | "tanh";
const target = (x: number) => 0.7 * Math.sin(3.2 * x) + 0.25 * x;
const XS = Array.from({ length: 60 }, (_, i) => -1 + (2 * i) / 59);

/** One hidden layer with random input weights; only the output weights are fitted (least squares). */
function fitRandomUnits(bend: Bend, n: number) {
  const rng = createRng(3);
  const units = Array.from({ length: n }, () => {
    const w = (rng.next() < 0.5 ? -1 : 1) * (1 + rng.next() * 3);
    const kink = -0.95 + rng.next() * 1.9;
    return { w, b: -w * kink, kink };
  });
  const act = (z: number) => (bend === "none" ? z : bend === "relu" ? Math.max(0, z) : Math.tanh(z));
  const feats = (x: number) => [1, ...units.map((u) => act(u.w * x + u.b))];
  const d = n + 1;
  const A = Array.from({ length: d }, () => new Array(d + 1).fill(0));
  for (const x of XS) {
    const v = feats(x);
    const y = target(x);
    for (let i = 0; i < d; i++) {
      for (let j = 0; j < d; j++) A[i][j] += v[i] * v[j];
      A[i][d] += v[i] * y;
    }
  }
  for (let i = 0; i < d; i++) A[i][i] += 1e-4; // tiny ridge: linear units are collinear
  for (let c = 0; c < d; c++) {
    let p = c;
    for (let r = c + 1; r < d; r++) if (Math.abs(A[r][c]) > Math.abs(A[p][c])) p = r;
    [A[c], A[p]] = [A[p], A[c]];
    for (let r = 0; r < d; r++) {
      if (r === c) continue;
      const k = A[r][c] / A[c][c];
      for (let j = c; j <= d; j++) A[r][j] -= k * A[c][j];
    }
  }
  const beta = A.map((row, i) => row[d] / A[i][i]);
  const model = (x: number) => feats(x).reduce((s, v, i) => s + v * beta[i], 0);
  const err = XS.reduce((s, x) => s + (model(x) - target(x)) ** 2, 0) / XS.length;
  return { model, units, err };
}

/** Without a bend, any number of units adds up to a straight line. */
export function NoBendNoDepth() {
  const [bend, setBend] = useState<Bend>("none");
  const [n, setN] = useState(6);
  const { model, units, err } = useMemo(() => fitRandomUnits(bend, n), [bend, n]);
  return (
    <ExplainFigure title="Fitting a wavy curve with a layer of neurons" tryThis="With no activation, slide the neurons up to 20: does the line ever bend? Then switch to ReLU and tanh.">
      <div className="mb-3">
        <Choice label="Activation" options={["none", "relu", "tanh"] as const} value={bend} onChange={setBend} format={(b) => (b === "none" ? "None (straight)" : b === "relu" ? "ReLU" : "tanh")} />
      </div>
      <Split ratio="1.2fr_1fr">
        <DataPlot
          extent={[-1.1, 1.1, -1.3, 1.3]}
          label="A wavy target curve and the network's best fit"
          render={(s) => (
            <>
              <path d={curvePath(s, target)} fill="none" stroke="var(--ink-faint)" strokeWidth={6} strokeOpacity={0.35} />
              {bend === "relu" && units.map((u, i) => <line key={i} x1={s.sx(u.kink)} x2={s.sx(u.kink)} y1={s.H - 10} y2={s.H} stroke="var(--ink)" strokeWidth={1.5} />)}
              <path d={curvePath(s, model, 300)} fill="none" stroke="var(--ink)" strokeWidth={2.5} />
            </>
          )}
        />
        <Side>
          <Range label="Hidden neurons:" value={n} min={1} max={20} onChange={setN} />
          <Readout items={[{ label: "Average squared miss", value: (err * 1000).toFixed(1) }]} />
          <Story minLines={7}>
            {bend === "none"
              ? "Each neuron computes a weighted sum, which is a straight line. Adding straight lines gives a straight line. However many neurons (or layers) you stack, the result is one straight line: the thick grey wave is out of reach."
              : bend === "relu"
                ? "Each ReLU neuron is flat, then bends upward at one point (ticks along the bottom). Adding several bent lines makes a zig-zag that can follow any curve, given enough bends."
                : "Each tanh neuron is a smooth S-step. Adding S-steps of different sizes and positions builds a smooth curve."}
          </Story>
        </Side>
      </Split>
    </ExplainFigure>
  );
}

/* ------------------------------------------------------------------ 2 */

const GALLERY: ActName[] = ["sigmoid", "tanh", "relu", "leaky", "gelu"];

/** Look at an activation and its slope; the slope is what the backward pass multiplies by. */
export function ShapeAndSlope() {
  const [a, setA] = useState<ActName>("sigmoid");
  const [z, setZ] = useState(2);
  return (
    <ExplainFigure title="Each activation’s shape, and its slope" tryThis="For each activation, drag the input to −4 and +4 and read the slope. Where is it close to zero?">
      <div className="mb-3">
        <Choice label="Activation" options={GALLERY} value={a} onChange={setA} format={(n) => ACTS[n].replace(" (0.1)", "")} />
      </div>
      <Split ratio="1.2fr_1fr">
        <DataPlot
          extent={[-5, 5, -1.5, 3]}
          label={`${ACTS[a]} and its slope`}
          render={(s) => (
            <>
              <path d={curvePath(s, (x) => df(a, x))} fill="none" stroke="var(--bwd)" strokeWidth={2} strokeDasharray="6 4" />
              <path d={curvePath(s, (x) => f(a, x))} fill="none" stroke="var(--ink)" strokeWidth={2.75} />
              <line x1={s.sx(z)} x2={s.sx(z)} y1={0} y2={s.H} stroke="var(--rule)" />
              <circle cx={s.sx(z)} cy={s.sy(f(a, z))} r={5.5} fill="var(--ink)" />
              <circle cx={s.sx(z)} cy={s.sy(df(a, z))} r={4.5} fill="var(--bwd)" />
              <text x={6} y={14} fontSize={11} fill="var(--ink-soft)">— output</text>
              <text x={6} y={28} fontSize={11} fill="var(--bwd)">- - slope (how much blame passes back)</text>
            </>
          )}
        />
        <Side>
          <Range label="Input to the neuron:" value={z} min={-5} max={5} step={0.1} onChange={setZ} format={(v) => v.toFixed(1)} />
          <Readout
            items={[
              { label: "Output", value: f(a, z).toFixed(3) },
              { label: "Slope", value: df(a, z).toFixed(3) },
            ]}
          />
          <Story minLines={7}>
            {a === "sigmoid"
              ? "Squashes everything into 0 to 1. The slope is at most 0.25 (in the middle) and almost zero at both ends: a saturated sigmoid neuron passes almost no blame back."
              : a === "tanh"
                ? "Like sigmoid but from −1 to 1 and centred on zero, with slope up to 1. Still flat, and so still deaf to blame, for large inputs."
                : a === "relu"
                  ? "Zero for negative inputs, the input itself for positive ones. The slope is exactly 1 on the right, so blame passes back undiminished, and exactly 0 on the left."
                  : a === "leaky"
                    ? "Like ReLU, but the left side has a small slope (0.1) so a neuron is never completely silent."
                    : "GELU is a smooth ReLU: almost zero for very negative inputs, almost the input for positive ones, with a gentle dip in between. Used in BERT and GPT models."}
          </Story>
        </Side>
      </Split>
    </ExplainFigure>
  );
}

/* ------------------------------------------------------------------ 3 */

/** Gradient size reaching each layer of a deep random network. */
export function FadingSignal() {
  const [a, setA] = useState<"sigmoid" | "tanh" | "relu">("sigmoid");
  const [depth, setDepth] = useState(12);
  const g = useMemo(() => gradientByLayer(a, depth, "recommended", 24), [a, depth]);
  const top = g[g.length - 1];
  const rel = g.map((v) => v / top);
  const first = rel[0];
  const fmtPct = (v: number) => (v >= 0.1 ? `${(v * 100).toFixed(0)}%` : v >= 1e-4 ? `${(v * 100).toPrecision(2)}%` : v.toExponential(0));
  return (
    <ExplainFigure title="How much blame reaches the first layer?" tryThis="With sigmoid, raise the depth from 4 to 30. Then switch to ReLU.">
      <div className="mb-3">
        <Choice label="Activation" options={["sigmoid", "tanh", "relu"] as const} value={a} onChange={setA} format={(n) => ACTS[n]} />
      </div>
      <Split ratio="1.2fr_1fr">
        <Bars
          values={rel.map((v) => Math.max(0, Math.log10(v) + 8))}
          labels={rel.map((_, i) => (i === 0 || i === rel.length - 1 || (i + 1) % 5 === 0 ? String(i + 1) : ""))}
          highlight={0}
          format={() => ""}
          caption="Gradient size at each layer (layer 1 on the left, log scale: each step down the bars is about ten times smaller)"
        />
        <Side>
          <Range label="Layers:" value={depth} min={2} max={30} onChange={setDepth} />
          <Readout items={[{ label: "Layer 1 gets, compared with the last layer", value: fmtPct(first) }]} />
          <Story minLines={6}>
            {a === "sigmoid"
              ? "Every sigmoid layer multiplies the blame by its slope, at most 0.25. Multiply by 0.25 twenty times and almost nothing is left: the early layers barely learn. This is the vanishing gradient problem."
              : a === "tanh"
                ? "tanh’s slope can reach 1, so with careful initial weights the blame survives much better than with sigmoid, but it still slowly fades as neurons saturate."
                : "ReLU’s slope is exactly 1 wherever the neuron is active. With matching initial weights (He initialisation), the blame reaches the first layer at roughly full strength."}
          </Story>
        </Side>
      </Split>
    </ExplainFigure>
  );
}
