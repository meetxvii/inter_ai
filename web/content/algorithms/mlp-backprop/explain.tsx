"use client";

/**
 * Mini-interactives for explain.mdx: XOR from two hidden neurons, more hidden
 * units → more bends, and backpropagation as "blame" on a 1-2-1 network.
 * Blue = class 1 / forward signal / positive weight; orange = class 0 / gradient / negative.
 */
import { useCallback, useMemo, useState } from "react";
import { ExplainFigure } from "@/components/explain/ExplainFigure";
import { Choice, DataPlot, Range, Readout, Side, Split, Story, type Scales } from "@/components/explain/widgets";
import { DecisionBoundary } from "@/components/viz/DecisionBoundary";
import { usePalette } from "@/lib/viz/palette";
import { useHydrated } from "@/lib/viz/useHydrated";
import { DEFAULT_TRAIN, type Net, type TrainState, backprop, predict, sgdUpdate, trainAlgo } from "./algo";

/* ------------------------------------------------------------------ 1 */

const step = (z: number) => (z >= 0 ? 1 : 0);
/** Hand-set XOR network: h1 = OR, h2 = NAND, out = AND(h1, h2). */
const H1 = [1, 1, -0.5] as const;
const H2 = [-1, -1, 1.5] as const;
const OUT = [1, 1, -1.5] as const;
const unit = (w: readonly number[], a: number, b: number) => step(w[0] * a + w[1] * b + w[2]);
const xorNet = (a: number, b: number) => unit(OUT, unit(H1, a, b), unit(H2, a, b));
const CORNERS: [number, number][] = [[0, 0], [0, 1], [1, 0], [1, 1]];

function Region({ f, title, line }: { f: (a: number, b: number) => number; title: string; line?: (readonly number[])[] }) {
  return (
    <div className="min-w-0">
      <p className="mb-1 text-xs font-semibold">{title}</p>
      <DataPlot
        extent={[-0.5, 1.5, -0.5, 1.5]}
        aspect={1}
        axes={false}
        label={title}
        render={(s: Scales) => {
          const cells = [];
          const N = 24;
          const d = 2 / N;
          for (let i = 0; i < N; i++)
            for (let j = 0; j < N; j++) {
              const x = -0.5 + (i + 0.5) * d;
              const y = -0.5 + (j + 0.5) * d;
              cells.push(<rect key={`${i}-${j}`} x={s.sx(x - d / 2)} y={s.sy(y + d / 2)} width={s.sx(d) - s.sx(0) + 0.5} height={s.sy(0) - s.sy(d) + 0.5} fill={f(x, y) ? "var(--fwd-wash)" : "var(--bwd-wash)"} />);
            }
          return (
            <>
              {cells}
              {line?.map((w, k) => (
                <line key={k} x1={s.sx(-0.5)} y1={s.sy(-(w[0] * -0.5 + w[2]) / w[1])} x2={s.sx(1.5)} y2={s.sy(-(w[0] * 1.5 + w[2]) / w[1])} stroke="var(--ink)" strokeWidth={2} />
              ))}
              {CORNERS.map(([a, b]) => (
                <circle key={`${a}${b}`} cx={s.sx(a)} cy={s.sy(b)} r={13} fill={a ^ b ? "var(--fwd)" : "var(--bwd)"} stroke="var(--paper-raised)" strokeWidth={2} />
              ))}
            </>
          );
        }}
      />
    </div>
  );
}

/** Two hidden neurons each draw one line; the output neuron combines them into XOR. */
export function XorFromLayers() {
  const [stage, setStage] = useState(0);
  return (
    <ExplainFigure title="Solving XOR with a hidden layer" tryThis="Step through: two simple neurons, then one neuron that combines their answers.">
      <div className="grid grid-cols-3 gap-3">
        <Region f={(a, b) => unit(H1, a, b)} title="Hidden neuron 1: “at least one”" line={[H1]} />
        {stage >= 1 ? <Region f={(a, b) => unit(H2, a, b)} title="Hidden neuron 2: “not both”" line={[H2]} /> : <div />}
        {stage >= 2 ? <Region f={xorNet} title="Output: 1 AND 2 = XOR" line={[H1, H2]} /> : <div />}
      </div>
      <div className="mt-3 flex flex-wrap items-center justify-between gap-3">
        <Story minLines={2}>
          {stage === 0
            ? "Hidden neuron 1 is a plain perceptron: blue if at least one input is on. It gets (0,0) right, and wrongly includes (1,1)."
            : stage === 1
              ? "Hidden neuron 2 is another perceptron: blue unless both inputs are on. It gets (1,1) right, and wrongly includes (0,0)."
              : "The output neuron says blue only where both hidden neurons say blue: the strip between the two lines. Exactly the two XOR corners. Two straight lines, combined, make a shape no single line could."}
        </Story>
        <div className="flex gap-2">
          <button type="button" className="btn btn-primary" onClick={() => setStage(Math.min(2, stage + 1))} disabled={stage >= 2}>
            Next
          </button>
          <button type="button" className="btn" onClick={() => setStage(0)} disabled={stage === 0}>
            Start over
          </button>
        </div>
      </div>
    </ExplainFigure>
  );
}

/* ------------------------------------------------------------------ 2 */

const WIDTHS = [1, 2, 3, 4, 6, 8];

/** Deterministic, so results can be shared by every render (module-level cache). */
const TRAINED = new Map<number, TrainState>();
function trained(width: number): TrainState {
  const hit = TRAINED.get(width);
  if (hit) return hit;
  let s = trainAlgo.init({ ...DEFAULT_TRAIN, width, seed: 7 });
  for (let i = 0; i < 1500; i++) s = trainAlgo.step(s);
  TRAINED.set(width, s);
  return s;
}

/** More hidden units = more lines to combine = more complicated shapes. */
export function MoreNeuronsMoreBends() {
  const palette = usePalette();
  const [wi, setWi] = useState(0);
  const width = WIDTHS[wi];
  const s = useMemo(() => trained(width), [width]);
  const p = useCallback((x: number, y: number) => predict(s.net, x, y), [s]);
  const hidden = s.net.layers[0];
  return (
    <ExplainFigure title="How many hidden neurons does a circle need?" tryThis="Start with 1 hidden neuron, then add more. Each faint line is one hidden neuron’s own straight cut.">
      <Split>
        <DecisionBoundary
          predict={p}
          points={s.train}
          resolution={55}
          overlay={Array.from({ length: hidden.nOut }, (_, j) => {
            const [a, b] = [hidden.W[j * 2], hidden.W[j * 2 + 1]];
            const c = hidden.b[j];
            const pts = Math.abs(b) > Math.abs(a) ? [[-2, -(a * -2 + c) / b], [2, -(a * 2 + c) / b]] : [[-(b * -2 + c) / a, -2], [-(b * 2 + c) / a, 2]];
            return <line key={j} x1={pts[0][0]} y1={pts[0][1]} x2={pts[1][0]} y2={pts[1][1]} stroke={palette.ink} strokeOpacity={0.45} strokeWidth={1.5} vectorEffect="non-scaling-stroke" />;
          })}
          label={`Network with ${width} hidden neurons trained on a ring around a centre cluster`}
        />
        <Side>
          <Range label="Hidden neurons:" value={wi} min={0} max={WIDTHS.length - 1} onChange={setWi} format={(i) => String(WIDTHS[i])} />
          <Readout items={[{ label: "Correct on new data", value: `${(s.testAcc * 100).toFixed(0)}%` }]} />
          <Story minLines={7}>
            {width === 1
              ? "One hidden neuron draws one straight line. The output can only say ‘this side or that side’, so it can never wrap around the inner cluster."
              : width === 2
                ? "Two lines make a strip or a wedge: better, but a closed shape needs at least three sides."
                : `With ${width} hidden neurons, the output neuron combines ${width} cuts into a closed, rounded region. Smooth activations (tanh) blur the corners into a curve.`}
          </Story>
        </Side>
      </Split>
    </ExplainFigure>
  );
}

/* ------------------------------------------------------------------ 3 */

const X_IN = 0.8;
const TARGET = 1;
const START: Net = {
  hidden: "tanh",
  layers: [
    { nIn: 1, nOut: 2, W: [0.5, -0.8], b: [0.1, 0.2] },
    { nIn: 2, nOut: 1, W: [0.7, -0.4], b: [0] },
  ],
};
type WeightId = "a" | "b" | "c" | "d";
const WEIGHT_NAMES: Record<WeightId, string> = { a: "in→h1", b: "in→h2", c: "h1→out", d: "h2→out" };
const getW = (n: Net, id: WeightId) => (id === "a" ? n.layers[0].W[0] : id === "b" ? n.layers[0].W[1] : id === "c" ? n.layers[1].W[0] : n.layers[1].W[1]);
const withW = (n: Net, id: WeightId, v: number): Net => ({
  hidden: n.hidden,
  layers: n.layers.map((L, l) => ({ ...L, W: L.W.map((w, k) => ((id === "a" && l === 0 && k === 0) || (id === "b" && l === 0 && k === 1) || (id === "c" && l === 1 && k === 0) || (id === "d" && l === 1 && k === 1) ? v : w)) })),
});

/** Backprop on a 1-2-1 network: the gradient predicts how the loss responds to a wiggle. */
export function BlameGame() {
  const hydrated = useHydrated();
  const [net, setNet] = useState<Net>(START);
  const [shown, setShown] = useState(false);
  const [pick, setPick] = useState<WeightId>("c");
  const g = backprop(net, [X_IN], TARGET);
  const grads: Record<WeightId, number> = { a: g.dW[0][0], b: g.dW[0][1], c: g.dW[1][0], d: g.dW[1][1] };
  const h = g.as[1];
  const p = g.as[2][0];
  const wiggle = 0.1;
  const after = backprop(withW(net, pick, getW(net, pick) + wiggle), [X_IN], TARGET).loss;
  const nodes = { in: [40, 130], h1: [210, 50], h2: [210, 210], out: [380, 130] } as const;
  const edge = (from: readonly number[], to: readonly number[], id: WeightId) => {
    const w = getW(net, id);
    const mx = (from[0] + to[0]) / 2;
    const my = (from[1] + to[1]) / 2;
    // Offset the labels perpendicular to the edge so they never sit on the line.
    const dx = to[0] - from[0];
    const dy = to[1] - from[1];
    const len = Math.hypot(dx, dy);
    const nx = -dy / len;
    const ny = dx / len;
    const off = (d: number) => ({ x: mx + nx * d, y: my + ny * d });
    const top = off(-16);
    const bottom = off(20);
    return (
      <g key={id}>
        <line x1={from[0]} y1={from[1]} x2={to[0]} y2={to[1]} stroke={w >= 0 ? "var(--fwd)" : "var(--bwd)"} strokeWidth={1 + Math.min(6, Math.abs(w) * 4)} strokeOpacity={id === pick ? 1 : 0.55} />
        <text x={top.x} y={top.y + 4} fontSize={12} textAnchor="middle" fill="var(--ink)" fontWeight={id === pick ? 700 : 400}>w = {w.toFixed(2)}</text>
        {shown && (
          <text x={bottom.x} y={bottom.y + 4} fontSize={12} textAnchor="middle" fill="var(--bwd)" fontWeight={600}>
            blame {grads[id] >= 0 ? "+" : ""}{grads[id].toFixed(3)}
          </text>
        )}
      </g>
    );
  };
  const node = (pos: readonly number[], label: string, value: string) => (
    <g>
      <circle cx={pos[0]} cy={pos[1]} r={22} fill="var(--paper-raised)" stroke="var(--ink)" strokeWidth={1.5} />
      <text x={pos[0]} y={pos[1] + 4} fontSize={12} textAnchor="middle" fill="var(--ink)">{value}</text>
      <text x={pos[0]} y={pos[1] + 38} fontSize={11} textAnchor="middle" fill="var(--ink-faint)">{label}</text>
    </g>
  );
  return (
    <ExplainFigure title="Backpropagation: who is to blame, and by how much?" tryThis="Show the blame, pick a weight and compare the prediction with what really happens. Then press Learn a few times.">
      <div className="flex flex-col gap-4">
        <svg viewBox="0 0 420 260" className="block h-auto w-full rounded-[4px] border border-rule bg-raised" role="img" aria-label="A tiny network: one input, two hidden neurons, one output, with weights and their gradients">
          {hydrated && (
            <>
              {edge(nodes.in, nodes.h1, "a")}
              {edge(nodes.in, nodes.h2, "b")}
              {edge(nodes.h1, nodes.out, "c")}
              {edge(nodes.h2, nodes.out, "d")}
              {node(nodes.in, "in", X_IN.toFixed(1))}
              {node(nodes.h1, "h1", h[0].toFixed(2))}
              {node(nodes.h2, "h2", h[1].toFixed(2))}
              {node(nodes.out, `out (want ${TARGET})`, p.toFixed(2))}
            </>
          )}
        </svg>
        <div className="grid gap-4 sm:grid-cols-2">
          <Side>
            <Readout items={[{ label: "Prediction (should be 1)", value: p.toFixed(3) }, { label: "Loss", value: g.loss.toFixed(3) }]} />
            <div className="flex flex-wrap gap-2">
              <button type="button" className="btn" onClick={() => setShown(!shown)}>
                {shown ? "Hide blame" : "Backward pass: show blame"}
              </button>
              <button type="button" className="btn btn-primary" onClick={() => { setNet(sgdUpdate(net, g.dW, g.db, 1)); setShown(true); }}>
                Learn (one step)
              </button>
              <button type="button" className="btn" onClick={() => setNet(START)}>
                Reset
              </button>
            </div>
          </Side>
          <Side>
            <div className="flex flex-col gap-1">
              <span className="field-label">Wiggle one weight by +0.1</span>
              <Choice label="Weight" options={["a", "b", "c", "d"] as const} value={pick} onChange={setPick} format={(id) => WEIGHT_NAMES[id]} />
            </div>
            <Readout
              items={[
                { label: "Blame × 0.1 predicts", value: `${(grads[pick] * wiggle >= 0 ? "+" : "")}${(grads[pick] * wiggle).toFixed(4)}` },
                { label: "Real change in loss", value: `${after - g.loss >= 0 ? "+" : ""}${(after - g.loss).toFixed(4)}` },
              ]}
            />
          </Side>
        </div>
      </div>
    </ExplainFigure>
  );
}
