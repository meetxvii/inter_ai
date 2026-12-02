"use client";

/**
 * Mini-interactives for explain.mdx: overfitting with a wiggly curve, an L2
 * penalty taming it, dropout as random absences, and early stopping on a real
 * (deliberately oversized) network.
 */
import { useCallback, useMemo, useState } from "react";
import { ExplainFigure } from "@/components/explain/ExplainFigure";
import { Bars, Choice, DataPlot, Range, Readout, Side, Split, Story, curvePath } from "@/components/explain/widgets";
import { DecisionBoundary } from "@/components/viz/DecisionBoundary";
import { SeriesChart } from "@/components/viz/SeriesChart";
import { createRng } from "@/lib/engine/random";
import { trailToArray } from "@/lib/engine/trail";
import { useHydrated } from "@/lib/viz/useHydrated";
import { DEFAULTS, type State, algo, prob } from "./algo";

/* ------------------------------------------------------------------ 1 & 2: polynomial fits */

const truth = (x: number) => 0.8 * Math.sin(2.6 * x);
const TRAIN = (() => {
  const rng = createRng(6);
  return Array.from({ length: 10 }, (_, i) => {
    const x = -0.95 + (1.9 * (i + 0.2 + rng.next() * 0.6)) / 10;
    return { x, y: truth(x) + rng.normal() * 0.18 };
  });
})();
const TEST = (() => {
  const rng = createRng(60);
  return Array.from({ length: 100 }, () => {
    const x = -0.95 + rng.next() * 1.9;
    return { x, y: truth(x) + rng.normal() * 0.18 };
  });
})();

/** Least-squares polynomial of degree d with an L2 penalty λ on all but the constant. */
function polyFit(d: number, lambda: number): number[] {
  const n = d + 1;
  const A = Array.from({ length: n }, () => new Array(n + 1).fill(0));
  for (const p of TRAIN) {
    const v = Array.from({ length: n }, (_, k) => p.x ** k);
    for (let i = 0; i < n; i++) {
      for (let j = 0; j < n; j++) A[i][j] += v[i] * v[j];
      A[i][n] += v[i] * p.y;
    }
  }
  for (let i = 1; i < n; i++) A[i][i] += lambda + 1e-10;
  for (let c = 0; c < n; c++) {
    let p = c;
    for (let r = c + 1; r < n; r++) if (Math.abs(A[r][c]) > Math.abs(A[p][c])) p = r;
    [A[c], A[p]] = [A[p], A[c]];
    for (let r = 0; r < n; r++) {
      if (r === c) continue;
      const k = A[r][c] / A[c][c];
      for (let j = c; j <= n; j++) A[r][j] -= k * A[c][j];
    }
  }
  return A.map((row, i) => row[n] / A[i][i]);
}
const evalPoly = (w: number[], x: number) => w.reduce((s, c, k) => s + c * x ** k, 0);
const mse = (w: number[], data: { x: number; y: number }[]) => data.reduce((s, p) => s + (evalPoly(w, p.x) - p.y) ** 2, 0) / data.length;

function CurvePlot({ w, label }: { w: number[]; label: string }) {
  return (
    <DataPlot
      extent={[-1.05, 1.05, -1.6, 1.6]}
      label={label}
      render={(s) => (
        <>
          {TEST.map((p, i) => (
            <circle key={`t${i}`} cx={s.sx(p.x)} cy={s.sy(p.y)} r={2.2} fill="var(--ink-faint)" fillOpacity={0.45} />
          ))}
          <path d={curvePath(s, (x) => evalPoly(w, x), 400)} fill="none" stroke="var(--ink)" strokeWidth={2.5} />
          {TRAIN.map((p, i) => (
            <circle key={i} cx={s.sx(p.x)} cy={s.sy(p.y)} r={5} fill="var(--ink)" stroke="var(--paper-raised)" strokeWidth={1.5} />
          ))}
        </>
      )}
    />
  );
}

/** Degree slider: from too simple to memorising. */
export function Memorise() {
  const [d, setD] = useState(3);
  const w = useMemo(() => polyFit(d, 0), [d]);
  const tr = mse(w, TRAIN);
  const te = mse(w, TEST);
  return (
    <ExplainFigure title="Ten practice questions, a hundred exam questions" tryThis="Raise the flexibility from 1 to 9. The big dots are what the model studied; the faint dots are the real exam.">
      <Split ratio="1.2fr_1fr">
        <CurvePlot w={w} label={`A curve with ${d + 1} adjustable numbers fitted to ten training points`} />
        <Side>
          <Range label="Flexibility (adjustable numbers):" value={d} min={1} max={9} onChange={setD} format={(v) => String(v + 1)} />
          <Readout
            items={[
              { label: "Error on the 10 it studied", value: (tr * 100).toFixed(1) },
              { label: "Error on 100 new ones", value: te > 99 ? "huge" : (te * 100).toFixed(1) },
            ]}
          />
          <Story minLines={6}>
            {d <= 1
              ? "Too rigid: a straight line can’t follow the wave. Wrong on practice and on the exam (underfitting)."
              : d <= 4
                ? "Flexible enough to follow the real shape, not so flexible that it chases each dot. Good on both."
                : d >= 8
                  ? "With as many knobs as data points, it threads through every practice dot exactly, and swings wildly in between. Perfect on practice, terrible on the exam: overfitting."
                  : "Getting twitchy: practice error keeps falling, but exam error has started to rise."}
          </Story>
        </Side>
      </Split>
    </ExplainFigure>
  );
}

const LAMBDAS = [0, 1e-6, 1e-4, 1e-3, 1e-2, 0.1, 1];

/** Same over-flexible curve, now with a penalty on big weights. */
export function PenaltyOnSize() {
  const [li, setLi] = useState(0);
  const lambda = LAMBDAS[li];
  const w = useMemo(() => polyFit(9, lambda), [lambda]);
  const te = mse(w, TEST);
  const size = Math.sqrt(w.slice(1).reduce((s, v) => s + v * v, 0));
  return (
    <ExplainFigure title="Keep the flexibility, charge for big weights" tryThis="Slide the penalty up from zero. Watch the weights shrink and the wiggles calm down. What happens at the far right?">
      <Split ratio="1.2fr_1fr">
        <CurvePlot w={w} label={`Ten-weight curve with an L2 penalty of ${lambda}`} />
        <Side>
          <Range label="Penalty strength (λ):" value={li} min={0} max={LAMBDAS.length - 1} onChange={setLi} format={(i) => String(LAMBDAS[i])} />
          <Bars values={w.slice(1).map((v) => Math.abs(v))} labels={w.slice(1).map((_, k) => `x${k + 1 > 1 ? "^" + (k + 1) : ""}`)} format={(v) => (v >= 100 ? v.toExponential(0) : v.toFixed(1))} caption="Size of each weight" height={5} />
          <Readout items={[{ label: "Total weight size", value: size >= 1000 ? size.toExponential(1) : size.toFixed(1) }, { label: "Error on new data", value: te > 99 ? "huge" : (te * 100).toFixed(1) }]} />
          <Story minLines={4}>
            {lambda === 0
              ? "No penalty: the weights grow huge and pull against each other to hit every point exactly."
              : lambda >= 0.1
                ? "Penalty too strong: the model is forced to be almost flat, and underfits again."
                : "Big weights now cost something, so the model only uses them where they really reduce error. The wiggles fade."}
          </Story>
        </Side>
      </Split>
    </ExplainFigure>
  );
}

/* ------------------------------------------------------------------ 3: dropout */

const LAYERS = [4, 7, 7, 1];

/** A small network where random hidden units sit out each training step. */
export function RandomAbsences() {
  const hydrated = useHydrated();
  const [rate, setRate] = useState(0.5);
  const [round, setRound] = useState(1);
  const masks = useMemo(() => {
    const rng = createRng(round * 13 + Math.round(rate * 100));
    return LAYERS.map((n, l) => Array.from({ length: n }, () => (l === 0 || l === LAYERS.length - 1 ? true : rng.next() >= rate)));
  }, [round, rate]);
  const W = 400;
  const H = 220;
  const pos = (l: number, i: number) => ({ x: 40 + (l * (W - 80)) / (LAYERS.length - 1), y: H / 2 + (i - (LAYERS[l] - 1) / 2) * 26 });
  const active = masks.slice(1, -1).flat().filter(Boolean).length;
  const total = masks.slice(1, -1).flat().length;
  return (
    <ExplainFigure title="Dropout: a different team every practice" tryThis="Press Next training step a few times. Each time, a random set of hidden units sits out.">
      <Split ratio="1.2fr_1fr">
        <svg viewBox={`0 0 ${W} ${H}`} className="block h-auto w-full rounded-[4px] border border-rule bg-raised" role="img" aria-label="A neural network diagram where some hidden units are switched off">
          {hydrated &&
            LAYERS.slice(0, -1).map((n, l) =>
              Array.from({ length: n }, (_, i) =>
                Array.from({ length: LAYERS[l + 1] }, (_, j) => {
                  const a = pos(l, i);
                  const b = pos(l + 1, j);
                  const on = masks[l][i] && masks[l + 1][j];
                  return <line key={`${l}-${i}-${j}`} x1={a.x} y1={a.y} x2={b.x} y2={b.y} stroke="var(--ink)" strokeOpacity={on ? 0.35 : 0.05} strokeWidth={on ? 1.2 : 0.8} />;
                }),
              ),
            )}
          {hydrated &&
            LAYERS.map((n, l) =>
              Array.from({ length: n }, (_, i) => {
                const p = pos(l, i);
                const on = masks[l][i];
                return <circle key={`n${l}-${i}`} cx={p.x} cy={p.y} r={8} fill={on ? "var(--ink)" : "var(--paper-raised)"} stroke={on ? "var(--ink)" : "var(--rule)"} strokeWidth={1.5} strokeDasharray={on ? undefined : "2 2"} />;
              }),
            )}
        </svg>
        <Side>
          <Range label="Dropout rate:" value={rate} min={0} max={0.8} step={0.1} onChange={setRate} format={(v) => `${(v * 100).toFixed(0)}%`} />
          <button type="button" className="btn btn-primary self-start" onClick={() => setRound(round + 1)}>
            Next training step
          </button>
          <Readout items={[{ label: "Hidden units working this step", value: `${active} of ${total}` }]} />
          <Story minLines={6}>
            No unit can rely on a particular partner being there, so each one has to learn something useful on its own, and the knowledge gets spread across the team. At test time everyone works (with outputs scaled to match), like averaging many slightly different networks.
          </Story>
        </Side>
      </Split>
    </ExplainFigure>
  );
}

/* ------------------------------------------------------------------ 4: early stopping */

type Reg = "none" | "l2" | "dropout";
const STEPS = 400;
const RUNS = new Map<Reg, State[]>();
function runFor(reg: Reg): State[] {
  const hit = RUNS.get(reg);
  if (hit) return hit;
  let s = algo.init({ ...DEFAULTS, l2: reg === "l2" ? 0.01 : 0, dropout: reg === "dropout" ? 0.4 : 0 });
  const out = [s];
  for (let i = 0; i < STEPS; i++) {
    s = algo.step(s);
    if ((i + 1) % 5 === 0) out.push(s);
  }
  RUNS.set(reg, out);
  return out;
}

/** Train an oversized network on 40 noisy points; watch training and test loss part ways. */
export function StopInTime() {
  const [started, setStarted] = useState(false);
  // Training takes about half a second, so it only runs on request (never during server rendering).
  if (!started)
    return (
      <ExplainFigure title="When to stop studying">
        <div className="flex flex-col items-start gap-3">
          <p className="text-sm text-ink-soft">
            A network with about 1,100 weights, trained on only 40 noisy points. Press train to run {STEPS} steps (takes a moment), then scrub through them.
          </p>
          <button type="button" className="btn btn-primary" onClick={() => setStarted(true)}>
            Train the network
          </button>
        </div>
      </ExplainFigure>
    );
  return <TrainedRuns />;
}

function TrainedRuns() {
  const [reg, setReg] = useState<Reg>("none");
  const [ti, setTi] = useState(STEPS / 5);
  const runs = useMemo(() => runFor(reg), [reg]);
  const s = runs[Math.min(ti, runs.length - 1)];
  const last = runs[runs.length - 1];
  const trail = trailToArray(last.trail);
  const predict = useCallback((x: number, y: number) => prob(s.net, x, y), [s]);
  const best = last.best;
  return (
    <ExplainFigure title="When to stop studying" tryThis="With no regularisation, scrub back to where the test loss is lowest and compare the boundary with the final one. Then try the weight penalty and dropout.">
      <div className="mb-3">
        <Choice label="Regularisation" options={["none", "l2", "dropout"] as const} value={reg} onChange={(v) => setReg(v)} format={(r) => (r === "none" ? "None" : r === "l2" ? "Weight penalty (L2)" : "Dropout 40%")} />
      </div>
      <Split>
        <DecisionBoundary predict={predict} points={s.train} resolution={50} label={`Network after ${s.step} steps`} />
        <Side>
          <Range label="Training step:" value={ti} min={0} max={runs.length - 1} onChange={setTi} format={(i) => String(runs[Math.min(i, runs.length - 1)].step)} />
          <SeriesChart
            series={[
              { label: "training loss", data: trail.map((t) => ({ x: t.step, y: t.train })) },
              { label: "test loss", data: trail.map((t) => ({ x: t.step, y: t.test })), dash: "5 4" },
            ]}
            markerX={s.step}
            yRange={[0, 3]}
            xLabel="steps →"
            label="Training and test loss over training"
          />
          <Readout
            items={[
              { label: "Test loss now", value: s.testLoss.toFixed(2) },
              { label: "Best test loss", value: `${best.testLoss.toFixed(2)} at step ${best.step}` },
            ]}
          />
          <Story minLines={4}>
            {reg === "none"
              ? "Training loss heads to zero: the network memorises all 40 points. Test loss bottoms out early, then climbs as it learns the noise. Stopping at the bottom is early stopping."
              : reg === "l2"
                ? "The weight penalty keeps the network from going to extremes: test loss still rises a little, but far less."
                : "Dropout slows the memorising down: test loss rises more slowly than with no regularisation."}
          </Story>
        </Side>
      </Split>
    </ExplainFigure>
  );
}
