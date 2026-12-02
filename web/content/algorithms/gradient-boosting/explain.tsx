"use client";

/**
 * Mini-interactives for explain.mdx: boosting as "fix the leftovers", one tiny
 * tree at a time, and the learning-rate / number-of-trees trade-off.
 * Residuals use the gradient colour (orange), as everywhere else.
 */
import { useMemo, useState } from "react";
import { ExplainFigure } from "@/components/explain/ExplainFigure";
import { Choice, DataPlot, Range, Readout, Side, Split, Story, curvePath } from "@/components/explain/widgets";
import { SeriesChart } from "@/components/viz/SeriesChart";
import { predictTree } from "@/lib/ml/tree";
import { DEFAULTS, type Params, type State, algo, ensemblePredict } from "./algo";

const EXT: [number, number, number, number] = [-1.1, 1.1, -1.3, 1.3];

function run(params: Params, steps: number): State[] {
  let s = algo.init(params);
  const out = [s];
  for (let i = 0; i < steps; i++) {
    s = algo.step(s);
    out.push(s);
  }
  return out;
}

/* ------------------------------------------------------------------ 1 */

/** Step through boosting: each new stump is fitted to what the model still gets wrong. */
export function FixTheLeftovers() {
  const [lr, setLr] = useState(0.5);
  const [t, setT] = useState(0);
  const states = useMemo(() => run({ ...DEFAULTS, noise: 0.1, lr }, 40), [lr]);
  const s = states[t];
  const prev = t > 0 ? states[t - 1] : null;
  const tree = t > 0 ? s.trees[t - 1] : null;
  const leftovers = prev ? s.train.map((p, i) => ({ x: p.x, y: p.y - prev.trainPred[i] })) : s.train.map((p) => ({ x: p.x, y: p.y - s.f0 }));
  return (
    <ExplainFigure title="Each tree fixes what the team still gets wrong" tryThis="Add trees one by one. Watch the leftovers in the lower panel shrink towards a flat, random scatter.">
      <Split>
        <div className="flex min-w-0 flex-col gap-2">
          <p className="text-xs font-semibold text-ink-soft">The team’s prediction so far</p>
          <DataPlot
            extent={EXT}
            aspect={0.55}
            label={`Data and the boosted model after ${t} trees`}
            render={(sc) => (
              <>
                {s.train.map((p, i) => (
                  <line key={`r${i}`} x1={sc.sx(p.x)} x2={sc.sx(p.x)} y1={sc.sy(p.y)} y2={sc.sy(s.trainPred[i])} stroke="var(--bwd)" strokeOpacity={0.6} />
                ))}
                <path d={curvePath(sc, (x) => ensemblePredict(s, x), 400)} fill="none" stroke="var(--ink)" strokeWidth={2.5} />
                {s.train.map((p, i) => (
                  <circle key={i} cx={sc.sx(p.x)} cy={sc.sy(p.y)} r={2.8} fill="var(--ink)" />
                ))}
              </>
            )}
          />
          <p className="mt-1 text-xs font-semibold text-ink-soft">{t === 0 ? "Leftovers after the first guess (the average)" : `Leftovers tree ${t} was trained on, and its answer`}</p>
          <DataPlot
            extent={[-1.1, 1.1, -1.1, 1.1]}
            aspect={0.4}
            label="The current leftovers (errors) and the newest small tree fitted to them"
            render={(sc) => (
              <>
                {leftovers.map((p, i) => (
                  <circle key={i} cx={sc.sx(p.x)} cy={sc.sy(p.y)} r={2.6} fill="var(--bwd)" />
                ))}
                {tree && <path d={curvePath(sc, (x) => predictTree(tree, x, 0), 400)} fill="none" stroke="var(--ink)" strokeWidth={2.5} />}
              </>
            )}
          />
        </div>
        <Side>
          <Choice label="Learning rate" options={[0.1, 0.5, 1] as const} value={lr} onChange={(v) => { setLr(v); setT(0); }} format={(v) => `learning rate ${v}`} />
          <div className="flex flex-wrap gap-2">
            <button type="button" className="btn btn-primary" onClick={() => setT(Math.min(t + 1, states.length - 1))} disabled={t >= states.length - 1}>
              Add a tree
            </button>
            <button type="button" className="btn" onClick={() => setT(Math.min(t + 10, states.length - 1))} disabled={t >= states.length - 1}>
              +10
            </button>
            <button type="button" className="btn" onClick={() => setT(0)} disabled={t === 0}>
              Start over
            </button>
          </div>
          <Readout items={[{ label: "Trees", value: String(t) }, { label: "Average squared error", value: (s.trainMse * 100).toFixed(1) }]} />
          <Story minLines={7}>
            {t === 0
              ? "The first guess is just the average of all the data: a flat line. The orange leftovers show how far off each point is."
              : t === 1
                ? `Tree 1 is a “stump”: one question (is x left or right of a cut?) and two answers. It was trained to predict the leftovers, not the data. Then ${lr === 1 ? "its whole answer" : `${lr * 100}% of its answer`} was added to the team.`
                : `Tree ${t} looked at the leftovers the team of ${t - 1} still had, and nudged the prediction to shrink them. No tree is clever on its own; the sum is.`}
          </Story>
        </Side>
      </Split>
    </ExplainFigure>
  );
}

/* ------------------------------------------------------------------ 2 */

const N_TREES = 200;

/** Big steps fit fast and overfit; small steps take longer and end up better. */
export function StepSizeRace() {
  const fast = useMemo(() => run({ ...DEFAULTS, noise: 0.25, depth: 3, lr: 1 }, N_TREES), []);
  const slow = useMemo(() => run({ ...DEFAULTS, noise: 0.25, depth: 3, lr: 0.05 }, N_TREES), []);
  const [t, setT] = useState(20);
  const series = [
    { label: "learning rate 1 (new data)", data: fast.map((s, i) => ({ x: i, y: s.testMse })) },
    { label: "learning rate 0.05 (new data)", data: slow.map((s, i) => ({ x: i, y: s.testMse })), dash: "5 4" },
  ];
  const bestFast = Math.min(...fast.map((s) => s.testMse));
  const bestSlow = Math.min(...slow.map((s) => s.testMse));
  return (
    <ExplainFigure title="Big steps or small steps?" tryThis="Slide the number of trees. Where is each curve lowest, and how long does each stay near its best?">
      <Split>
        <div className="flex min-w-0 flex-col gap-3">
          <DataPlot
            extent={EXT}
            aspect={0.6}
            label={`Two boosted models after ${t} trees`}
            render={(sc) => (
              <>
                {fast[t].train.map((p, i) => (
                  <circle key={i} cx={sc.sx(p.x)} cy={sc.sy(p.y)} r={2.6} fill="var(--ink-faint)" />
                ))}
                <path d={curvePath(sc, (x) => ensemblePredict(fast[t], x), 400)} fill="none" stroke="var(--ink)" strokeWidth={2} />
                <path d={curvePath(sc, (x) => ensemblePredict(slow[t], x), 400)} fill="none" stroke="var(--ink)" strokeWidth={2.5} strokeDasharray="6 4" />
              </>
            )}
          />
          <SeriesChart series={series} markerX={t} yRange={[0, Math.max(0.3, fast[0].testMse)]} xLabel="trees →" label="Error on new data against number of trees, for two learning rates" />
        </div>
        <Side>
          <Range label="Trees:" value={t} min={0} max={N_TREES} onChange={setT} />
          <Readout
            items={[
              { label: "Rate 1: error on new data", value: (fast[t].testMse * 100).toFixed(1) },
              { label: "Rate 0.05: error on new data", value: (slow[t].testMse * 100).toFixed(1) },
              { label: "Best each ever reaches", value: `${(bestFast * 100).toFixed(1)} / ${(bestSlow * 100).toFixed(1)}` },
            ]}
          />
          <Story minLines={6}>
            Learning rate 1 (solid) trusts every tree completely. It hits its best after just a couple of trees, then chases the noise and gets steadily worse: stop one tree late and you pay for it. Learning rate 0.05 (dashed) takes only a small bit of each tree. It needs many more trees, reaches about the same best, and stays near it for a long stretch, so the exact stopping point barely matters.
          </Story>
        </Side>
      </Split>
    </ExplainFigure>
  );
}
