"use client";

/**
 * Mini-interactives for explain.mdx. Running example: a town where every house
 * supports the Blues (class 1, blue) or the Oranges (class 0, orange); a new
 * family moves in and we guess their team from the nearest neighbours.
 */
import { useCallback, useMemo, useState } from "react";
import { ExplainFigure } from "@/components/explain/ExplainFigure";
import { Bars, Choice, DataPlot, HBars, Range, Readout, Side, Split, Story } from "@/components/explain/widgets";
import { DecisionBoundary } from "@/components/viz/DecisionBoundary";
import { makeClassification2D, type LabeledPoint } from "@/lib/datasets/classification2d";
import { createRng } from "@/lib/engine/random";
import { usePalette } from "@/lib/viz/palette";
import { accuracy, knnProb, nearest } from "./algo";

const opts = (k: number) => ({ k, metric: "euclidean" as const, weighting: "uniform" as const });

/* ------------------------------------------------------------------ 1 */

const TOWN = makeClassification2D("moons", { n: 120, noise: 0.12, seed: 4 });

/** Click to place the newcomer; see the k nearest houses and their vote. */
export function AskTheNeighbours() {
  const palette = usePalette();
  const [q, setQ] = useState({ x: 0.15, y: 0.1 });
  const [k, setK] = useState(5);
  const [map, setMap] = useState(false);
  const { p, neighbours } = knnProb(TOWN, q.x, q.y, opts(k));
  const blues = neighbours.filter((n) => TOWN[n.index].label === 1).length;
  const ringed = useMemo(() => new Set(neighbours.map((n) => n.index)), [neighbours]);
  const predict = useCallback((x: number, y: number) => (map ? knnProb(TOWN, x, y, opts(k)).p : 0.5), [map, k]);
  const verdict = p > 0.5 ? "Blues" : p < 0.5 ? "Oranges" : "a tie";
  return (
    <ExplainFigure title="A new family moves in" tryThis="Click anywhere to move the newcomer (the black dot). Find a spot where k = 1 and k = 9 disagree.">
      <Split>
        <DecisionBoundary
          predict={predict}
          points={TOWN}
          ringed={ringed}
          resolution={map ? 50 : 8}
          onPick={(x, y) => setQ({ x, y })}
          extraPoints={[{ x: q.x, y: q.y, color: palette.ink, r: 6, ring: true }]}
          overlay={neighbours.map((n) => (
            <line key={n.index} x1={q.x} y1={q.y} x2={TOWN[n.index].x} y2={TOWN[n.index].y} stroke={palette.ink} strokeOpacity={0.5} strokeWidth={1} vectorEffect="non-scaling-stroke" />
          ))}
          label={`Town map of team supporters; the newcomer's ${k} nearest neighbours are linked`}
        />
        <Side>
          <Range label="Ask the nearest k =" value={k} min={1} max={25} step={2} onChange={setK} />
          <HBars
            rows={[
              { label: <span className="text-fwd">Blues</span>, value: blues, color: "var(--fwd)" },
              { label: <span className="text-bwd">Oranges</span>, value: k - blues, color: "var(--bwd)" },
            ]}
            max={k}
            format={(v) => String(v)}
          />
          <Story>
            Of the {k} closest {k === 1 ? "house" : "houses"}, {blues} support the Blues and {k - blues} the Oranges. The vote says: <b>{verdict}</b>
            {k > 1 ? `, with ${(Math.max(p, 1 - p) * 100).toFixed(0)}% of the votes.` : "."}
          </Story>
          <button type="button" className="btn self-start" onClick={() => setMap(!map)}>
            {map ? "Hide the full map" : "Colour the whole map"}
          </button>
        </Side>
      </Split>
    </ExplainFigure>
  );
}

/* ------------------------------------------------------------------ 2 */

const NOISY = makeClassification2D("moons", { n: 160, noise: 0.22, seed: 8 });
const NOISY_TEST = makeClassification2D("moons", { n: 300, noise: 0.22, seed: 9008 });
const KS = [1, 3, 5, 9, 15, 25, 45, 79, 159];

/** k = 1 memorises the noise, huge k ignores the shape; the sweet spot is in between. */
export function HowManyToAsk() {
  const [ki, setKi] = useState(0);
  const k = KS[ki];
  const accs = useMemo(() => KS.map((kk) => accuracy(NOISY, NOISY_TEST, opts(kk))), []);
  const trainAcc = useMemo(() => accuracy(NOISY, NOISY, opts(k)), [k]);
  const predict = useCallback((x: number, y: number) => knnProb(NOISY, x, y, opts(k)).p, [k]);
  const best = accs.indexOf(Math.max(...accs));
  return (
    <ExplainFigure title="Ask one neighbour, or the whole town?" tryThis="Start at k = 1, then slide right. Watch the islands melt, then the whole map turn one colour.">
      <Split>
        <DecisionBoundary predict={predict} points={NOISY} resolution={55} label={`Map coloured by the vote of the ${k} nearest neighbours`} />
        <Side>
          <Range label="k =" value={ki} min={0} max={KS.length - 1} onChange={setKi} format={(i) => String(KS[i])} />
          <Readout
            items={[
              { label: "Right on known houses", value: `${(trainAcc * 100).toFixed(0)}%` },
              { label: "Right on new families", value: `${(accs[ki] * 100).toFixed(0)}%` },
            ]}
          />
          <Bars values={accs.map((a) => a * 100)} labels={KS.map(String)} highlight={ki} format={(v) => v.toFixed(0)} caption="% right on 300 new families, for each k" height={6} />
          <Story>
            {k === 1
              ? "k = 1 copies the single closest house, mistakes and all. Every odd one out gets its own little island. Perfect on houses it has seen, worse on new ones."
              : ki === best
                ? `k = ${k} is about the sweet spot here: enough voters to outvote the odd ones out, few enough to keep the real shape.`
                : k >= 79
                  ? "So many voters that the local picture is lost: most of the map just follows whichever team is bigger overall."
                  : `k = ${k}: smoother than k = 1. Compare with the bars to see if it helps on new families.`}
          </Story>
        </Side>
      </Split>
    </ExplainFigure>
  );
}

/* ------------------------------------------------------------------ 3 */

/** Customers: age (20–70) and yearly income (20,000–120,000). Buys a pension plan if older than about 45. */
const CUSTOMERS = (() => {
  const rng = createRng(31);
  return Array.from({ length: 60 }, () => {
    const age = 20 + rng.next() * 50;
    const income = 20000 + rng.next() * 100000;
    const label: 0 | 1 = age + rng.normal() * 4 > 45 ? 1 : 0;
    return { age, income, label };
  });
})();
const QUERY = { age: 62, income: 41000 };

/** Distance in raw units lets income drown out age; rescaling fixes it. */
export function UnitsMatter() {
  const [mode, setMode] = useState<"raw" | "scaled">("raw");
  const toXY = useCallback(
    (age: number, income: number) => (mode === "raw" ? { x: age, y: income } : { x: (age - 45) / 14.4, y: (income - 70000) / 28900 }),
    [mode],
  );
  const pts: LabeledPoint[] = CUSTOMERS.map((c) => ({ ...toXY(c.age, c.income), label: c.label }));
  const q = toXY(QUERY.age, QUERY.income);
  const near = nearest(pts, q.x, q.y, 5, "euclidean");
  const buyers = near.filter((n) => pts[n.index].label === 1).length;
  const loo = pts.filter((p, i) => {
    const nb = nearest(pts, p.x, p.y, 5, "euclidean", i);
    return (nb.filter((n) => pts[n.index].label === 1).length >= 3 ? 1 : 0) === p.label;
  }).length;
  const ring = new Set(near.map((n) => n.index));
  return (
    <ExplainFigure title="Age in years, income in money" tryThis="Compare which five customers count as ‘nearest’ in each mode.">
      <div className="mb-3">
        <Choice label="Distance" options={["raw", "scaled"] as const} value={mode} onChange={setMode} format={(m) => (m === "raw" ? "Raw numbers" : "Rescaled first")} />
      </div>
      <Split>
        <DataPlot
          extent={[17, 73, 14000, 126000]}
          aspect={0.8}
          axes={false}
          label="Customers by age and income; the five nearest to a 62-year-old are ringed"
          render={(s) => (
            <>
              <line x1={s.sx(45)} x2={s.sx(45)} y1={0} y2={s.H} stroke="var(--rule)" strokeDasharray="4 3" />
              {CUSTOMERS.map((c, i) => (
                <g key={i}>
                  {ring.has(i) && <line x1={s.sx(QUERY.age)} y1={s.sy(QUERY.income)} x2={s.sx(c.age)} y2={s.sy(c.income)} stroke="var(--ink)" strokeOpacity={0.5} />}
                  <circle cx={s.sx(c.age)} cy={s.sy(c.income)} r={4} fill={c.label ? "var(--fwd)" : "var(--bwd)"} stroke="var(--paper-raised)" />
                  {ring.has(i) && <circle cx={s.sx(c.age)} cy={s.sy(c.income)} r={8} fill="none" stroke="var(--ink)" strokeWidth={1.5} />}
                </g>
              ))}
              <circle cx={s.sx(QUERY.age)} cy={s.sy(QUERY.income)} r={6} fill="var(--ink)" />
              <text x={s.W - 6} y={s.H - 6} fontSize={11} textAnchor="end" fill="var(--ink-faint)">age →</text>
              <text x={6} y={14} fontSize={11} fill="var(--ink-faint)">↑ income</text>
            </>
          )}
        />
        <Side>
          <p className="text-xs text-ink-faint">
            <span className="font-semibold text-fwd">Blue</span> bought a pension plan, <span className="font-semibold text-bwd">orange</span> didn’t. Buying depends on age (dashed line at 45). The black dot is a new 62-year-old customer.
          </p>
          <Readout
            items={[
              { label: "Nearest 5 who bought", value: `${buyers} of 5` },
              { label: "Prediction", value: buyers >= 3 ? "Will buy" : "Won’t buy" },
              { label: "Right across all customers", value: `${((loo / pts.length) * 100).toFixed(0)}%` },
            ]}
          />
          <Story minLines={5}>
            {mode === "raw"
              ? "In raw numbers, 1,000 of income counts as much as 1,000 years of age. So ‘nearest’ just means ‘similar income’, and age, the thing that matters, is ignored. The neighbours are people of every age."
              : "After rescaling, one typical spread of age counts as much as one typical spread of income. Now the nearest customers are other people in their sixties, and the prediction is right."}
          </Story>
        </Side>
      </Split>
    </ExplainFigure>
  );
}

/* ------------------------------------------------------------------ 4 */

/** In many dimensions every point is roughly equally far away. */
const DIMS = [1, 2, 3, 5, 10, 20, 50, 100, 500];

export function LostInSpace() {
  const [di, setDi] = useState(1);
  const ratios = useMemo(
    () =>
      DIMS.map((d) => {
        const rng = createRng(d * 7 + 1);
        const pts = Array.from({ length: 200 }, () => Array.from({ length: d }, () => rng.next()));
        const q = Array.from({ length: d }, () => rng.next());
        const ds = pts.map((p) => Math.sqrt(p.reduce((s, v, j) => s + (v - q[j]) ** 2, 0)));
        return Math.min(...ds) / Math.max(...ds);
      }),
    [],
  );
  const d = DIMS[di];
  return (
    <ExplainFigure title="Nearest and farthest in many dimensions" tryThis="Slide from 2 dimensions up to 500.">
      <Split ratio="1fr_1fr">
        <Bars values={ratios.map((r) => r * 100)} labels={DIMS.map(String)} highlight={di} format={(v) => v.toFixed(0)} caption="Nearest neighbour’s distance as a % of the farthest point’s, among 200 random points, by number of dimensions" />
        <Side>
          <Range label="Dimensions:" value={di} min={0} max={DIMS.length - 1} onChange={setDi} format={(i) => String(DIMS[i])} />
          <Story minLines={5}>
            {d <= 3
              ? `In ${d} dimension${d > 1 ? "s" : ""}, the nearest of 200 points is much closer than the farthest (${(ratios[di] * 100).toFixed(0)}%). ‘Nearest’ means something.`
              : `In ${d} dimensions, the nearest point is already ${(ratios[di] * 100).toFixed(0)}% as far as the farthest. Everyone is about equally far from everyone, so ‘my nearest neighbours’ stops being informative.`}
          </Story>
        </Side>
      </Split>
    </ExplainFigure>
  );
}
