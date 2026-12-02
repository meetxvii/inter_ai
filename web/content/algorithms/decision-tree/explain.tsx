"use client";

/**
 * Mini-interactives for explain.mdx. Running example: past loans placed by
 * income (x) and existing debt (y). Blue = repaid (class 1), orange = defaulted.
 */
import { useCallback, useMemo, useState, type ReactNode } from "react";
import { ExplainFigure } from "@/components/explain/ExplainFigure";
import { Bars, Choice, Range, Readout, Side, Split, Story } from "@/components/explain/widgets";
import { DecisionBoundary } from "@/components/viz/DecisionBoundary";
import { makeClassification2D, type LabeledPoint } from "@/lib/datasets/classification2d";
import { createRng } from "@/lib/engine/random";
import { bestSplit, growFull, growStep, initTree, nextOpenNode, predictTree, splitSegments, type Tree, type TreeOptions } from "@/lib/ml/tree";
import { usePalette } from "@/lib/viz/palette";

const income = (x: number) => `${(50 + 25 * x).toFixed(0)}k`;
const debt = (y: number) => `${(25 + 12 * y).toFixed(0)}%`;

/** Loans: repaid when income is decent and debt is not too high, with a little noise. */
const LOANS: LabeledPoint[] = (() => {
  const rng = createRng(12);
  return Array.from({ length: 150 }, () => {
    const x = rng.next() * 2.6 - 1.3;
    const y = rng.next() * 2.6 - 1.3;
    let label: 0 | 1 = x > -0.25 && y < 0.45 ? 1 : 0;
    if (rng.next() < 0.05) label = (1 - label) as 0 | 1;
    return { x, y, label };
  });
})();
const TARGETS = LOANS.map((p) => p.label as number);
const ALL = LOANS.map((_, i) => i);
const gini = (p: number) => 2 * p * (1 - p);

function Legend() {
  return (
    <p className="text-xs text-ink-faint">
      Each dot is a past loan: income → and existing debt ↑. <span className="font-semibold text-fwd">Blue</span> = repaid, <span className="font-semibold text-bwd">orange</span> = defaulted.
    </p>
  );
}

/* ------------------------------------------------------------------ 1 */

/** Pick the first question yourself and see how well it separates the loans. */
export function FirstQuestion() {
  const palette = usePalette();
  const [feature, setFeature] = useState<0 | 1>(1);
  const [t, setT] = useState(0.9);
  const side = (p: LabeledPoint) => (feature === 0 ? p.x : p.y) <= t;
  const yes = LOANS.filter(side);
  const no = LOANS.filter((p) => !side(p));
  const rate = (g: LabeledPoint[]) => (g.length ? g.filter((p) => p.label === 1).length / g.length : 0);
  const mess = (yes.length * gini(rate(yes)) + no.length * gini(rate(no))) / LOANS.length;
  const before = gini(rate(LOANS));
  const best = useMemo(() => bestSplit(LOANS, TARGETS, ALL, { criterion: "gini", maxDepth: 1, minLeaf: 1 }, [0, 1]), []);
  const predict = useCallback((x: number, y: number) => {
    const s = (feature === 0 ? x : y) <= t;
    return 0.5 + (rate(s ? yes : no) - 0.5) * 0.8;
  }, [feature, t, yes, no]);
  const q = feature === 0 ? `Is income ≤ ${income(t)}?` : `Is debt ≤ ${debt(t)}?`;
  return (
    <ExplainFigure title="Choose the first question" tryThis="Find the question that makes the two groups as pure as possible (lowest messiness). Then compare with the computer’s choice.">
      <div className="mb-3">
        <Choice label="Ask about" options={[0, 1] as const} value={feature} onChange={(f) => setFeature(f)} format={(f) => (f === 0 ? "Income" : "Debt")} />
      </div>
      <Split>
        <DecisionBoundary
          predict={predict}
          points={LOANS}
          resolution={40}
          overlay={
            feature === 0 ? (
              <line x1={t} x2={t} y1={-1.5} y2={1.5} stroke={palette.ink} strokeWidth={2.5} vectorEffect="non-scaling-stroke" />
            ) : (
              <line x1={-1.5} x2={1.5} y1={t} y2={t} stroke={palette.ink} strokeWidth={2.5} vectorEffect="non-scaling-stroke" />
            )
          }
          label={`Loans split by the question: ${q}`}
        />
        <Side>
          <Legend />
          <Range label="Cut at" value={t} min={-1.3} max={1.3} step={0.05} onChange={setT} format={(v) => (feature === 0 ? income(v) : debt(v))} />
          <p className="text-sm font-semibold">{q}</p>
          <Readout
            items={[
              { label: "Yes group: repaid", value: `${(rate(yes) * 100).toFixed(0)}% of ${yes.length}` },
              { label: "No group: repaid", value: `${(rate(no) * 100).toFixed(0)}% of ${no.length}` },
              { label: "Messiness (Gini)", value: `${before.toFixed(2)} → ${mess.toFixed(2)}` },
            ]}
          />
          {best && (
            <button
              type="button"
              className="btn self-start"
              onClick={() => {
                setFeature(best.feature);
                setT(Math.round(best.threshold * 20) / 20);
              }}
            >
              Show the best question
            </button>
          )}
        </Side>
      </Split>
    </ExplainFigure>
  );
}

/* ------------------------------------------------------------------ 2 */

const GROW_OPTS: TreeOptions = { criterion: "gini", maxDepth: 4, minLeaf: 4 };

function Flow({ tree, id, last, label }: { tree: Tree; id: number; last: number; label?: string }): ReactNode {
  const n = tree.nodes[id];
  const head = label ? <span className="text-ink-faint">{label} </span> : null;
  if (!n.split) {
    const repaid = n.value >= 0.5;
    return (
      <li>
        {head}
        <span className={repaid ? "text-fwd" : "text-bwd"}>
          {repaid ? "Approve" : "Decline"} ({(n.value * 100).toFixed(0)}% repaid, {n.samples.length} loans)
        </span>
      </li>
    );
  }
  const q = n.split.feature === 0 ? `income ≤ ${income(n.split.threshold)}?` : `debt ≤ ${debt(n.split.threshold)}?`;
  return (
    <li>
      {head}
      <span className={id === last ? "rounded-[2px] bg-[var(--rule)] px-1 font-semibold" : "font-semibold"}>{q}</span>
      <ul className="ml-4 border-l border-rule pl-3">
        <Flow tree={tree} id={n.split.left} last={last} label="yes →" />
        <Flow tree={tree} id={n.split.right} last={last} label="no →" />
      </ul>
    </li>
  );
}

/** Grow the tree one question at a time; see the map and the flowchart. */
export function GrowTheTree() {
  const palette = usePalette();
  const [history, setHistory] = useState<Tree[]>(() => [initTree(LOANS, TARGETS, ALL, GROW_OPTS)]);
  const tree = history[history.length - 1];
  const done = nextOpenNode(tree) < 0;
  const grow = () => {
    let t = tree;
    // Skip "stay a leaf" decisions so every press adds a visible question.
    const before = t.nodes.length;
    while (nextOpenNode(t) >= 0 && t.nodes.length === before) t = growStep(t, LOANS, TARGETS);
    setHistory((h) => [...h, t]);
  };
  const lastSplit = [...tree.nodes].reverse().find((n) => n.split)?.id ?? -1;
  const predict = useCallback((x: number, y: number) => predictTree(tree, x, y), [tree]);
  const segs = splitSegments(tree, [-1.5, 1.5, -1.5, 1.5]);
  const questions = tree.nodes.filter((n) => n.split).length;
  const correct = LOANS.filter((p) => (predictTree(tree, p.x, p.y) >= 0.5 ? 1 : 0) === p.label).length;
  return (
    <ExplainFigure title="Growing the tree, one question at a time" tryThis="Keep pressing until it stops. Each new line on the map is one new question in the flowchart.">
      <Split ratio="1fr_1fr">
        <DecisionBoundary
          predict={predict}
          points={LOANS}
          resolution={50}
          overlay={segs.map((s) => (
            <line key={s.id} x1={s.x0} y1={s.y0} x2={s.x1} y2={s.y1} stroke={palette.ink} strokeWidth={s.id === lastSplit ? 3 : 1.5} vectorEffect="non-scaling-stroke" />
          ))}
          label={`Decision tree with ${questions} questions`}
        />
        <Side>
          <div className="flex flex-wrap gap-2">
            <button type="button" className="btn btn-primary" onClick={grow} disabled={done}>
              {done ? "Fully grown" : "Ask one more question"}
            </button>
            <button type="button" className="btn" onClick={() => setHistory((h) => (h.length > 1 ? h.slice(0, -1) : h))} disabled={history.length < 2}>
              Back
            </button>
          </div>
          <Readout items={[{ label: "Questions", value: String(questions) }, { label: "Loans classified right", value: `${correct} of ${LOANS.length}` }]} />
          <ul className="max-h-64 overflow-auto text-xs leading-relaxed">
            <Flow tree={tree} id={0} last={lastSplit} />
          </ul>
        </Side>
      </Split>
    </ExplainFigure>
  );
}

/* ------------------------------------------------------------------ 3 */

const NOISY = makeClassification2D("moons", { n: 200, noise: 0.25, seed: 13 });
const TEST = makeClassification2D("moons", { n: 400, noise: 0.25, seed: 1013 });
const DEPTHS = [1, 2, 3, 4, 5, 6, 8, 10, 14];

/** Deeper trees fit the training data perfectly and new data worse. */
export function HowDeep() {
  const [di, setDi] = useState(2);
  const trees = useMemo(
    () => DEPTHS.map((d) => growFull(NOISY, NOISY.map((p) => p.label), NOISY.map((_, i) => i), { criterion: "gini", maxDepth: d, minLeaf: 1 })),
    [],
  );
  const acc = (t: Tree, data: LabeledPoint[]) => data.filter((p) => (predictTree(t, p.x, p.y) >= 0.5 ? 1 : 0) === p.label).length / data.length;
  const testAcc = useMemo(() => trees.map((t) => acc(t, TEST)), [trees]);
  const tree = trees[di];
  const predict = useCallback((x: number, y: number) => predictTree(tree, x, y), [tree]);
  const leaves = tree.nodes.filter((n) => !n.split).length;
  return (
    <ExplainFigure title="How many questions is too many?" tryThis="Slide the depth from 1 to 14. Watch the training score and the new-data score part ways.">
      <Split>
        <DecisionBoundary predict={predict} points={NOISY} resolution={60} label={`Tree of depth ${DEPTHS[di]} on noisy data`} />
        <Side>
          <Range label="Maximum depth:" value={di} min={0} max={DEPTHS.length - 1} onChange={setDi} format={(i) => String(DEPTHS[i])} />
          <Readout
            items={[
              { label: "Leaves (final boxes)", value: String(leaves) },
              { label: "Right on training data", value: `${(acc(tree, NOISY) * 100).toFixed(0)}%` },
              { label: "Right on new data", value: `${(testAcc[di] * 100).toFixed(0)}%` },
            ]}
          />
          <Bars values={testAcc.map((a) => a * 100)} labels={DEPTHS.map(String)} highlight={di} format={(v) => v.toFixed(0)} caption="% right on 400 new points, by depth" height={6} />
          <Story>
            {DEPTHS[di] <= 2
              ? "Too few questions: the boxes are too big to follow the curves."
              : DEPTHS[di] >= 10
                ? "So many questions that every stray point gets its own little box. 100% on training data, worse on new data: the tree has memorised noise."
                : "A handful of questions captures the shape without chasing every stray point."}
          </Story>
        </Side>
      </Split>
    </ExplainFigure>
  );
}
