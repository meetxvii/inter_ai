"use client";

import { useMemo, useState } from "react";
import { LabFrame, LossMatrix, SeriesChips, lossColors, pct } from "@/components/losslab/common";
import { Note, Select, Slider } from "@/components/viz/Controls";
import { FunctionPlot } from "@/components/viz/FunctionPlot";
import { PlaneView } from "@/components/viz/PlaneView";
import { DATASETS_2D, makeClassification2D, type Dataset2D } from "@/lib/datasets/classification2d";
import { brier, logLoss } from "@/lib/ml/losses";
import { growFull, leafCount, type Tree } from "@/lib/ml/tree";
import { mix, usePalette } from "@/lib/viz/palette";

const CRITERIA = ["gini", "entropy", "misclass"] as const;
type Crit = (typeof CRITERIA)[number];
const NAMES: Record<Crit, string> = { gini: "Gini", entropy: "Entropy", misclass: "Misclassification" };
const IMPURITY: Record<Crit, (p: number) => number> = {
  gini: (p) => 2 * p * (1 - p),
  entropy: (p) => (p <= 0 || p >= 1 ? 0 : -p * Math.log2(p) - (1 - p) * Math.log2(1 - p)),
  misclass: (p) => Math.min(p, 1 - p),
};

/** Leaf probability with Laplace smoothing (n₁ + 1) / (n + 2). */
function predictSmoothed(tree: Tree, x: number, y: number): number {
  let node = tree.nodes[0];
  while (node.split) node = tree.nodes[(node.split.feature === 0 ? x : y) <= node.split.threshold ? node.split.left : node.split.right];
  const n = node.samples.length;
  return (node.value * n + 1) / (n + 2);
}

export default function LossLab() {
  const palette = usePalette();
  const colors = lossColors(palette);
  const [dataset, setDataset] = useState<Dataset2D>("moons");
  const [depth, setDepth] = useState(3);
  const [minLeaf, setMinLeaf] = useState(2);
  const [sel, setSel] = useState<Crit>("gini");

  const train = useMemo(() => makeClassification2D(dataset, { n: 200, noise: 0.18, seed: 4 }), [dataset]);
  const test = useMemo(() => makeClassification2D(dataset, { n: 500, noise: 0.18, seed: 21 }), [dataset]);
  const trees = useMemo(() => {
    const targets = train.map((p) => p.label);
    const samples = train.map((_, i) => i);
    return CRITERIA.map((c) => growFull(train, targets, samples, { criterion: c, maxDepth: depth, minLeaf }));
  }, [train, depth, minLeaf]);

  const yTest = test.map((p) => p.label);
  const values = trees.map((t) => {
    const p = test.map((q) => predictSmoothed(t, q.x, q.y));
    const trainAcc = train.filter((q) => (predictSmoothed(t, q.x, q.y) > 0.5 ? 1 : 0) === q.label).length / train.length;
    const testAcc = test.filter((q, i) => (p[i] > 0.5 ? 1 : 0) === q.label).length / test.length;
    return [leafCount(t), trainAcc, testAcc, logLoss(yTest, p), brier(yTest, p)];
  });
  const rows = CRITERIA.map((c, i) => ({ id: c, label: NAMES[c], color: colors[i] }));
  const selTree = trees[CRITERIA.indexOf(sel)];

  return (
    <LabFrame title="Three impurities, three trees" subtitle="The same greedy CART algorithm grown on the same data with each split criterion.">
      <div className="flex flex-col gap-6">
        <div className="grid grid-cols-[minmax(0,1fr)] gap-6 lg:grid-cols-[13rem_minmax(0,1.2fr)_minmax(0,1fr)] lg:gap-8">
          <fieldset className="grid grid-cols-2 content-start gap-x-4 gap-y-3 lg:grid-cols-1">
            <legend className="sr-only">Settings</legend>
            <Select label="Data" value={dataset} options={["moons", "circles", "xor", "spiral"] as Dataset2D[]} onChange={setDataset} format={(d) => DATASETS_2D[d]} />
            <Slider label="Max depth" value={depth} min={1} max={10} step={1} onChange={setDepth} />
            <Slider label="Min samples per leaf" value={minLeaf} min={1} max={20} step={1} onChange={setMinLeaf} />
          </fieldset>
          <div className="min-w-0">
            <PlaneView
              points={train.map((p) => ({ x: p.x, y: p.y, color: p.label === 1 ? palette.fwd : palette.bwd, r: 3 }))}
              shade={(x, y) => {
                const p = predictSmoothed(selTree, x, y);
                return mix(palette.raised, p > 0.5 ? palette.fwd : palette.bwd, Math.abs(p - 0.5) * 2 * 0.3);
              }}
              resolution={80}
              contourResolution={120}
              contours={trees.map((t, i) => ({ f: (x: number, y: number) => predictSmoothed(t, x, y), level: 0.5, color: colors[i], width: CRITERIA[i] === sel ? 3.25 : 1.4 }))}
              label={`Decision regions of the ${NAMES[sel]} tree, with every criterion's boundary`}
            />
            <div className="mt-3">
              <SeriesChips items={rows} selected={sel} onSelect={(id) => setSel(id as Crit)} />
            </div>
          </div>
          <div className="flex min-w-0 flex-col gap-3">
            <div>
              <h4 className="rail-heading">Impurity vs class-1 share p</h4>
              <FunctionPlot
                points={[]}
                extent={[-0.02, 1.02, -0.05, 1.05]}
                curves={CRITERIA.map((c, i) => ({ f: IMPURITY[c], color: colors[i], width: c === sel ? 3 : 1.5 }))}
                label="Gini, entropy (bits) and misclassification as functions of p"
              />
            </div>
            <Note>
              Misclassification is a tent made of two straight lines. A split whose children both keep the parent&rsquo;s majority class scores zero gain under it, even if
              the children are much purer. The curved criteria reward that split.
            </Note>
          </div>
        </div>
        <div>
          <LossMatrix
            rowHeader="Criterion"
            rows={rows}
            cols={[
              { id: "leaves", label: "Leaves", better: "none", fmt: (v) => v.toFixed(0) },
              { id: "tr", label: "Train acc", better: "high", fmt: pct },
              { id: "te", label: "Test acc", better: "high", fmt: pct },
              { id: "ll", label: "Test log loss", better: "low", title: "Leaf probabilities Laplace-smoothed: (n₁+1)/(n+2)" },
              { id: "br", label: "Test Brier", better: "low" },
            ]}
            values={values}
            selected={sel}
            onSelect={(id) => setSel(id as Crit)}
            caption="Each tree on its training data and on 500 held-out points"
          />
        </div>
      </div>
    </LabFrame>
  );
}
