"use client";

import { useMemo, useState } from "react";
import { BinaryMetricsPanel } from "@/components/losslab/BinaryMetricsPanel";
import { LabFrame, LabTabs, LossMatrix, XYPlot, lossColors, pct } from "@/components/losslab/common";
import { Note, Select, Slider, Toggle } from "@/components/viz/Controls";
import { createRng } from "@/lib/engine/random";
import { DATASETS_2D, makeClassification2D, type Dataset2D, type LabeledPoint } from "@/lib/datasets/classification2d";
import { auc, brier, logLoss } from "@/lib/ml/losses";
import { growFull, predictTree, type Criterion, type Tree } from "@/lib/ml/tree";
import { usePalette } from "@/lib/viz/palette";

const MAX_B = 60;

interface Forest {
  trees: Tree[];
  inBag: Set<number>[];
}

function growForest(train: LabeledPoint[], criterion: Criterion, depth: number, randomFeature: boolean, seed: number): Forest {
  const rng = createRng(seed);
  const targets = train.map((p) => p.label);
  const n = train.length;
  const trees: Tree[] = [];
  const inBag: Set<number>[] = [];
  for (let b = 0; b < MAX_B; b++) {
    const samples = Array.from({ length: n }, () => rng.int(n));
    inBag.push(new Set(samples));
    trees.push(growFull(train, targets, samples, { criterion, maxDepth: depth, minLeaf: 1, maxFeatures: randomFeature ? 1 : 2 }, rng));
  }
  return { trees, inBag };
}

/** OOB and test error after each added tree. */
function curves(f: Forest, train: LabeledPoint[], test: LabeledPoint[]) {
  const oobSum = new Array(train.length).fill(0);
  const oobCnt = new Array(train.length).fill(0);
  const testSum = new Array(test.length).fill(0);
  const oob: { x: number; y: number }[] = [];
  const te: { x: number; y: number }[] = [];
  f.trees.forEach((t, b) => {
    train.forEach((p, i) => {
      if (!f.inBag[b].has(i)) {
        oobSum[i] += predictTree(t, p.x, p.y);
        oobCnt[i]++;
      }
    });
    test.forEach((p, i) => (testSum[i] += predictTree(t, p.x, p.y)));
    let wrong = 0;
    let scored = 0;
    train.forEach((p, i) => {
      if (oobCnt[i] > 0) {
        scored++;
        if ((oobSum[i] / oobCnt[i] > 0.5 ? 1 : 0) !== p.label) wrong++;
      }
    });
    oob.push({ x: b + 1, y: scored ? wrong / scored : NaN });
    te.push({ x: b + 1, y: test.filter((p, i) => (testSum[i] / (b + 1) > 0.5 ? 1 : 0) !== p.label).length / test.length });
  });
  return { oob, te };
}

const prob = (f: Forest, B: number, x: number, y: number) => f.trees.slice(0, B).reduce((s, t) => s + predictTree(t, x, y), 0) / B;

export default function LossLab() {
  const palette = usePalette();
  const colors = lossColors(palette);
  const [dataset, setDataset] = useState<Dataset2D>("moons");
  const [depth, setDepth] = useState(8);
  const [randomFeature, setRandomFeature] = useState(true);
  const [B, setB] = useState(30);

  const train = useMemo(() => makeClassification2D(dataset, { n: 200, noise: 0.3, seed: 17 }), [dataset]);
  const test = useMemo(() => makeClassification2D(dataset, { n: 500, noise: 0.3, seed: 29 }), [dataset]);
  const forests = useMemo(
    () => ({ gini: growForest(train, "gini", depth, randomFeature, 3), entropy: growForest(train, "entropy", depth, randomFeature, 3) }),
    [train, depth, randomFeature],
  );
  const cur = useMemo(() => ({ gini: curves(forests.gini, train, test), entropy: curves(forests.entropy, train, test) }), [forests, train, test]);
  const single = useMemo(() => growFull(train, train.map((p) => p.label), train.map((_, i) => i), { criterion: "gini", maxDepth: depth, minLeaf: 1 }), [train, depth]);

  const y = test.map((p) => p.label);
  const clip = (p: number) => Math.min(0.99, Math.max(0.01, p));
  const models = [
    { id: "tree", label: "Single tree (Gini)", p: test.map((q) => clip(predictTree(single, q.x, q.y))) },
    { id: "gini", label: `Forest, Gini, ${B} trees`, p: test.map((q) => clip(prob(forests.gini, B, q.x, q.y))) },
    { id: "entropy", label: `Forest, entropy, ${B} trees`, p: test.map((q) => clip(prob(forests.entropy, B, q.x, q.y))) },
  ];
  const err = (p: number[]) => p.filter((v, i) => (v > 0.5 ? 1 : 0) !== y[i]).length / y.length;

  const settings = (
    <div className="grid grid-cols-2 gap-x-4 gap-y-3 sm:grid-cols-4">
      <Select label="Data" value={dataset} options={["moons", "circles", "xor"] as Dataset2D[]} onChange={setDataset} format={(d) => DATASETS_2D[d]} />
      <Slider label="Max depth" value={depth} min={1} max={12} step={1} onChange={setDepth} />
      <Slider label="Trees used" value={B} min={1} max={MAX_B} step={1} onChange={setB} />
      <Toggle label="Random feature per split" checked={randomFeature} onChange={setRandomFeature} />
    </div>
  );

  return (
    <LabFrame title="Criteria, out-of-bag error and forest probabilities" subtitle="Two forests of up to 60 bootstrapped trees (Gini and entropy) and one unpruned tree, on noisy data.">
      <LabTabs
        tabs={[
          {
            id: "oob",
            label: "Criteria & OOB",
            render: () => (
              <div className="flex flex-col gap-5">
                {settings}
                <div className="grid gap-6 lg:grid-cols-2">
                  <div>
                    <h4 className="rail-heading">Error vs number of trees</h4>
                    <XYPlot
                      series={[
                        { id: "go", data: cur.gini.oob, color: colors[0], dash: "5 3" },
                        { id: "gt", data: cur.gini.te, color: colors[0], width: 2.5 },
                        { id: "eo", data: cur.entropy.oob, color: colors[1], dash: "5 3" },
                        { id: "et", data: cur.entropy.te, color: colors[1], width: 2.5 },
                      ]}
                      hlines={[{ y: err(models[0].p), color: palette.inkFaint }]}
                      points={[{ x: B, y: cur.gini.te[B - 1].y, color: colors[0] }]}
                      xRange={[1, MAX_B]}
                      yRange={[0, 0.4]}
                      height={200}
                      xLabel="trees"
                      yLabel="error rate"
                      label="OOB (dashed) and test (solid) error for the Gini and entropy forests; grey line = single tree"
                    />
                    <p className="mt-1 flex flex-wrap gap-x-3 text-xs text-ink-soft">
                      <span style={{ color: colors[0] }}>━ Gini test ┅ Gini OOB</span>
                      <span style={{ color: colors[1] }}>━ entropy test ┅ entropy OOB</span>
                      <span>grey dashes: single tree</span>
                    </p>
                  </div>
                  <div className="flex flex-col gap-3">
                    <LossMatrix
                      rowHeader="Model"
                      rows={models.map((m, i) => ({ id: m.id, label: m.label, color: i === 0 ? palette.inkFaint : colors[i - 1] }))}
                      cols={[
                        { id: "oob", label: "OOB err", better: "low", fmt: pct },
                        { id: "te", label: "Test err", better: "low", fmt: pct },
                        { id: "auc", label: "AUC", better: "high" },
                        { id: "ll", label: "Log loss", better: "low" },
                        { id: "br", label: "Brier", better: "low" },
                      ]}
                      values={models.map((m) => [
                        m.id === "tree" ? NaN : (m.id === "gini" ? cur.gini : cur.entropy).oob[B - 1].y,
                        err(m.p),
                        auc(y, m.p),
                        logLoss(y, m.p),
                        brier(y, m.p),
                      ])}
                      caption={`At ${B} trees (probabilities clipped to [0.01, 0.99])`}
                    />
                    <Note>Gini and entropy forests end up almost identical: averaging matters far more than the split criterion.</Note>
                  </div>
                </div>
              </div>
            ),
          },
          {
            id: "metrics",
            label: "Metrics",
            render: () => (
              <div className="flex flex-col gap-5">
                {settings}
                <BinaryMetricsPanel models={models} y={y} />
              </div>
            ),
          },
        ]}
      />
    </LabFrame>
  );
}
