"use client";

import { useMemo, useState, type ReactNode } from "react";
import { Note, Select, Slider } from "@/components/viz/Controls";
import { FunctionPlot } from "@/components/viz/FunctionPlot";
import { PlaneView, type PlanePoint } from "@/components/viz/PlaneView";
import {
  DATASETS_2D,
  makeClassification2D,
  type Dataset2D,
  type LabeledPoint,
} from "@/lib/datasets/classification2d";
import {
  MARGIN_LOSS_NAMES,
  auc,
  binaryMetrics,
  confusion,
  logLoss,
  marginLoss,
  sigmoid,
  type MarginLossId,
} from "@/lib/ml/losses";
import {
  classOutliers,
  fitMarginLinear,
  fitMarginMlp,
  imbalance,
  type FeatureMap,
  type Scorer,
} from "@/lib/ml/lossfit";
import { mix, usePalette } from "@/lib/viz/palette";
import {
  LossMatrix,
  SeriesChips,
  XYPlot,
  lossColors,
  pct,
  type MatrixCol,
} from "./common";

export type MarginModel = FeatureMap | "mlp";

const MODEL_NAMES: Record<MarginModel, string> = {
  linear: "Linear",
  poly2: "Quadratic features",
  poly3: "Cubic features",
  mlp: "MLP 2-8-8-1 (tanh)",
};

export interface ExtraCol extends MatrixCol {
  /** Computed from the trained scorer and the training points (±1 labels via p.label). */
  value: (score: Scorer, train: LabeledPoint[]) => number;
}

/**
 * The same classifier trained once per margin loss on identical data: decision
 * boundaries overlaid on one plane, the losses plotted against the margin, and a
 * loss × metric matrix on held-out data. Outliers and class imbalance are knobs.
 */
export function MarginLossLab({
  losses,
  initial,
  model: initialModel = "linear",
  models,
  datasets = ["blobs", "moons", "circles"],
  initialDataset = datasets[0],
  extraCols = [],
  showLambda = true,
  initialOutliers = 3,
  note,
}: {
  losses: MarginLossId[];
  initial: MarginLossId;
  model?: MarginModel;
  /** Offer a feature-map selector with these choices. */
  models?: MarginModel[];
  datasets?: Dataset2D[];
  initialDataset?: Dataset2D;
  extraCols?: ExtraCol[];
  showLambda?: boolean;
  initialOutliers?: number;
  note?: ReactNode;
}) {
  const palette = usePalette();
  const colors = lossColors(palette);
  const [dataset, setDataset] = useState<Dataset2D>(initialDataset);
  const [nOut, setNOut] = useState(initialOutliers);
  const [keep, setKeep] = useState(1);
  const [lambda, setLambda] = useState(0.001);
  const [selected, setSelected] = useState<MarginLossId>(initial);
  const [model, setModel] = useState<MarginModel>(initialModel);

  const train = useMemo(
    () => [
      ...imbalance(
        makeClassification2D(dataset, { n: 160, noise: 0.12, seed: 5 }),
        keep,
      ),
      ...classOutliers(nOut),
    ],
    [dataset, keep, nOut],
  );
  const test = useMemo(
    () =>
      imbalance(
        makeClassification2D(dataset, { n: 400, noise: 0.12, seed: 17 }),
        keep,
      ),
    [dataset, keep],
  );
  const outlierStart = train.length - nOut;

  const fits = useMemo(
    () =>
      losses.map((l) =>
        model === "mlp"
          ? fitMarginMlp(train, l, { l2: lambda })
          : { ...fitMarginLinear(train, l, model, { l2: lambda }), curve: null },
      ),
    [losses, model, train, lambda],
  );
  const scorers = fits.map((f) => f.score);

  const yTest = test.map((p) => p.label);
  const values = scorers.map((s) => {
    const raw = test.map((p) => s(p.x, p.y));
    const prob = raw.map(sigmoid);
    const m = binaryMetrics(confusion(yTest, prob, 0.5));
    return [
      m.accuracy,
      m.balancedAccuracy,
      m.f1,
      auc(yTest, raw),
      logLoss(yTest, prob),
      ...extraCols.map((c) => c.value(s, train)),
    ];
  });

  const rows = losses.map((l, i) => ({
    id: l,
    label: MARGIN_LOSS_NAMES[l],
    color: colors[i],
  }));
  const sel = Math.max(0, losses.indexOf(selected));
  const selScore = scorers[sel];

  const points: PlanePoint[] = train.map((p, i) => ({
    x: p.x,
    y: p.y,
    color: p.label === 1 ? palette.fwd : palette.bwd,
    ring: i >= outlierStart,
  }));

  return (
    <div className="flex flex-col gap-6">
      <div className="grid grid-cols-[minmax(0,1fr)] gap-6 lg:grid-cols-[13rem_minmax(0,1.2fr)_minmax(0,1fr)] lg:gap-8">
        <fieldset className="grid grid-cols-2 content-start gap-x-4 gap-y-3 lg:grid-cols-1">
          <legend className="sr-only">Settings</legend>
          <Select
            label="Data"
            value={dataset}
            options={datasets}
            onChange={setDataset}
            format={(d) => DATASETS_2D[d]}
          />
          {models && models.length > 1 && (
            <Select label="Model" value={model} options={models} onChange={setModel} format={(m) => MODEL_NAMES[m]} />
          )}
          <Slider
            label="Planted outliers"
            value={nOut}
            min={0}
            max={6}
            step={1}
            onChange={setNOut}
          />
          <Slider
            label="Blue class kept"
            value={keep}
            min={0.1}
            max={1}
            step={0.05}
            onChange={setKeep}
            format={(v) => `${Math.round(v * 100)}%`}
          />
          {showLambda && (
            <Slider
              label="L2 strength λ ="
              value={lambda}
              min={0}
              max={0.05}
              step={0.001}
              onChange={setLambda}
              format={(v) => v.toFixed(3)}
            />
          )}
        </fieldset>

        <div className="min-w-0">
          <PlaneView
            points={points}
            shade={(x, y) => {
              const p = sigmoid(selScore(x, y));
              return mix(
                palette.raised,
                p > 0.5 ? palette.fwd : palette.bwd,
                Math.min(1, Math.abs(p - 0.5) * 2) * 0.28,
              );
            }}
            resolution={50}
            contourResolution={80}
            contours={losses.map((l, i) => ({
              f: scorers[i],
              level: 0,
              color: colors[i],
              width: l === selected ? 3.25 : 1.4,
            }))}
            label={`Decision boundaries for each loss; ${MARGIN_LOSS_NAMES[selected]} highlighted with its scores shaded`}
          />
          <div className="mt-3">
            <SeriesChips
              items={rows}
              selected={selected}
              onSelect={(id) => setSelected(id as MarginLossId)}
            />
          </div>
          <div className="mt-2">
            <Note>
              Lines are each loss&rsquo;s decision boundary (score = 0); shading
              is the highlighted model&rsquo;s confidence. Ringed points are the
              planted outliers: blue points deep in orange territory. {note}
            </Note>
          </div>
        </div>

        <div className="flex min-w-0 flex-col gap-5">
          <div>
            <h4 className="rail-heading">Penalty vs margin y·f(x)</h4>
            <FunctionPlot
              points={[]}
              extent={[-3, 3, -0.3, 4]}
              curves={losses.map((l, i) => ({
                f: (m: number) => marginLoss(l, m),
                color: colors[i],
                width: l === selected ? 3 : 1.5,
              }))}
              label="Each loss as a function of the margin (negative = misclassified)"
            />
            <p className="mt-1 text-xs text-ink-faint">
              Left of 0 = misclassified. A loss that keeps rising steeply there
              lets one bad point dominate.
            </p>
          </div>
          {model === "mlp" && (
            <div>
              <h4 className="rail-heading">Training accuracy per epoch</h4>
              <XYPlot
                series={fits.map((f, i) => ({ id: losses[i], data: (f.curve ?? []).map((a, e) => ({ x: e, y: a })), color: colors[i], width: losses[i] === selected ? 2.75 : 1.4 }))}
                xRange={[0, fits[0].curve?.length ?? 1]}
                yRange={[0.4, 1]}
                height={130}
                xLabel="epoch"
                yLabel="accuracy"
                label="Training accuracy per epoch for each loss"
              />
            </div>
          )}
        </div>
      </div>
      <div>
        <LossMatrix
          rows={rows}
          cols={[
            { id: "acc", label: "Acc", better: "high", fmt: pct },
            {
              id: "bacc",
              label: "Bal. acc",
              better: "high",
              fmt: pct,
              title: "Mean of recall on each class",
            },
            {
              id: "f1",
              label: "F1",
              better: "high",
              title: "F1 for the blue class",
            },
            {
              id: "auc",
              label: "AUC",
              better: "high",
              title: "ROC AUC of the raw score",
            },
            {
              id: "ll",
              label: "Log loss",
              better: "low",
              title:
                "Cross-entropy of σ(score): only meaningful if the loss is calibrated",
            },
            ...extraCols,
          ]}
          values={values}
          selected={selected}
          onSelect={(id) => setSelected(id as MarginLossId)}
          caption="Held-out data (no planted outliers)"
        />
      </div>
    </div>
  );
}
