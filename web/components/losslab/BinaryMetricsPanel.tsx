"use client";

import { useState } from "react";
import { Slider } from "@/components/viz/Controls";
import {
  auc,
  averagePrecision,
  binaryMetrics,
  brier,
  calibrationBins,
  confusion,
  ece,
  logLoss,
  prCurve,
  rocCurve,
} from "@/lib/ml/losses";
import { usePalette } from "@/lib/viz/palette";
import { LossMatrix, SeriesChips, XYPlot, f3, lossColors, pct } from "./common";

export interface ScoredModel {
  id: string;
  label: string;
  /** Predicted P(class 1) on the evaluation set. */
  p: number[];
}

/**
 * Threshold-dependent and threshold-free metrics for one or more probabilistic binary
 * classifiers on the same labels: confusion matrix at a movable threshold, ROC, PR and
 * reliability curves, and a model × metric matrix.
 */
export function BinaryMetricsPanel({
  models,
  y,
  rowHeader = "Model",
}: {
  models: ScoredModel[];
  y: number[];
  rowHeader?: string;
}) {
  const palette = usePalette();
  const colors = lossColors(palette);
  const [threshold, setThreshold] = useState(0.5);
  const [selected, setSelected] = useState(models[0]?.id ?? "");
  const sel = models.find((m) => m.id === selected) ?? models[0];
  const c = confusion(y, sel.p, threshold);
  const m = binaryMetrics(c);
  const rows = models.map((mo, i) => ({
    id: mo.id,
    label: mo.label,
    color: colors[i],
  }));
  const values = models.map((mo) => {
    const bm = binaryMetrics(confusion(y, mo.p, threshold));
    return [
      bm.accuracy,
      bm.precision,
      bm.recall,
      bm.f1,
      auc(y, mo.p),
      averagePrecision(y, mo.p),
      logLoss(y, mo.p),
      brier(y, mo.p),
      ece(y, mo.p),
    ];
  });
  const roc = (p: number[]) => rocCurve(y, p);
  const selC = binaryMetrics(c);
  const prevalence = y.filter((v) => v === 1).length / y.length;

  return (
    <div className="flex flex-col gap-5">
      <div className="grid gap-5 md:grid-cols-[minmax(0,15rem)_minmax(0,1fr)]">
        <div className="flex flex-col gap-3">
          <Slider
            label="Decision threshold t ="
            value={threshold}
            min={0.02}
            max={0.98}
            step={0.02}
            onChange={setThreshold}
            format={(v) => v.toFixed(2)}
          />
          <SeriesChips
            items={rows}
            selected={sel.id}
            onSelect={setSelected}
            label="Model shown in the confusion matrix"
          />
          <table
            className="loss-matrix mt-1"
            aria-label={`Confusion matrix for ${sel.label} at threshold ${threshold.toFixed(2)}`}
          >
            <thead>
              <tr>
                <th scope="col">Actual ↓ / Pred →</th>
                <th scope="col">Blue (1)</th>
                <th scope="col">Orange (0)</th>
              </tr>
            </thead>
            <tbody>
              <tr>
                <td>Blue (1)</td>
                <td className="num">TP {c.tp}</td>
                <td className="num">FN {c.fn}</td>
              </tr>
              <tr>
                <td>Orange (0)</td>
                <td className="num">FP {c.fp}</td>
                <td className="num">TN {c.tn}</td>
              </tr>
            </tbody>
          </table>
          <p className="text-xs leading-snug text-ink-soft">
            Precision {pct(m.precision)} · recall {pct(m.recall)} · specificity{" "}
            {pct(m.specificity)} · MCC {f3(selC.mcc)}. Base rate of blue:{" "}
            {pct(prevalence)}.
          </p>
        </div>
        <div className="grid gap-4 sm:grid-cols-3">
          <div>
            <h4 className="rail-heading">ROC</h4>
            <XYPlot
              series={models.map((mo, i) => ({
                id: mo.id,
                data: roc(mo.p),
                color: colors[i],
                width: mo.id === sel.id ? 2.75 : 1.4,
              }))}
              points={[
                { x: 1 - m.specificity, y: m.recall, color: palette.ink },
              ]}
              xRange={[0, 1]}
              yRange={[0, 1]}
              diagonal
              xLabel="false-positive rate"
              yLabel="recall"
              label="ROC curves; dot = current threshold"
            />
          </div>
          <div>
            <h4 className="rail-heading">Precision–recall</h4>
            <XYPlot
              series={models.map((mo, i) => ({
                id: mo.id,
                data: prCurve(y, mo.p),
                color: colors[i],
                width: mo.id === sel.id ? 2.75 : 1.4,
              }))}
              points={[{ x: m.recall, y: m.precision, color: palette.ink }]}
              hlines={[{ y: prevalence }]}
              xRange={[0, 1]}
              yRange={[0, 1]}
              xLabel="recall"
              yLabel="precision"
              label="Precision-recall curves; dashed = base rate"
            />
          </div>
          <div>
            <h4 className="rail-heading">Calibration</h4>
            <XYPlot
              series={models.map((mo, i) => ({
                id: mo.id,
                data: calibrationBins(y, mo.p, 8).map((b) => ({
                  x: b.conf,
                  y: b.freq,
                })),
                color: colors[i],
                width: mo.id === sel.id ? 2.75 : 1.4,
              }))}
              xRange={[0, 1]}
              yRange={[0, 1]}
              diagonal
              xLabel="predicted p"
              yLabel="observed rate"
              label="Reliability diagram: on the diagonal = calibrated"
            />
          </div>
        </div>
      </div>
      <LossMatrix
        rows={rows}
        rowHeader={rowHeader}
        cols={[
          { id: "acc", label: "Acc@t", better: "high", fmt: pct },
          { id: "prec", label: "Prec@t", better: "high", fmt: pct },
          { id: "rec", label: "Recall@t", better: "high", fmt: pct },
          { id: "f1", label: "F1@t", better: "high" },
          { id: "auc", label: "ROC AUC", better: "high" },
          { id: "ap", label: "Avg prec", better: "high" },
          { id: "ll", label: "Log loss", better: "low" },
          { id: "brier", label: "Brier", better: "low" },
          {
            id: "ece",
            label: "ECE",
            better: "low",
            title: "Expected calibration error",
          },
        ]}
        values={values}
        selected={sel.id}
        onSelect={setSelected}
        caption="Threshold metrics (@t) move with the slider; AUC, AP, log loss, Brier and ECE don't"
      />
    </div>
  );
}
