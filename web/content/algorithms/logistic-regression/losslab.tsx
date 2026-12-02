"use client";

import { useMemo, useState } from "react";
import { BinaryMetricsPanel } from "@/components/losslab/BinaryMetricsPanel";
import { LabFrame, LabTabs } from "@/components/losslab/common";
import { MarginLossLab } from "@/components/losslab/MarginLossLab";
import { Note, Slider } from "@/components/viz/Controls";
import { makeClassification2D } from "@/lib/datasets/classification2d";
import { sigmoid } from "@/lib/ml/losses";
import { fitMarginLinear, imbalance } from "@/lib/ml/lossfit";

function MetricsView() {
  const [keep, setKeep] = useState(0.35);
  const train = useMemo(() => imbalance(makeClassification2D("blobs", { n: 240, noise: 0.45, seed: 5 }), keep), [keep]);
  const test = useMemo(() => imbalance(makeClassification2D("blobs", { n: 600, noise: 0.45, seed: 17 }), keep), [keep]);
  const models = useMemo(() => {
    const ratio = train.filter((p) => p.label === 0).length / Math.max(1, train.filter((p) => p.label === 1).length);
    const specs = [
      { id: "logistic", label: "Log loss", fit: fitMarginLinear(train, "logistic", "linear") },
      { id: "weighted", label: "Weighted log loss", fit: fitMarginLinear(train, "logistic", "linear", { posWeight: ratio }) },
      { id: "hinge", label: "Hinge", fit: fitMarginLinear(train, "hinge", "linear") },
      { id: "focal", label: "Focal γ=2", fit: fitMarginLinear(train, "focal", "linear") },
    ];
    return specs.map((s) => ({ id: s.id, label: s.label, p: test.map((q) => sigmoid(s.fit.score(q.x, q.y))) }));
  }, [train, test]);
  return (
    <div className="flex flex-col gap-4">
      <div className="max-w-xs">
        <Slider label="Blue class kept" value={keep} min={0.1} max={1} step={0.05} onChange={setKeep} format={(v) => `${Math.round(v * 100)}%`} />
      </div>
      <BinaryMetricsPanel models={models} y={test.map((p) => p.label)} rowHeader="Trained with" />
      <Note>
        Heavily overlapping blobs, so no line is perfect. Probabilities are σ(score) for every model: only log loss is trained to make them honest, so compare the calibration curves and the log loss and ECE columns.
      </Note>
    </div>
  );
}

export default function LossLab() {
  return (
    <LabFrame title="Same linear model, different losses" subtitle="Train $w^\top x + b$ under each loss, then judge the results with label, ranking and probability metrics.">
      <LabTabs
        tabs={[
          { id: "losses", label: "Losses", render: () => <MarginLossLab losses={["logistic", "hinge", "exponential", "brier", "focal", "squared"]} initial="logistic" /> },
          { id: "metrics", label: "Metrics & threshold", render: () => <MetricsView /> },
        ]}
      />
    </LabFrame>
  );
}
