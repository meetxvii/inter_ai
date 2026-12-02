"use client";

import { LabFrame } from "@/components/losslab/common";
import { MarginLossLab, type ExtraCol } from "@/components/losslab/MarginLossLab";

/** For a linear score, ‖w‖ is the gradient of f; recover it from three evaluations. */
const minMargin: ExtraCol = {
  id: "margin",
  label: "Min margin",
  better: "high",
  title: "Geometric margin on the training data: distance from the line to the closest point (negative = a point is misclassified)",
  value: (s, train) => {
    const b = s(0, 0);
    const norm = Math.hypot(s(1, 0) - b, s(0, 1) - b) || 1;
    return Math.min(...train.map((p) => ((p.label === 1 ? 1 : -1) * s(p.x, p.y)) / norm));
  },
};

const mistakes: ExtraCol = {
  id: "mistakes",
  label: "Train errors",
  better: "low",
  fmt: (v) => v.toFixed(0),
  value: (s, train) => train.filter((p) => (p.label === 1 ? 1 : -1) * s(p.x, p.y) <= 0).length,
};

export default function LossLab() {
  return (
    <LabFrame title="One neuron, four learning rules" subtitle="A single linear unit trained under the perceptron criterion, Adaline's squared error, hinge and log loss.">
      <MarginLossLab losses={["perceptron", "squared", "hinge", "logistic"]} initial="perceptron" datasets={["blobs", "moons"]} initialOutliers={0} showLambda={false} extraCols={[minMargin, mistakes]} />
    </LabFrame>
  );
}
