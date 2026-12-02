"use client";

import { LabFrame, LabTabs } from "@/components/losslab/common";
import { MarginLossLab } from "@/components/losslab/MarginLossLab";
import { RegressionLossLab, type RegFitter } from "@/components/losslab/RegressionLossLab";
import { SoftmaxLossLab } from "@/components/losslab/SoftmaxLossLab";
import { fitLinear, regLossGrad } from "@/lib/ml/losses";

/** Cubic polynomial so the curved datasets can be fitted too. */
const fitCubic: RegFitter = (pts, loss, opts) => {
  const phi = (x: number) => [x, x * x, x * x * x, 1];
  const w = fitLinear(
    pts.map((p) => phi(p.x)),
    (pred, i) => regLossGrad(loss, pts[i].y - pred, opts),
    { epochs: 1200, lr: 0.06 },
  );
  return (x) => phi(x).reduce((s, v, j) => s + v * w[j], 0);
};

export default function LossLab() {
  return (
    <LabFrame title="Every loss on the same model" subtitle="Pick a setting; each tab trains or scores one model under every loss and judges it on every metric.">
      <LabTabs
        tabs={[
          { id: "reg", label: "Regression", render: () => <RegressionLossLab losses={["mse", "mae", "huber", "logcosh", "quantile", "epsilon"]} initial="mse" fit={fitCubic} datasets={["linear", "curve", "sine"]} modelNote="Model: cubic polynomial." /> },
          {
            id: "cls",
            label: "Classification",
            render: () => <MarginLossLab losses={["logistic", "hinge", "exponential", "focal", "squared", "perceptron"]} initial="logistic" models={["linear", "poly2", "mlp"]} datasets={["blobs", "moons", "circles"]} />,
          },
          { id: "multi", label: "Multiclass", render: () => <SoftmaxLossLab classes={["cat", "dog", "fox", "owl"]} initialLogits={[2.2, 1.5, -0.5, 0.3]} /> },
        ]}
      />
    </LabFrame>
  );
}
