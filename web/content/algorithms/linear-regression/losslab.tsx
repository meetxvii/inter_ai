"use client";

import { LabFrame } from "@/components/losslab/common";
import { RegressionLossLab, type RegFitter } from "@/components/losslab/RegressionLossLab";
import { fitLinear, regLossGrad } from "@/lib/ml/losses";

/** Fit ŷ = w·x + b under any regression loss (full-batch Adam; the losses are convex). */
const fitLine: RegFitter = (pts, loss, opts) => {
  const [w, b] = fitLinear(
    pts.map((p) => [p.x, 1]),
    (pred, i) => regLossGrad(loss, pts[i].y - pred, opts),
    { epochs: 900, lr: 0.06 },
  );
  return (x) => w * x + b;
};

export default function LossLab() {
  return (
    <LabFrame title="One line, five losses" subtitle="The same straight line fitted to the same points under each loss, then scored on every metric.">
      <RegressionLossLab losses={["mse", "mae", "huber", "logcosh", "quantile"]} initial="mse" fit={fitLine} datasets={["linear"]} modelNote="Model: ŷ = wx + b." />
    </LabFrame>
  );
}
