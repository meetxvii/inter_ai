"use client";

import { LabFrame } from "@/components/losslab/common";
import { MarginLossLab, type ExtraCol } from "@/components/losslab/MarginLossLab";

const supportVectors: ExtraCol = {
  id: "sv",
  label: "Support vectors",
  better: "none",
  fmt: (v) => v.toFixed(0),
  title: "Training points with margin y·f(x) ≤ 1: the points that shape a hinge-loss solution",
  value: (s, train) => train.filter((p) => (p.label === 1 ? 1 : -1) * s(p.x, p.y) <= 1.001).length,
};

export default function LossLab() {
  return (
    <LabFrame title="Hinge and its relatives" subtitle="The same regularised model, $\tfrac\lambda2\lVert w\rVert^2 + $ loss, trained with four margin losses.">
      <MarginLossLab
        losses={["hinge", "sqhinge", "logistic", "modhuber"]}
        initial="hinge"
        datasets={["blobs", "circles", "moons"]}
        models={["linear", "poly2", "poly3"]}
        extraCols={[supportVectors]}
      />
    </LabFrame>
  );
}
