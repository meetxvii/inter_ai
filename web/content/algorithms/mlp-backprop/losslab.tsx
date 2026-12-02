"use client";

import { LabFrame } from "@/components/losslab/common";
import { MarginLossLab } from "@/components/losslab/MarginLossLab";

export default function LossLab() {
  return (
    <LabFrame title="Same network, different error signals" subtitle="A 2-8-8-1 tanh MLP trained for 250 epochs of full-batch Adam under each loss, from the same initial weights.">
      <MarginLossLab losses={["logistic", "brier", "squared", "hinge", "focal"]} initial="logistic" model="mlp" datasets={["moons", "xor", "circles"]} initialOutliers={0} />
    </LabFrame>
  );
}
