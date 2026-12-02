"use client";

import { LabFrame } from "@/components/losslab/common";
import { SoftmaxLossLab } from "@/components/losslab/SoftmaxLossLab";

export default function LossLab() {
  return (
    <LabFrame title="Losses on a CNN's softmax head" subtitle="Five image classes. Drag the logits a network might output for one image and compare every loss and its gradient; below, a whole test set shows what temperature does to the metrics.">
      <SoftmaxLossLab classes={["cat", "dog", "fox", "car", "ship"]} initialLogits={[1.8, 2.4, 0.6, -1, -0.5]} setLabel="test set" topK={2} />
    </LabFrame>
  );
}
