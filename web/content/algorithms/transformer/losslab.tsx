"use client";

import { LabFrame } from "@/components/losslab/common";
import { SoftmaxLossLab } from "@/components/losslab/SoftmaxLossLab";

export default function LossLab() {
  return (
    <LabFrame title="Next-token losses" subtitle="“The cat sat on the ___”: drag the logits for five candidate tokens. Below, 500 next-token predictions over a 50-token vocabulary show perplexity and calibration.">
      <SoftmaxLossLab
        classes={["mat", "sofa", "cat", "roof", "the"]}
        initialLogits={[2.6, 2.0, -0.5, 1.2, -1.5]}
        losses={["ce", "smooth", "focal", "brier"]}
        evalClasses={50}
        topK={5}
        setLabel="corpus"
        showPerplexity
      />
    </LabFrame>
  );
}
