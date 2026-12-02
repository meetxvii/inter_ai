"use client";

import { LabFrame } from "@/components/losslab/common";
import { SoftmaxLossLab } from "@/components/losslab/SoftmaxLossLab";

export default function LossLab() {
  return (
    <LabFrame title="The classification head of a deep ResNet" subtitle="One image's logits over five classes, then a 20-class synthetic test set to compare top-1, top-5, NLL and calibration.">
      <SoftmaxLossLab classes={["husky", "wolf", "malamute", "fox", "cat"]} initialLogits={[3.2, 2.9, 2.5, 0.2, -1]} losses={["ce", "smooth", "focal", "hinge"]} evalClasses={20} topK={5} setLabel="test set" />
    </LabFrame>
  );
}
