"use client";

import { useCallback, useState } from "react";
import { LabFrame } from "@/components/losslab/common";
import { RegressionLossLab, type RegFitter } from "@/components/losslab/RegressionLossLab";
import { Slider } from "@/components/viz/Controls";
import { boostRegression } from "@/lib/ml/boost";

export default function LossLab() {
  const [rounds, setRounds] = useState(120);
  const [depth, setDepth] = useState(2);
  // a new fitter identity per setting retrains every ensemble
  const fit = useCallback<RegFitter>((pts, loss, opts) => boostRegression(pts, loss, opts, { rounds, lr: 0.15, depth }), [rounds, depth]);
  return (
    <LabFrame title="One booster, five losses" subtitle="Gradient-boosted regression trees (learning rate 0.15) where only the loss, and so the pseudo-residuals and leaf values, changes.">
      <RegressionLossLab
        losses={["mse", "mae", "huber", "logcosh", "quantile"]}
        initial="mse"
        fit={fit}
        datasets={["sine", "curve", "linear"]}
        modelNote={`Model: ${rounds} trees of depth ${depth}.`}
        extraSettings={
          <>
            <Slider label="Trees" value={rounds} min={10} max={300} step={10} onChange={setRounds} />
            <Slider label="Tree depth" value={depth} min={1} max={4} step={1} onChange={setDepth} />
          </>
        }
      />
    </LabFrame>
  );
}
