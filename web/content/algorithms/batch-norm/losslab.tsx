"use client";

import { useMemo, useState } from "react";
import { LabFrame, LossMatrix, XYPlot, lossColors, pct } from "@/components/losslab/common";
import { Note, Select, Slider } from "@/components/viz/Controls";
import { makeClassification2D } from "@/lib/datasets/classification2d";
import { trainBnNet } from "@/lib/ml/bnnet";
import { usePalette } from "@/lib/viz/palette";

const LRS = [0.01, 0.03, 0.1, 0.3, 1, 3];
const EPOCHS = 15;

export default function LossLab() {
  const palette = usePalette();
  const colors = lossColors(palette);
  const [depth, setDepth] = useState(3);
  const [batch, setBatch] = useState(16);
  const [lr, setLr] = useState(0.3);
  const train = useMemo(() => makeClassification2D("moons", { n: 200, noise: 0.2, seed: 5 }), []);
  const test = useMemo(() => makeClassification2D("moons", { n: 300, noise: 0.2, seed: 9 }), []);
  const sweep = useMemo(
    () => LRS.map((r) => ({ plain: trainBnNet(train, test, { depth, width: 16, bn: false, lr: r, batch, epochs: EPOCHS, seed: 1 }), bn: trainBnNet(train, test, { depth, width: 16, bn: true, lr: r, batch, epochs: EPOCHS, seed: 1 }) })),
    [train, test, depth, batch],
  );
  const cur = sweep[LRS.indexOf(lr)];
  const pts = (a: number[]) => a.map((y, i) => ({ x: i + 1, y }));
  const last = (a: number[]) => (a.length ? a[a.length - 1] : NaN);

  return (
    <LabFrame title="Train-mode loss, eval-mode loss and the learning-rate range" subtitle="The same ReLU MLP (width 16) on noisy moons, with and without batch norm, trained by plain mini-batch SGD on binary cross-entropy.">
      <div className="flex flex-col gap-6">
        <div className="grid grid-cols-[minmax(0,1fr)] gap-6 lg:grid-cols-[13rem_minmax(0,1.3fr)_minmax(0,1fr)] lg:gap-8">
          <fieldset className="grid grid-cols-2 content-start gap-x-4 gap-y-3 lg:grid-cols-1">
            <legend className="sr-only">Settings</legend>
            <Slider label="Hidden layers" value={depth} min={1} max={4} step={1} onChange={setDepth} />
            <Select label="Batch size" value={batch} options={[4, 16, 64]} onChange={setBatch} />
            <Select label="Learning rate" value={lr} options={LRS} onChange={setLr} />
          </fieldset>
          <div className="min-w-0">
            <h4 className="rail-heading">Loss per epoch at η = {lr}</h4>
            <XYPlot
              series={[
                { id: "plain", data: pts(cur.plain.trainMode), color: palette.inkFaint, width: 2 },
                { id: "bntrain", data: pts(cur.bn.trainMode), color: colors[0], width: 2.5 },
                { id: "bneval", data: pts(cur.bn.evalMode), color: colors[0], dash: "5 3", width: 2 },
              ]}
              hlines={[{ y: Math.LN2 }]}
              xRange={[1, EPOCHS]}
              yRange={[0, 1]}
              height={210}
              xLabel="epoch"
              yLabel="BCE"
              label="Training loss per epoch: plain network, BN in train mode, BN in eval mode; dashed line = chance (ln 2)"
            />
            <p className="mt-1 flex flex-wrap gap-x-3 text-xs text-ink-soft">
              <span>━ no BN (grey)</span>
              <span style={{ color: colors[0] }}>━ BN, train mode</span>
              <span style={{ color: colors[0] }}>┅ BN, eval mode</span>
              <span>grey dashes: ln 2 = chance</span>
            </p>
          </div>
          <div className="flex min-w-0 flex-col gap-3">
            <h4 className="rail-heading">Reading the curves</h4>
            <Note>
              Train mode normalises with each mini-batch&rsquo;s own statistics, so its loss is noisier and, with tiny batches, higher than the eval-mode loss of the same weights. A plain network stuck on the dashed line has stopped learning (usually
              a learning rate that is too high).
            </Note>
          </div>
        </div>
        <LossMatrix
          rowHeader="Learning rate"
          rows={LRS.map((r) => ({ id: String(r), label: `η = ${r}` }))}
          cols={[
            { id: "pl", label: "No BN: loss", better: "low" },
            { id: "pa", label: "No BN: test acc", better: "high", fmt: pct },
            { id: "bt", label: "BN: train-mode loss", better: "low" },
            { id: "be", label: "BN: eval-mode loss", better: "low" },
            { id: "ba", label: "BN: test acc", better: "high", fmt: pct },
          ]}
          values={sweep.map((s) => [s.plain.diverged ? NaN : last(s.plain.evalMode), s.plain.testAcc, s.bn.diverged ? NaN : last(s.bn.trainMode), s.bn.diverged ? NaN : last(s.bn.evalMode), s.bn.testAcc])}
          selected={String(lr)}
          onSelect={(id) => setLr(Number(id))}
          caption={`Learning-rate sweep after ${EPOCHS} epochs at batch size ${batch} (– = diverged)`}
        />
      </div>
    </LabFrame>
  );
}
