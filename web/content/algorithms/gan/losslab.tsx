"use client";

import { useMemo, useState } from "react";
import { LabFrame, LossMatrix, SeriesChips, XYPlot, lossColors } from "@/components/losslab/common";
import { Note, Slider } from "@/components/viz/Controls";
import { FunctionPlot } from "@/components/viz/FunctionPlot";
import { GAN_LOSS_NAMES, trainGan, type GanLoss } from "@/lib/ml/gan1d";
import { usePalette } from "@/lib/viz/palette";

const LOSSES = Object.keys(GAN_LOSS_NAMES) as GanLoss[];
const STEPS = 600;

export default function LossLab() {
  const palette = usePalette();
  const colors = lossColors(palette);
  const [lrD, setLrD] = useState(0.05);
  const [lrG, setLrG] = useState(0.05);
  const [sel, setSel] = useState<GanLoss>("minimax");
  const runs = useMemo(() => LOSSES.map((l) => trainGan(l, { steps: STEPS, lrD, lrG })), [lrD, lrG]);
  const rows = LOSSES.map((l, i) => ({ id: l, label: GAN_LOSS_NAMES[l], color: colors[i] }));
  const fin = (a: number[]) => (a.every(Number.isFinite) ? a[a.length - 1] : NaN);

  return (
    <LabFrame title="One GAN, five adversarial losses" subtitle="Generator G(z) = μ + σz starts at N(−2, 1.5²); the data are N(2, 0.5²). The discriminator scores x with a quadratic logit. Both are trained by plain SGD, one step each per iteration.">
      <div className="flex flex-col gap-6">
        <div className="grid grid-cols-[minmax(0,1fr)] gap-6 lg:grid-cols-[13rem_minmax(0,1.2fr)_minmax(0,1fr)] lg:gap-8">
          <fieldset className="grid grid-cols-2 content-start gap-x-4 gap-y-3 lg:grid-cols-1">
            <legend className="sr-only">Settings</legend>
            <Slider label="Discriminator lr =" value={lrD} min={0.01} max={0.12} step={0.01} onChange={setLrD} format={(v) => v.toFixed(2)} />
            <Slider label="Generator lr =" value={lrG} min={0.01} max={0.12} step={0.01} onChange={setLrG} format={(v) => v.toFixed(2)} />
            <div className="col-span-2 lg:col-span-1">
              <SeriesChips items={rows} selected={sel} onSelect={(id) => setSel(id as GanLoss)} />
            </div>
          </fieldset>
          <div className="min-w-0">
            <h4 className="rail-heading">Distance to the data distribution (log scale)</h4>
            <XYPlot
              series={runs.map((r, i) => ({ id: LOSSES[i], data: r.fd.map((v, t) => ({ x: t, y: Math.log10(Math.max(v, 1e-4)) })), color: colors[i], width: LOSSES[i] === sel ? 2.75 : 1.3 }))}
              xRange={[0, STEPS]}
              yRange={[-3, 1.5]}
              height={210}
              xLabel="iteration"
              yLabel="log₁₀ Fréchet distance"
              label="Fréchet distance between generated and real Gaussians per iteration, for each loss"
            />
            <Note>Fréchet distance between two Gaussians: (μ − μ*)² + (σ − σ*)², the 1-D version of FID. Lines that stop early diverged.</Note>
          </div>
          <div className="flex min-w-0 flex-col gap-3">
            <h4 className="rail-heading">Generator gradient vs how fake the fakes look</h4>
            <FunctionPlot
              points={[]}
              extent={[0, 1, -0.05, 1.1]}
              curves={[
                { f: (d: number) => d, color: colors[0], width: sel === "minimax" ? 3 : 1.75 },
                { f: (d: number) => 1 - d, color: colors[1], width: sel === "nonsat" ? 3 : 1.75 },
              ]}
              label="Magnitude of the generator's gradient at the logit, against D(G(z)), for the minimax and non-saturating losses"
            />
            <Note>
              x-axis: D(G(z)), the discriminator&rsquo;s belief that a fake is real. Early on it is near 0. The minimax loss log(1 − D) then gives a gradient of only D (teal line, near 0); the non-saturating −log D gives 1 − D (purple line, near 1). Same
              fixed point, very different start.
            </Note>
          </div>
        </div>
        <LossMatrix
          rows={rows}
          cols={[
            { id: "g0", label: "|∇G| at start", better: "none", fmt: (v) => v.toExponential(1) },
            { id: "fd100", label: "FD @ 100", better: "low" },
            { id: "fd", label: `FD @ ${STEPS}`, better: "low" },
            { id: "mu", label: "Final μ (target 2)", better: "none", fmt: (v) => (Number.isFinite(v) ? v.toFixed(2) : "diverged") },
            { id: "sd", label: "Final σ (target 0.5)", better: "none", fmt: (v) => (Number.isFinite(v) ? v.toFixed(2) : "diverged") },
          ]}
          values={runs.map((r) => [r.gGrad[0], Number.isFinite(r.fd[99]) ? r.fd[99] : NaN, fin(r.fd), fin(r.mu), fin(r.sigma)])}
          selected={sel}
          onSelect={(id) => setSel(id as GanLoss)}
          caption="σ shrinking toward its floor (0.05) is the 1-D version of mode collapse: the generator piles all samples where the discriminator is most fooled"
        />
      </div>
    </LabFrame>
  );
}
