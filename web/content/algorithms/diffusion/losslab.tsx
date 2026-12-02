"use client";

import { useState } from "react";
import { LabFrame, LossMatrix, SeriesChips, XYPlot, lossColors } from "@/components/losslab/common";
import { Note, Select, Slider } from "@/components/viz/Controls";
import { usePalette } from "@/lib/viz/palette";

const T = 1000;
type Schedule = "linear" | "cosine";
const PARAMS = ["eps", "x0", "v", "minsnr"] as const;
type Param = (typeof PARAMS)[number];
const NAMES: Record<Param, string> = { eps: "ε-prediction (DDPM “simple”)", x0: "x₀-prediction", v: "v-prediction", minsnr: "Min-SNR-γ (γ = 5)" };

/** ᾱ_t for the DDPM linear β schedule (1e-4 → 0.02) or the cosine schedule (Nichol & Dhariwal). */
export function alphaBar(s: Schedule): number[] {
  if (s === "linear") {
    const out: number[] = [];
    let a = 1;
    for (let t = 0; t < T; t++) {
      a *= 1 - (1e-4 + ((0.02 - 1e-4) * t) / (T - 1));
      out.push(a);
    }
    return out;
  }
  const f = (t: number) => Math.cos(((t / T + 0.008) / 1.008) * (Math.PI / 2)) ** 2;
  return Array.from({ length: T }, (_, t) => Math.max(1e-5, f(t + 1) / f(0)));
}

/** Weight each parameterisation's MSE puts on x₀-space error at a given SNR: L = w(t)·‖x₀ − x̂₀‖². */
export function weightX0(p: Param, snr: number): number {
  switch (p) {
    case "eps":
      return snr; // ‖ε − ε̂‖² = SNR · ‖x₀ − x̂₀‖²
    case "x0":
      return 1;
    case "v":
      return 1 + snr; // ‖v − v̂‖² = (1 + SNR) · ‖x₀ − x̂₀‖²
    case "minsnr":
      return Math.min(snr, 5);
  }
}

/** x₀ error caused by a unit error in the network's raw output, at ᾱ. */
export function x0ErrorPerUnit(p: Param, ab: number): number {
  switch (p) {
    case "eps":
    case "minsnr":
      return Math.sqrt((1 - ab) / ab);
    case "x0":
      return 1;
    case "v":
      return Math.sqrt(1 - ab);
  }
}

export default function LossLab() {
  const palette = usePalette();
  const colors = lossColors(palette);
  const [schedule, setSchedule] = useState<Schedule>("cosine");
  const [t, setT] = useState(900);
  const [sel, setSel] = useState<Param>("eps");
  const ab = alphaBar(schedule);
  const snr = ab.map((a) => a / (1 - a));
  const lg = (v: number) => Math.log10(Math.max(v, 1e-6));
  const rows = PARAMS.map((p, i) => ({ id: p, label: NAMES[p], color: colors[i] }));
  const cur = ab[t - 1];
  const curSnr = snr[t - 1];

  return (
    <LabFrame title="One MSE, different weightings over time" subtitle="Predicting ε, x₀ or v and taking the MSE are the same objective with different per-timestep weights. All curves are exact for the chosen noise schedule.">
      <div className="flex flex-col gap-6">
        <div className="grid grid-cols-[minmax(0,1fr)] gap-6 lg:grid-cols-[13rem_minmax(0,1fr)_minmax(0,1fr)] lg:gap-8">
          <fieldset className="grid grid-cols-2 content-start gap-x-4 gap-y-3 lg:grid-cols-1">
            <legend className="sr-only">Settings</legend>
            <Select label="Noise schedule" value={schedule} options={["cosine", "linear"] as Schedule[]} onChange={setSchedule} format={(s) => (s === "cosine" ? "Cosine" : "Linear β (DDPM)")} />
            <Slider label="Timestep t =" value={t} min={1} max={T} step={1} onChange={setT} />
            <div className="col-span-2 lg:col-span-1">
              <SeriesChips items={rows} selected={sel} onSelect={(id) => setSel(id as Param)} />
            </div>
          </fieldset>
          <div className="min-w-0">
            <h4 className="rail-heading">Weight on x₀ error, log₁₀ w(t)</h4>
            <XYPlot
              series={PARAMS.map((p, i) => ({ id: p, data: snr.map((s, k) => ({ x: k + 1, y: lg(weightX0(p, s)) })), color: colors[i], width: p === sel ? 2.75 : 1.3 }))}
              points={[{ x: t, y: lg(weightX0(sel, curSnr)), color: colors[PARAMS.indexOf(sel)] }]}
              xRange={[1, T]}
              yRange={[-4, 5]}
              height={210}
              xLabel="timestep t (noisier →)"
              label="Per-timestep weight each parameterisation puts on x0 error"
            />
            <Note>ε-prediction&rsquo;s weight equals the SNR: huge at small t (nearly clean inputs), tiny at large t. Min-SNR caps it; v-prediction never drops below 1.</Note>
          </div>
          <div className="min-w-0">
            <h4 className="rail-heading">x₀ error per unit of network error, log₁₀</h4>
            <XYPlot
              series={PARAMS.filter((p) => p !== "minsnr").map((p) => ({ id: p, data: ab.map((a, k) => ({ x: k + 1, y: lg(x0ErrorPerUnit(p, a)) })), color: colors[PARAMS.indexOf(p)], width: p === sel ? 2.75 : 1.3 }))}
              points={[{ x: t, y: lg(x0ErrorPerUnit(sel, cur)), color: colors[PARAMS.indexOf(sel)] }]}
              xRange={[1, T]}
              yRange={[-2, 3]}
              height={210}
              xLabel="timestep t"
              label="How much a unit error in the network output changes the implied x0, per timestep"
            />
            <Note>Near pure noise, a small ε error becomes a large x₀ error (the curve explodes), which is one reason v-prediction is used for few-step sampling and distillation.</Note>
          </div>
        </div>
        <LossMatrix
          rowHeader="Parameterisation"
          rows={rows}
          cols={[
            { id: "w", label: "Weight w(t) on x₀ MSE", better: "none", fmt: (v) => v.toExponential(2) },
            { id: "amp", label: "x₀ error per unit output error", better: "low", fmt: (v) => v.toExponential(2) },
          ]}
          values={PARAMS.map((p) => [weightX0(p, curSnr), x0ErrorPerUnit(p, cur)])}
          selected={sel}
          onSelect={(id) => setSel(id as Param)}
          caption={`At t = ${t}: ᾱ = ${cur.toExponential(2)}, SNR = ${curSnr.toExponential(2)}`}
        />
      </div>
    </LabFrame>
  );
}
