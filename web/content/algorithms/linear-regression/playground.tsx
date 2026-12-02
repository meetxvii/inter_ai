"use client";

import { useCallback, useMemo, useState } from "react";
import { Note, PlaygroundFrame, PlaygroundLayout, Select, Slider, Stat, Stats } from "@/components/viz/Controls";
import { FunctionPlot } from "@/components/viz/FunctionPlot";
import { PlaneView } from "@/components/viz/PlaneView";
import { PlayerControls } from "@/components/viz/PlayerControls";
import { SeriesChart } from "@/components/viz/SeriesChart";
import { DATASETS_1D, type Dataset1D } from "@/lib/datasets/regression1d";
import { trailToArray } from "@/lib/engine/trail";
import { useStepper } from "@/lib/engine/useStepper";
import { mix, usePalette } from "@/lib/viz/palette";
import { DEFAULTS, type Features, type Loss, type Params, algo, lossAndGrad, predict } from "./algo";

const SURFACE: [number, number, number, number] = [-1.5, 2, -1.2, 1.2]; // w on x-axis, b on y-axis

export default function Playground() {
  const [params, setParams] = useState<Params>(DEFAULTS);
  const set = <K extends keyof Params>(key: K) => (value: Params[K]) => setParams((p) => ({ ...p, [key]: value }));
  const run = useStepper(algo, params, { initialSpeed: 15 });
  const s = run.state;
  const palette = usePalette();
  const trail = useMemo(() => trailToArray(s.trail), [s.trail]);
  const diverged = !Number.isFinite(s.loss) || s.loss > 1e6;

  // Loss surface over (w, b) for the straight-line model.
  const surfaceLoss = useCallback((w: number, b: number) => lossAndGrad([b, w], s.data, "line", params.loss).loss, [s.data, params.loss]);
  const maxLoss = useMemo(() => surfaceLoss(SURFACE[0], SURFACE[2]), [surfaceLoss]);
  const shade = useCallback(
    (w: number, b: number) => mix(palette.raised, palette.inkFaint, Math.min(1, Math.sqrt(surfaceLoss(w, b) / maxLoss)) * 0.55),
    [surfaceLoss, maxLoss, palette],
  );
  const contours = useMemo(
    () => [0.02, 0.08, 0.2, 0.45, 0.9].map((level) => ({ f: surfaceLoss, level: level * maxLoss, color: palette.inkFaint, width: 1 })),
    [surfaceLoss, maxLoss, palette],
  );
  const path = trail.map((t) => `${t.w},${t.b}`).join(" ");
  const closedPoint = s.params.features === "line" && params.loss === "mse" ? s.closed : null;

  return (
    <PlaygroundFrame>
      <PlaygroundLayout
        settings={
          <>
            <Select label="Dataset" value={params.dataset} options={Object.keys(DATASETS_1D).filter((d) => d !== "sine") as Dataset1D[]} onChange={set("dataset")} format={(d) => DATASETS_1D[d]} />
            <Slider label="Noise" value={params.noise} min={0} max={0.5} step={0.05} onChange={set("noise")} format={(v) => v.toFixed(2)} />
            <Select label="Features" value={params.features} options={["line", "quadratic"] as Features[]} onChange={set("features")} format={(f) => (f === "line" ? "Line: b + w·x" : "Quadratic: + c·x²")} />
            <Select label="Loss" value={params.loss} options={["mse", "huber"] as Loss[]} onChange={set("loss")} format={(l) => (l === "mse" ? "Squared error (MSE)" : "Huber")} />
            <Select label="Learning rate" value={params.lr} options={[0.01, 0.05, 0.1, 0.3, 0.6, 1, 1.2]} onChange={set("lr")} />
            <p className="col-span-2 text-xs leading-snug text-ink-faint lg:col-span-1">Changing a setting restarts the fit.</p>
          </>
        }
        main={
          <>
            <FunctionPlot
              points={s.data}
              residualsTo={(x) => predict(s.theta, x)}
              curves={[
                ...(params.loss === "mse" ? [{ f: (x: number) => predict(s.closed, x), color: "var(--ink-faint)", width: 1.75, dash: "6 5" }] : []),
                { f: (x: number) => predict(s.theta, x), color: "var(--fwd)" },
              ]}
              label={`Fit after ${s.step} steps, loss ${s.loss.toFixed(3)}`}
            />
            <Note>
              <span className="font-semibold text-fwd">Blue</span> is the current fit, <span className="font-semibold text-bwd">orange</span> lines are residuals
              {params.loss === "mse" ? ", dashed is the closed-form least-squares answer." : "."}
            </Note>
          </>
        }
        side={
          <>
            {params.features === "line" ? (
              <div>
                <PlaneView
                  extent={SURFACE}
                  aspect={0.6}
                  shade={shade}
                  contours={contours}
                  resolution={50}
                  contourResolution={70}
                  points={[
                    ...(closedPoint ? [{ x: closedPoint[1], y: closedPoint[0], color: palette.ink, hollow: true, r: 5 }] : []),
                    { x: s.theta[1], y: s.theta[0], color: palette.fwd, r: 4.5 },
                  ]}
                  overlay={<polyline points={path} fill="none" stroke="var(--fwd)" strokeWidth={1.5} vectorEffect="non-scaling-stroke" />}
                  label="Loss surface over slope w (horizontal) and intercept b (vertical) with the descent path"
                />
                <Note>Loss bowl: slope w across, intercept b up. The blue path is gradient descent{closedPoint ? "; the ring is the exact minimum" : ""}.</Note>
              </div>
            ) : (
              <Note>The loss bowl is shown for the straight-line model (two weights). With the quadratic feature it has three dimensions.</Note>
            )}
            <SeriesChart series={[{ label: "Training loss", data: trail.map((t) => ({ x: t.step, y: t.loss })) }]} label="Training loss over steps" />
            <Stats>
              <Stat label="Slope w" value={s.theta[1].toFixed(3)} />
              <Stat label="Intercept b" value={s.theta[0].toFixed(3)} />
              <Stat label={params.features === "quadratic" ? "Curvature c" : "Loss"} value={(params.features === "quadratic" ? s.theta[2] : s.loss).toFixed(3)} />
            </Stats>
          </>
        }
        transport={
          <>
            <PlayerControls run={run} />
            {diverged && <div className="mt-3"><Note tone="warn">Gradient descent diverged: each step overshoots the bottom of the bowl. Lower the learning rate and press reset.</Note></div>}
          </>
        }
      />
    </PlaygroundFrame>
  );
}
