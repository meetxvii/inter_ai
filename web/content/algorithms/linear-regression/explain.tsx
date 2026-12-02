"use client";

/**
 * Mini-interactives for explain.mdx. Running example: an ice-cream stand.
 * x ∈ [-1, 1] is the day's temperature (10–35 °C), y is cones sold
 * (200 + 100·y). Residuals use the gradient colour, as in FunctionPlot.
 */
import { useMemo, useState } from "react";
import { ExplainFigure } from "@/components/explain/ExplainFigure";
import { Choice, DataPlot, Range, Readout, Side, Split, Story, curvePath, type Scales } from "@/components/explain/widgets";
import { makeRegression1D, type Point1D } from "@/lib/datasets/regression1d";
import { closedForm, lossAndGrad, predict } from "./algo";

const EXT: [number, number, number, number] = [-1.1, 1.1, -1.3, 1.5];
const DAYS = makeRegression1D("linear", { n: 24, noise: 0.18, seed: 7 });
const cones = (y: number) => 200 + 100 * y;
/** Slope in cones per °C. */
const perDegree = (w: number) => (w * 100) / 12.5;
const mse = (theta: number[], data: Point1D[]) => data.reduce((s, p) => s + (predict(theta, p.x) - p.y) ** 2, 0) / data.length;

function Axes({ s }: { s: Scales }) {
  return (
    <g fontSize={11} fill="var(--ink-faint)">
      <text x={s.W - 6} y={s.H - 6} textAnchor="end">hotter →</text>
      <text x={6} y={14}>↑ more cones</text>
    </g>
  );
}

function Dots({ s, data, r = 4 }: { s: Scales; data: Point1D[]; r?: number }) {
  return (
    <>
      {data.map((p, i) => (
        <circle key={i} cx={s.sx(p.x)} cy={s.sy(p.y)} r={r} fill="var(--ink)" stroke="var(--paper-raised)" strokeWidth={1.25} />
      ))}
    </>
  );
}

/* ------------------------------------------------------------------ 1 */

/** Slide the line by hand; see each miss as a stick or as a square. */
export function FitByHand() {
  const best = useMemo(() => closedForm(DAYS, "line"), []);
  const [b, setB] = useState(-0.4);
  const [w, setW] = useState(0.1);
  const [squares, setSquares] = useState(true);
  const theta = [b, w];
  const loss = mse(theta, DAYS);
  const bestLoss = mse(best, DAYS);
  return (
    <ExplainFigure
      title="Ice-cream sales against temperature"
      tryThis="Move the two sliders to make the total area of the orange squares as small as you can. Then snap to the best line."
    >
      <Split ratio="1.2fr_1fr">
        <DataPlot
          extent={EXT}
          label="Scatter of daily cone sales against temperature, with a straight line and the miss for each day"
          render={(s) => (
            <>
              <Axes s={s} />
              {DAYS.map((p, i) => {
                const yh = predict(theta, p.x);
                const top = s.sy(Math.max(p.y, yh));
                const side = Math.abs(s.sy(p.y) - s.sy(yh));
                return squares ? (
                  <rect key={i} x={s.sx(p.x)} y={top} width={side} height={side} fill="var(--bwd-wash)" stroke="var(--bwd)" strokeOpacity={0.7} strokeWidth={1} />
                ) : (
                  <line key={i} x1={s.sx(p.x)} x2={s.sx(p.x)} y1={s.sy(p.y)} y2={s.sy(yh)} stroke="var(--bwd)" strokeWidth={1.5} />
                );
              })}
              <path d={curvePath(s, (x) => predict(theta, x))} fill="none" stroke="var(--ink)" strokeWidth={2.5} />
              <Dots s={s} data={DAYS} />
            </>
          )}
        />
        <Side>
          <Range label="Slope (tilt):" value={w} min={-0.6} max={1.6} step={0.02} onChange={setW} format={(v) => `${perDegree(v).toFixed(1)} cones per °C`} />
          <Range label="Height (where the line sits):" value={b} min={-0.8} max={1} step={0.02} onChange={setB} format={(v) => `${cones(v).toFixed(0)} cones at 22.5 °C`} />
          <Readout
            items={[
              { label: "Your average squared miss", value: (loss * 1e4).toFixed(0) },
              { label: "Best possible", value: (bestLoss * 1e4).toFixed(0) },
            ]}
          />
          <div className="flex flex-wrap gap-2">
            <button type="button" className="btn" onClick={() => setSquares(!squares)}>
              {squares ? "Show misses as sticks" : "Show misses as squares"}
            </button>
            <button
              type="button"
              className="btn btn-primary"
              onClick={() => {
                setB(best[0]);
                setW(best[1]);
              }}
            >
              Snap to best line
            </button>
          </div>
        </Side>
      </Split>
    </ExplainFigure>
  );
}

/* ------------------------------------------------------------------ 2 */

const W_START = -0.9;

/** Gradient descent on the slope only, shown as a ball rolling in a bowl. */
export function DownTheBowl() {
  const best = useMemo(() => closedForm(DAYS, "line"), []);
  const b = best[0];
  const lossAt = (w: number) => mse([b, w], DAYS);
  const slopeAt = (w: number) => lossAndGrad([b, w], DAYS, "line", "mse").grad[1];
  const [lr, setLr] = useState(1);
  const [path, setPath] = useState<number[]>([W_START]);
  const w = path[path.length - 1];
  const g = slopeAt(w);
  const diverged = Math.abs(w) > 6;

  const step = () => !diverged && setPath((p) => [...p, p[p.length - 1] - lr * slopeAt(p[p.length - 1])]);
  const bowlExt: [number, number, number, number] = [-1.6, 3.2, -0.05, lossAt(-1.6) * 1.05];
  const last = path.length > 1 ? path[path.length - 2] : null;
  const overshot = last !== null && Math.sign(w - best[1]) !== Math.sign(last - best[1]);

  return (
    <ExplainFigure
      title="Rolling down the error bowl"
      tryThis="Take steps with the default step size. Then press Reset, set the step size to 2.5 and step again. Then try 3.5."
    >
      <Split ratio="1fr_1fr">
        <div className="flex min-w-0 flex-col gap-3">
          <DataPlot
            extent={bowlExt}
            aspect={0.62}
            axes={false}
            label="Error as a function of the slope: a U-shaped bowl, with a ball at the current slope"
            render={(s) => (
              <>
                <path d={curvePath(s, lossAt)} fill="none" stroke="var(--ink-faint)" strokeWidth={2} />
                <line x1={s.sx(best[1])} x2={s.sx(best[1])} y1={0} y2={s.H} stroke="var(--rule)" strokeDasharray="4 3" />
                {path.slice(0, -1).map((pw, i) => (
                  <line key={i} x1={s.sx(pw)} y1={s.sy(lossAt(pw))} x2={s.sx(path[i + 1])} y2={s.sy(lossAt(path[i + 1]))} stroke="var(--ink-soft)" strokeWidth={1} strokeDasharray="3 3" />
                ))}
                {!diverged && <circle cx={s.sx(w)} cy={s.sy(lossAt(w))} r={7} fill="var(--ink)" />}
                <text x={6} y={14} fontSize={11} fill="var(--ink-faint)">↑ error</text>
                <text x={s.W - 6} y={s.H - 6} fontSize={11} fill="var(--ink-faint)" textAnchor="end">slope →</text>
              </>
            )}
          />
          <DataPlot
            extent={EXT}
            aspect={0.45}
            label="The line for the current slope"
            render={(s) => (
              <>
                <path d={curvePath(s, (x) => predict([b, diverged ? 0 : w], x))} fill="none" stroke="var(--ink)" strokeWidth={2.25} />
                <Dots s={s} data={DAYS} r={3} />
              </>
            )}
          />
        </div>
        <Side>
          <Range label="Step size (learning rate):" value={lr} min={0.25} max={4} step={0.25} onChange={setLr} format={(v) => v.toFixed(2)} />
          <Story minLines={5}>
            {diverged ? (
              <>
                <b>Blown up.</b> Each step overshot by more than the last, so the ball flew out of the bowl. The step size is too big for this bowl.
              </>
            ) : path.length === 1 ? (
              <>The ball starts far up the left wall: a line that slopes the wrong way. The ground under it tilts down to the right, so the step goes right.</>
            ) : Math.abs(g) < 0.01 ? (
              <>
                <b>At the bottom.</b> The ground is flat, so the steps have shrunk to nothing. This slope is the best line.
              </>
            ) : overshot ? (
              <>
                <b>Overshot.</b> The step jumped past the bottom to the other wall. If each jump gets shorter it still settles; if longer, it blows up.
              </>
            ) : (
              <>Step {path.length - 1}. The steeper the ground, the bigger the step. Near the bottom it flattens out, so the steps shrink by themselves.</>
            )}
          </Story>
          <Readout
            items={[
              { label: "Steps", value: String(path.length - 1) },
              { label: "Slope now", value: diverged ? "—" : `${perDegree(w).toFixed(1)}/°C` },
              { label: "Error", value: diverged ? "huge" : (lossAt(w) * 1e4).toFixed(0) },
            ]}
          />
          <div className="flex flex-wrap gap-2">
            <button type="button" className="btn btn-primary" onClick={step} disabled={diverged}>
              Take a step
            </button>
            <button type="button" className="btn" onClick={() => setPath([W_START])}>
              Reset
            </button>
          </div>
        </Side>
      </Split>
    </ExplainFigure>
  );
}

/* ------------------------------------------------------------------ 3 */

function fitHuber(data: Point1D[]): number[] {
  let theta = closedForm(data, "line");
  for (let i = 0; i < 600; i++) {
    const { grad } = lossAndGrad(theta, data, "line", "huber");
    theta = theta.map((t, k) => t - 1.5 * grad[k]);
  }
  return theta;
}

/** Drag one day's sales far off; the squared-error line swings, the Huber line barely does. */
export function OutlierTug() {
  const base = useMemo(() => makeRegression1D("linear", { n: 18, noise: 0.12, seed: 11 }), []);
  const IDX = 14;
  const [odd, setOdd] = useState<Point1D>({ x: base[IDX].x, y: -1.15 });
  const [drag, setDrag] = useState(false);
  const data = base.map((p, i) => (i === IDX ? odd : p));
  const ls = closedForm(data, "line");
  const hub = fitHuber(data);
  const clean = closedForm(base, "line");
  return (
    <ExplainFigure title="One strange day" tryThis="Drag the ringed point up and down. Which line follows it, and which one ignores it?">
      <Split ratio="1.2fr_1fr">
        <DataPlot
          extent={EXT}
          label="Sales data with one draggable outlier, the squared-error line and the Huber line"
          onDown={(p) => {
            setDrag(true);
            setOdd({ x: odd.x, y: Math.max(-1.25, Math.min(1.45, p.y)) });
          }}
          onMove={(p) => drag && setOdd({ x: odd.x, y: Math.max(-1.25, Math.min(1.45, p.y)) })}
          onUp={() => setDrag(false)}
          render={(s) => (
            <>
              <Axes s={s} />
              <path d={curvePath(s, (x) => predict(ls, x))} fill="none" stroke="var(--ink)" strokeWidth={2.5} />
              <path d={curvePath(s, (x) => predict(hub, x))} fill="none" stroke="var(--ink)" strokeWidth={2} strokeDasharray="7 5" />
              <Dots s={s} data={base.filter((_, i) => i !== IDX)} />
              <circle cx={s.sx(odd.x)} cy={s.sy(odd.y)} r={5} fill="var(--ink)" />
              <circle cx={s.sx(odd.x)} cy={s.sy(odd.y)} r={10} fill="none" stroke="var(--ink)" strokeWidth={1.5} />
            </>
          )}
        />
        <Side>
          <p className="flex flex-col gap-1 text-sm text-ink-soft">
            <span className="flex items-center gap-2">
              <svg width="28" height="6" aria-hidden="true"><line x1="0" y1="3" x2="28" y2="3" stroke="var(--ink)" strokeWidth="2.5" /></svg>
              Squared error (ordinary least squares)
            </span>
            <span className="flex items-center gap-2">
              <svg width="28" height="6" aria-hidden="true"><line x1="0" y1="3" x2="28" y2="3" stroke="var(--ink)" strokeWidth="2" strokeDasharray="7 5" /></svg>
              Huber loss (forgiving with big misses)
            </span>
          </p>
          <Readout
            items={[
              { label: "Without the strange day", value: `${perDegree(clean[1]).toFixed(1)}/°C` },
              { label: "Squared error", value: `${perDegree(ls[1]).toFixed(1)}/°C` },
              { label: "Huber", value: `${perDegree(hub[1]).toFixed(1)}/°C` },
            ]}
          />
          <Story>
            The ringed day might be a broken till, or a day the stand was shut. Its miss gets <i>squared</i>, so a miss twice as big counts four times as much. That one day can out-shout all the others.
          </Story>
        </Side>
      </Split>
    </ExplainFigure>
  );
}

/* ------------------------------------------------------------------ 4 */

const CURVE = makeRegression1D("curve", { n: 30, noise: 0.1, seed: 4 });

/** A straight line can't follow a curve; adding x² as a feature can, and it's still linear regression. */
export function BendTheLine() {
  const [mode, setMode] = useState<"line" | "quadratic">("line");
  const theta = useMemo(() => closedForm(CURVE, mode), [mode]);
  const loss = mse(theta, CURVE);
  return (
    <ExplainFigure title="When the pattern curves" tryThis="Switch between the two models and compare the misses.">
      <div className="mb-3">
        <Choice label="Model" options={["line", "quadratic"] as const} value={mode} onChange={setMode} format={(m) => (m === "line" ? "Straight line" : "Add temperature² as a feature")} />
      </div>
      <Split ratio="1.2fr_1fr">
        <DataPlot
          extent={[-1.1, 1.1, -1, 1.1]}
          label="Data that rises at both ends, with the fitted model"
          render={(s) => (
            <>
              {CURVE.map((p, i) => (
                <line key={i} x1={s.sx(p.x)} x2={s.sx(p.x)} y1={s.sy(p.y)} y2={s.sy(predict(theta, p.x))} stroke="var(--bwd)" strokeWidth={1.5} />
              ))}
              <path d={curvePath(s, (x) => predict(theta, x))} fill="none" stroke="var(--ink)" strokeWidth={2.5} />
              <Dots s={s} data={CURVE} />
            </>
          )}
        />
        <Side>
          <Readout items={[{ label: "Average squared miss", value: (loss * 1e4).toFixed(0) }]} />
          <Story minLines={6}>
            {mode === "line" ? (
              <>Here sales are high on cold days (hot chocolate!) and hot days, and low in between. No straight line can follow a U. The misses are big and they form a pattern: that pattern is the model telling you it is missing something.</>
            ) : (
              <>
                We gave the model one extra column: temperature squared. It is still just “weight × column, added up”, so it is still <b>linear</b> regression. Linear means linear in the weights, not a straight line. The misses are now small and random.
              </>
            )}
          </Story>
        </Side>
      </Split>
    </ExplainFigure>
  );
}
