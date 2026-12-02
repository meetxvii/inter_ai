"use client";

/**
 * Mini-interactives for explain.mdx. Examples: hours studied → pass/fail (1-D),
 * then a spam filter (2-D). Blue = class 1 (pass / spam), orange = class 0.
 */
import { useCallback, useMemo, useState } from "react";
import { ExplainFigure } from "@/components/explain/ExplainFigure";
import { Choice, DataPlot, Range, Readout, Side, Split, Story, curvePath } from "@/components/explain/widgets";
import { DecisionBoundary } from "@/components/viz/DecisionBoundary";
import { makeClassification2D, type LabeledPoint } from "@/lib/datasets/classification2d";
import { createRng } from "@/lib/engine/random";
import { usePalette } from "@/lib/viz/palette";
import { type Features, evaluate, lossAndGrad, prob, sigmoid } from "./algo";

const EPS = 1e-9;

/* ------------------------------------------------------------------ 1 */

/** 30 students: hours studied (0–10) and whether they passed. */
const STUDENTS = (() => {
  const rng = createRng(21);
  return Array.from({ length: 30 }, (_, i) => {
    const h = (10 * (i + rng.next())) / 30;
    const pass = rng.next() < sigmoid(1.1 * (h - 5)) ? 1 : 0;
    return { h, pass };
  });
})();

const logLoss1D = (a: number, b: number) =>
  STUDENTS.reduce((s, p) => {
    const q = sigmoid(a * p.h + b);
    return s - (p.pass ? Math.log(q + EPS) : Math.log(1 - q + EPS));
  }, 0) / STUDENTS.length;

function fit1D() {
  let a = 0;
  let b = 0;
  for (let i = 0; i < 4000; i++) {
    let ga = 0;
    let gb = 0;
    for (const p of STUDENTS) {
      const e = sigmoid(a * p.h + b) - p.pass;
      ga += e * p.h;
      gb += e;
    }
    a -= (0.08 * ga) / STUDENTS.length;
    b -= (0.4 * gb) / STUDENTS.length;
  }
  return { steep: a, mid: -b / a };
}

/** Hours studied → probability of passing, with sliders for steepness and midpoint. */
export function PassCurve() {
  const best = useMemo(() => fit1D(), []);
  const [steep, setSteep] = useState(0.4);
  const [mid, setMid] = useState(3);
  const [hours, setHours] = useState(6);
  const p = (h: number) => sigmoid(steep * (h - mid));
  const loss = logLoss1D(steep, -steep * mid);
  const bestLoss = logLoss1D(best.steep, -best.steep * best.mid);
  return (
    <ExplainFigure title="Hours studied and passing the exam" tryThis="Shape the S-curve so it hugs the dots: low on the left, high on the right. Then press Best fit.">
      <Split ratio="1.2fr_1fr">
        <DataPlot
          extent={[-0.3, 10.3, -0.12, 1.12]}
          axes={false}
          label="Students who failed at the bottom, passed at the top, and an S-shaped probability curve"
          render={(s) => (
            <>
              {[0, 0.5, 1].map((y) => (
                <g key={y}>
                  <line x1={0} x2={s.W} y1={s.sy(y)} y2={s.sy(y)} stroke="var(--rule)" strokeDasharray={y === 0.5 ? "4 3" : undefined} />
                  <text x={4} y={s.sy(y) - 4} fontSize={11} fill="var(--ink-faint)">{y === 1 ? "pass (100%)" : y === 0 ? "fail (0%)" : "50%"}</text>
                </g>
              ))}
              <line x1={s.sx(hours)} x2={s.sx(hours)} y1={s.sy(0)} y2={s.sy(p(hours))} stroke="var(--ink-faint)" strokeDasharray="3 3" />
              <path d={curvePath(s, p)} fill="none" stroke="var(--ink)" strokeWidth={2.5} />
              {STUDENTS.map((st, i) => (
                <circle key={i} cx={s.sx(st.h)} cy={s.sy(st.pass)} r={4.5} fill={st.pass ? "var(--fwd)" : "var(--bwd)"} stroke="var(--paper-raised)" strokeWidth={1.25} />
              ))}
              <circle cx={s.sx(hours)} cy={s.sy(p(hours))} r={6} fill="var(--ink)" />
              <text x={s.W - 6} y={s.H - 6} fontSize={11} textAnchor="end" fill="var(--ink-faint)">hours studied →</text>
            </>
          )}
        />
        <Side>
          <Range label="Steepness:" value={steep} min={0.1} max={3} step={0.05} onChange={setSteep} format={(v) => v.toFixed(2)} />
          <Range label="50/50 point:" value={mid} min={1} max={9} step={0.1} onChange={setMid} format={(v) => `${v.toFixed(1)} hours`} />
          <Range label="A student who studies" value={hours} min={0} max={10} step={0.5} onChange={setHours} format={(v) => `${v} hours`} />
          <Readout
            items={[
              { label: `Chance of passing after ${hours} h`, value: `${(p(hours) * 100).toFixed(0)}%` },
              { label: "Your surprise score", value: loss.toFixed(3) },
              { label: "Best possible", value: bestLoss.toFixed(3) },
            ]}
          />
          <button
            type="button"
            className="btn btn-primary self-start"
            onClick={() => {
              setSteep(Math.round(best.steep * 20) / 20);
              setMid(Math.round(best.mid * 10) / 10);
            }}
          >
            Best fit
          </button>
        </Side>
      </Split>
    </ExplainFigure>
  );
}

/* ------------------------------------------------------------------ 2 */

/** How log loss punishes a single prediction, by confidence and outcome. */
export function SurpriseScore() {
  const [p, setP] = useState(0.9);
  const [truth, setTruth] = useState<"spam" | "ok">("spam");
  const pTruth = truth === "spam" ? p : 1 - p;
  const penalty = -Math.log(pTruth);
  const curve = (q: number) => -Math.log(truth === "spam" ? q : 1 - q);
  return (
    <ExplainFigure title="The surprise score for one email" tryThis="Set the filter to 99% sure it is spam, then switch the truth to Not spam. Watch the penalty jump.">
      <Split ratio="1.2fr_1fr">
        <DataPlot
          extent={[0, 1, -0.2, 5]}
          axes={false}
          label="Penalty as a function of the predicted probability of spam"
          render={(s) => (
            <>
              <path d={curvePath(s, (q) => curve(Math.min(0.995, Math.max(0.005, q))))} fill="none" stroke="var(--ink-faint)" strokeWidth={2} />
              <line x1={s.sx(p)} x2={s.sx(p)} y1={s.sy(0)} y2={s.sy(penalty)} stroke="var(--bwd)" strokeWidth={3} />
              <circle cx={s.sx(p)} cy={s.sy(penalty)} r={6} fill="var(--ink)" />
              <line x1={0} x2={s.W} y1={s.sy(0)} y2={s.sy(0)} stroke="var(--rule)" />
              <text x={6} y={14} fontSize={11} fill="var(--ink-faint)">↑ penalty</text>
              <text x={6} y={s.H - 6} fontSize={11} fill="var(--ink-faint)">0% spam</text>
              <text x={s.W - 6} y={s.H - 6} fontSize={11} textAnchor="end" fill="var(--ink-faint)">100% spam</text>
            </>
          )}
        />
        <Side>
          <Range label="Filter says: spam with probability" value={p} min={0.01} max={0.99} step={0.01} onChange={setP} format={(v) => `${(v * 100).toFixed(0)}%`} />
          <div className="flex flex-col gap-1">
            <span className="field-label">The email really was</span>
            <Choice label="Truth" options={["spam", "ok"] as const} value={truth} onChange={setTruth} format={(t) => (t === "spam" ? "Spam" : "Not spam")} />
          </div>
          <Readout items={[{ label: "Chance it gave the truth", value: `${(pTruth * 100).toFixed(0)}%` }, { label: "Penalty", value: penalty.toFixed(2) }]} />
          <Story>
            {pTruth > 0.8
              ? "Confident and right: almost no penalty."
              : pTruth > 0.4
                ? "Unsure: a moderate penalty. Hedging is never free, but never ruinous."
                : "Confident and wrong: the penalty shoots up. At 1% it is 4.6, at 0.1% it would be 6.9. Training works hardest to avoid this."}
          </Story>
        </Side>
      </Split>
    </ExplainFigure>
  );
}

/* ------------------------------------------------------------------ 3 */

const MAIL = makeClassification2D("blobs", { n: 200, noise: 0.08, seed: 5 });

function train(data: LabeledPoint[], f: Features, steps: number, lr = 1): number[] {
  let w = new Array(f === "raw" ? 3 : 6).fill(0);
  for (let i = 0; i < steps; i++) {
    const { grad } = lossAndGrad(w, data, f, 0);
    w = w.map((v, k) => v - lr * grad[k]);
  }
  return w;
}

/** Move the spam threshold: catch more spam, or block fewer good emails. */
export function SpamThreshold() {
  const palette = usePalette();
  const w = useMemo(() => train(MAIL, "raw", 400), []);
  const [t, setT] = useState(0.5);
  const predict = useCallback((x: number, y: number) => prob(w, x, y, "raw"), [w]);
  let caught = 0;
  let spam = 0;
  let blocked = 0;
  let good = 0;
  for (const m of MAIL) {
    const flagged = predict(m.x, m.y) >= t;
    if (m.label === 1) {
      spam++;
      if (flagged) caught++;
    } else {
      good++;
      if (flagged) blocked++;
    }
  }
  return (
    <ExplainFigure title="How strict should the spam filter be?" tryThis="Slide the threshold down to 10% and up to 90%. What do you gain, and what does it cost?">
      <Split>
        <DecisionBoundary
          predict={predict}
          points={MAIL}
          contours={[{ f: predict, level: t, color: palette.ink, width: 2.5 }]}
          label={`Emails plotted by two warning signs, shaded by spam probability, with the threshold line at ${(t * 100).toFixed(0)}%`}
        />
        <Side>
          <p className="text-xs text-ink-faint">
            Each dot is an email placed by two warning signs (say, number of links → and shouting in capitals ↑). <span className="font-semibold text-fwd">Blue</span> = spam,{" "}
            <span className="font-semibold text-bwd">orange</span> = real mail. Shading = the model’s probability. The black line is your threshold.
          </p>
          <Range label="Block if spam probability ≥" value={t} min={0.05} max={0.95} step={0.05} onChange={setT} format={(v) => `${(v * 100).toFixed(0)}%`} />
          <Readout
            items={[
              { label: "Spam caught", value: `${caught} of ${spam}` },
              { label: "Real mail blocked", value: `${blocked} of ${good}` },
            ]}
          />
          <Story>
            {t < 0.3
              ? "Strict: nearly all spam is caught, but real emails (maybe a job offer) land in the junk folder."
              : t > 0.7
                ? "Lenient: real mail is safe, but more spam slips into the inbox."
                : "Balanced: the model’s natural 50% line. Whether that’s right depends on which mistake hurts more."}
          </Story>
        </Side>
      </Split>
    </ExplainFigure>
  );
}

/* ------------------------------------------------------------------ 4 */

const RINGS = makeClassification2D("circles", { n: 200, noise: 0.08, seed: 3 });

/** A straight boundary can't separate a ring from its centre; squared features can. */
export function CurvedBoundary() {
  const [f, setF] = useState<Features>("raw");
  const w = useMemo(() => train(RINGS, f, f === "raw" ? 300 : 2500, f === "raw" ? 1 : 2), [f]);
  const predict = useCallback((x: number, y: number) => prob(w, x, y, f), [w, f]);
  const { acc } = evaluate(w, RINGS, f);
  return (
    <ExplainFigure title="When the groups aren’t side by side" tryThis="Switch to the extra features and see the boundary close into a loop.">
      <div className="mb-3">
        <Choice label="Features" options={["raw", "quadratic"] as const} value={f} onChange={setF} format={(v) => (v === "raw" ? "x and y only" : "Add x², y², x·y")} />
      </div>
      <Split>
        <DecisionBoundary predict={predict} points={RINGS} label="A ring of one class around a centre cluster of the other, with the model's shading" />
        <Side>
          <Readout items={[{ label: "Correct", value: `${(acc * 100).toFixed(0)}%` }]} />
          <Story minLines={6}>
            {f === "raw"
              ? "With only x and y, the boundary must be a straight line. Every straight line leaves half the ring on the wrong side, so the model gives up and says ‘50/50’ almost everywhere."
              : "With squared inputs, the weighted sum can describe ‘distance from the centre’. The 50% line becomes a circle. The model is still logistic regression; we just handed it better ingredients."}
          </Story>
        </Side>
      </Split>
    </ExplainFigure>
  );
}
