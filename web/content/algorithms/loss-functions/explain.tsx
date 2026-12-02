"use client";

/**
 * Mini-interactives for explain.mdx: the loss decides what the "best" answer
 * is (mean vs median), how hard each loss punishes a miss, and margin-based
 * losses for classification. Gradients/push in the gradient colour (orange).
 */
import { useState } from "react";
import { ExplainFigure } from "@/components/explain/ExplainFigure";
import { Choice, DataPlot, Range, Readout, Side, Split, Story, curvePath } from "@/components/explain/widgets";
import { CLASSIFICATION, type ClsLoss, REGRESSION, type RegLoss, bestConstant, clsGrad, clsLoss, regGrad, regLoss } from "./algo";

/* ------------------------------------------------------------------ 1 */

const STAFF = [32, 35, 38, 40, 41, 44, 47, 52, 58];

/** Predict one salary for everyone; squared loss picks the mean, absolute loss the median. */
export function OneNumberForEveryone() {
  const [ceo, setCeo] = useState(400);
  const [loss, setLoss] = useState<"mse" | "mae">("mse");
  const data = [...STAFF, ceo];
  // Work in units of 100k so the losses stay readable; display in thousands.
  const scaled = data.map((v) => v / 100);
  const best = bestConstant(loss, scaled) * 100;
  const mean = data.reduce((a, b) => a + b, 0) / data.length;
  const sorted = [...data].sort((a, b) => a - b);
  const median = (sorted[4] + sorted[5]) / 2;
  const below = data.filter((v) => v < best).length;
  const total = (c: number) => scaled.reduce((s, y) => s + regLoss(loss, c / 100 - y), 0);
  const maxC = Math.max(120, ceo * 0.55);
  return (
    <ExplainFigure title="One salary guess for the whole company" tryThis="Drag the boss’s salary up to 1,000k under each scoring rule. Which guess moves?">
      <div className="mb-3">
        <Choice label="Scoring rule" options={["mse", "mae"] as const} value={loss} onChange={setLoss} format={(l) => (l === "mse" ? "Squared miss" : "Absolute miss")} />
      </div>
      <Split ratio="1.2fr_1fr">
        <div className="flex min-w-0 flex-col gap-2">
          <DataPlot
            extent={[0, maxC, 0, 1]}
            aspect={0.22}
            axes={false}
            label="Ten salaries on a line, with the mean, the median and the best guess under the chosen rule"
            render={(s) => (
              <>
                <line x1={0} x2={s.W} y1={s.sy(0.5)} y2={s.sy(0.5)} stroke="var(--rule)" />
                {data.map((v, i) => (
                  <circle key={i} cx={s.sx(Math.min(v, maxC * 0.98))} cy={s.sy(0.5)} r={i === data.length - 1 ? 7 : 5} fill="var(--ink)" fillOpacity={0.75} />
                ))}
                {ceo > maxC * 0.98 && <text x={s.W - 4} y={s.sy(0.5) - 12} fontSize={11} textAnchor="end" fill="var(--ink-soft)">boss: {ceo}k →</text>}
                <line x1={s.sx(best)} x2={s.sx(best)} y1={2} y2={s.H - 2} stroke="var(--ink)" strokeWidth={3} />
                <text x={s.sx(best) + 5} y={14} fontSize={11} fill="var(--ink)">best guess</text>
              </>
            )}
          />
          <DataPlot
            extent={[0, maxC, 0, total(0) * 1.05]}
            aspect={0.45}
            axes={false}
            label="Total penalty for every possible guess; the lowest point is the best guess"
            render={(s) => (
              <>
                <path d={curvePath(s, total, 300)} fill="none" stroke="var(--ink-soft)" strokeWidth={2} />
                <circle cx={s.sx(best)} cy={s.sy(total(best))} r={5} fill="var(--ink)" />
                <text x={6} y={14} fontSize={11} fill="var(--ink-faint)">↑ total penalty for each possible guess</text>
                <text x={s.W - 6} y={s.H - 6} fontSize={11} textAnchor="end" fill="var(--ink-faint)">guess (thousands) →</text>
              </>
            )}
          />
        </div>
        <Side>
          <Range label="The boss earns" value={ceo} min={60} max={1000} step={10} onChange={setCeo} format={(v) => `${v}k`} />
          <Readout
            items={[
              { label: "Best guess", value: `${best.toFixed(0)}k` },
              { label: "Average (mean)", value: `${mean.toFixed(0)}k` },
              { label: "Middle value (median)", value: `${median.toFixed(0)}k` },
            ]}
          />
          <Story minLines={6}>
            {loss === "mse"
              ? `Squared misses make the best guess the average. One big salary drags it up: ${below} of 10 people earn less than the “typical” guess.`
              : "Absolute misses make the best guess the middle value (median). The boss’s salary can go to a million: the guess doesn’t care how far out one person is."}
          </Story>
        </Side>
      </Split>
    </ExplainFigure>
  );
}

/* ------------------------------------------------------------------ 2 */

const REG_KEYS = Object.keys(REGRESSION) as RegLoss[];

/** Penalty and push for one miss, per regression loss. */
export function HowHardToPunish() {
  const [l, setL] = useState<RegLoss>("mse");
  const [r, setR] = useState(2);
  return (
    <ExplainFigure title="How much does a miss cost?" tryThis="Compare a small miss (0.5) and a big one (3) for each loss. Watch the push (orange) too.">
      <div className="mb-3">
        <Choice label="Loss" options={REG_KEYS} value={l} onChange={setL} format={(k) => REGRESSION[k].replace(" (δ = 1)", "")} />
      </div>
      <Split ratio="1.2fr_1fr">
        <DataPlot
          extent={[-4, 4, -2.5, 6]}
          label={`${REGRESSION[l]} penalty and its slope as a function of the miss`}
          render={(s) => (
            <>
              {REG_KEYS.filter((k) => k !== l).map((k) => (
                <path key={k} d={curvePath(s, (x) => regLoss(k, x))} fill="none" stroke="var(--rule)" strokeWidth={2} />
              ))}
              <path d={curvePath(s, (x) => regGrad(l, x))} fill="none" stroke="var(--bwd)" strokeWidth={2} strokeDasharray="6 4" />
              <path d={curvePath(s, (x) => regLoss(l, x))} fill="none" stroke="var(--ink)" strokeWidth={2.75} />
              <circle cx={s.sx(r)} cy={s.sy(regLoss(l, r))} r={5.5} fill="var(--ink)" />
              <circle cx={s.sx(r)} cy={s.sy(regGrad(l, r))} r={4.5} fill="var(--bwd)" />
              <text x={6} y={14} fontSize={11} fill="var(--ink-soft)">— penalty</text>
              <text x={6} y={28} fontSize={11} fill="var(--bwd)">- - push (slope)</text>
              <text x={s.W - 6} y={s.H - 6} fontSize={11} textAnchor="end" fill="var(--ink-faint)">miss →</text>
            </>
          )}
        />
        <Side>
          <Range label="Size of the miss:" value={r} min={-4} max={4} step={0.1} onChange={setR} format={(v) => v.toFixed(1)} />
          <Readout items={[{ label: "Penalty", value: regLoss(l, r).toFixed(2) }, { label: "Push to fix it", value: regGrad(l, r).toFixed(2) }]} />
          <Story minLines={6}>
            {l === "mse"
              ? "Squared: double the miss, four times the penalty, and twice the push. Big misses dominate training, which is great when they’re real and bad when they’re outliers."
              : l === "mae"
                ? "Absolute: every unit of miss costs the same, and the push is always the same size. Outliers can’t take over, but there’s a sharp corner at zero and the push never gets gentler near the answer."
                : l === "huber"
                  ? "Huber: squared for small misses (gentle near the answer), straight for big ones (outliers can’t take over). The best of both."
                  : "Log-cosh: like Huber but smooth everywhere."}
          </Story>
        </Side>
      </Split>
    </ExplainFigure>
  );
}

/* ------------------------------------------------------------------ 3 */

const CLS_KEYS = (Object.keys(CLASSIFICATION) as ClsLoss[]).filter((k) => k !== "focal");

/** Classification losses as a function of the margin: how confidently right (positive) or wrong (negative). */
export function ConfidentlyRight() {
  const [l, setL] = useState<ClsLoss>("logistic");
  const [m, setM] = useState(-1);
  return (
    <ExplainFigure title="Scoring yes/no answers by confidence" tryThis="Pick 0-1 first: is there any slope to follow? Then compare how hinge and logistic treat an answer that is already right (margin 2).">
      <div className="mb-3">
        <Choice label="Loss" options={CLS_KEYS} value={l} onChange={setL} format={(k) => CLASSIFICATION[k].replace(" (cross-entropy)", "")} />
      </div>
      <Split ratio="1.2fr_1fr">
        <DataPlot
          extent={[-3, 3, -1.6, 4]}
          label={`${CLASSIFICATION[l]} as a function of the margin`}
          render={(s) => (
            <>
              <rect x={0} y={0} width={s.sx(0)} height={s.H} fill="var(--rule)" fillOpacity={0.45} />
              {CLS_KEYS.filter((k) => k !== l).map((k) => (
                <path key={k} d={curvePath(s, (x) => clsLoss(k, x), 400)} fill="none" stroke="var(--rule)" strokeWidth={2} />
              ))}
              <path d={curvePath(s, (x) => clsGrad(l, x), 400)} fill="none" stroke="var(--bwd)" strokeWidth={2} strokeDasharray="6 4" />
              <path d={curvePath(s, (x) => clsLoss(l, x), 400)} fill="none" stroke="var(--ink)" strokeWidth={2.75} />
              <circle cx={s.sx(m)} cy={s.sy(clsLoss(l, m))} r={5.5} fill="var(--ink)" />
              <text x={6} y={14} fontSize={11} fill="var(--ink-soft)">wrong side</text>
              <text x={s.W - 6} y={14} fontSize={11} textAnchor="end" fill="var(--ink-soft)">right side</text>
              <text x={s.W - 6} y={s.H - 6} fontSize={11} textAnchor="end" fill="var(--ink-faint)">margin (confidence × correctness) →</text>
            </>
          )}
        />
        <Side>
          <Range label="Margin:" value={m} min={-3} max={3} step={0.1} onChange={setM} format={(v) => v.toFixed(1)} />
          <Readout items={[{ label: "Penalty", value: clsLoss(l, m).toFixed(2) }, { label: "Slope", value: clsGrad(l, m).toFixed(2) }]} />
          <Story minLines={7}>
            {l === "zeroone"
              ? "0-1 just counts mistakes: 1 if wrong, 0 if right. It’s what we care about, but it is flat everywhere, so there is no slope telling the model which way to improve. We train on a smooth stand-in instead."
              : l === "hinge"
                ? "Hinge (used by SVMs): no penalty once an answer is right by a safe margin (1). Beyond that, the model stops caring."
                : l === "logistic"
                  ? "Logistic (cross-entropy): smooth everywhere, never quite zero. Even right answers get a tiny push to be more confident; wrong ones a steady, firm push."
                  : "Exponential (used by AdaBoost): penalty explodes for confident mistakes, which makes it very sensitive to mislabelled examples."}
          </Story>
        </Side>
      </Split>
    </ExplainFigure>
  );
}
