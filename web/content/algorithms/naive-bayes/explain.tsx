"use client";

/**
 * Mini-interactives for explain.mdx: a word-counting spam filter, the
 * base-rate (medical test) picture, and Gaussian Naive Bayes in 2-D.
 * Blue = class 1 (spam / has the condition), orange = class 0.
 */
import { useCallback, useMemo, useState } from "react";
import { ExplainFigure } from "@/components/explain/ExplainFigure";
import { Choice, Range, Readout, Side, Split, Story } from "@/components/explain/widgets";
import { DecisionBoundary } from "@/components/viz/DecisionBoundary";
import { makeClassification2D, type LabeledPoint } from "@/lib/datasets/classification2d";
import { makeCorrelated } from "@/lib/datasets/unlabeled2d";
import { usePalette } from "@/lib/viz/palette";
import { useHydrated } from "@/lib/viz/useHydrated";
import { accuracy, fit, posterior, type VarianceMode } from "./algo";

/* ------------------------------------------------------------------ 1 */

/** In how many of 100 spam and 100 real training emails each word appeared. */
const WORDS: { word: string; spam: number; real: number }[] = [
  { word: "free", spam: 40, real: 5 },
  { word: "winner", spam: 20, real: 1 },
  { word: "click", spam: 35, real: 8 },
  { word: "lottery", spam: 12, real: 0 },
  { word: "invoice", spam: 10, real: 15 },
  { word: "meeting", spam: 2, real: 30 },
  { word: "lunch", spam: 1, real: 12 },
];
const N = 100;

/** Build an email from words; each word multiplies the odds of spam. */
export function WordEvidence() {
  const [on, setOn] = useState<Set<string>>(() => new Set(["free", "meeting"]));
  const [prior, setPrior] = useState(0.5);
  const [smooth, setSmooth] = useState(true);
  const rate = (c: number) => (smooth ? (c + 1) / (N + 2) : c / N);
  const toggle = (w: string) => setOn((s) => {
    const n = new Set(s);
    if (n.has(w)) n.delete(w);
    else n.add(w);
    return n;
  });
  const used = WORDS.filter((w) => on.has(w.word));
  const factors = used.map((w) => ({ ...w, f: rate(w.spam) / rate(w.real) }));
  const priorOdds = prior / (1 - prior);
  const odds = factors.reduce((o, w) => o * w.f, priorOdds);
  const pSpam = Number.isFinite(odds) ? odds / (1 + odds) : 1;
  const fmt = (f: number) => (!Number.isFinite(f) ? "∞" : f >= 10 ? f.toFixed(0) : f >= 1 ? f.toFixed(1) : f.toFixed(2));
  const maxLog = Math.log(40);
  return (
    <ExplainFigure title="Weighing the words in an email" tryThis="Add “lottery” with smoothing switched off. Then add “meeting” and “lunch” too. Can anything outweigh it?">
      <div className="mb-3 flex flex-wrap gap-2" role="group" aria-label="Words in the email">
        {WORDS.map((w) => (
          <button key={w.word} type="button" className="btn" aria-pressed={on.has(w.word)} onClick={() => toggle(w.word)} style={on.has(w.word) ? { background: "var(--ink)", color: "var(--paper)", borderColor: "var(--ink)" } : undefined}>
            {w.word}
          </button>
        ))}
      </div>
      <Split ratio="1.2fr_1fr">
        <div className="min-w-0 text-sm">
          <div className="grid grid-cols-[6.5rem_minmax(0,1fr)_3.5rem] items-center gap-x-2 gap-y-1.5">
            <span className="text-ink-soft">Before reading</span>
            <span className="text-xs text-ink-faint">{(prior * 100).toFixed(0)}% of all mail is spam</span>
            <span className="num text-right">odds {fmt(priorOdds)}</span>
            {factors.map((w) => {
              const l = Number.isFinite(w.f) ? Math.log(w.f) : maxLog;
              const width = `${((Math.min(Math.abs(l), maxLog) / maxLog) * 50).toFixed(1)}%`;
              return (
                <div key={w.word} className="contents">
                  <span className="truncate font-semibold">“{w.word}”</span>
                  <div className="relative h-3">
                    <div className="absolute inset-y-0 left-1/2 border-l border-ink-faint" />
                    <div
                      className="absolute inset-y-0"
                      style={{ background: l >= 0 ? "var(--fwd)" : "var(--bwd)", width, ...(l >= 0 ? { left: "50%" } : { right: "50%" }) }}
                    />
                  </div>
                  <span className="num text-right">× {fmt(w.f)}</span>
                </div>
              );
            })}
          </div>
          <p className="mt-2 flex justify-between text-xs text-ink-faint">
            <span>← points to real mail</span>
            <span>points to spam →</span>
          </p>
        </div>
        <Side>
          <Readout items={[{ label: "Final odds of spam", value: fmt(odds) }, { label: "Probability of spam", value: `${(pSpam * 100).toFixed(pSpam > 0.995 && pSpam < 1 ? 1 : 0)}%` }]} />
          <Range label="Share of all mail that is spam:" value={prior} min={0.1} max={0.9} step={0.05} onChange={setPrior} format={(v) => `${(v * 100).toFixed(0)}%`} />
          <label className="flex items-center gap-2 text-sm font-semibold text-ink-soft">
            <input type="checkbox" checked={smooth} onChange={(e) => setSmooth(e.target.checked)} className="size-4 accent-[var(--ink)]" />
            Add-one smoothing
          </label>
          <Story>
            {!smooth && on.has("lottery")
              ? "“lottery” never appeared in real mail, so without smoothing its factor is infinite: one word convicts the email, whatever else it says."
              : "Each word’s factor is (how often it appears in spam) ÷ (how often in real mail). Multiply them all onto the starting odds."}
          </Story>
        </Side>
      </Split>
    </ExplainFigure>
  );
}

/* ------------------------------------------------------------------ 2 */

/** 1,000 people, a rare condition and an imperfect test. */
export function BaseRates() {
  const hydrated = useHydrated();
  const [prev, setPrev] = useState(1);
  const sens = 0.9;
  const fpr = 0.09;
  const sick = Math.round(prev * 10);
  const truePos = Math.round(sick * sens);
  const falsePos = Math.round((1000 - sick) * fpr);
  const cols = 40;
  const cell = 10;
  // People ordered: sick & positive, sick & negative, healthy & positive, healthy & negative.
  const kinds = [
    ...Array(truePos).fill("tp"),
    ...Array(sick - truePos).fill("fn"),
    ...Array(falsePos).fill("fp"),
    ...Array(1000 - sick - falsePos).fill("tn"),
  ] as ("tp" | "fn" | "fp" | "tn")[];
  const ppv = truePos / Math.max(1, truePos + falsePos);
  return (
    <ExplainFigure title="A positive test for a rare condition" tryThis="Read the answer at 1% first. Then slide the condition up to 30%.">
      <Split ratio="1.2fr_1fr">
        <svg viewBox={`0 0 ${cols * cell} ${(1000 / cols) * cell}`} className="block h-auto w-full" role="img" aria-label="1,000 people as dots; sick people blue, people who tested positive ringed">
          {hydrated &&
            kinds.map((k, i) => {
              const cx = (i % cols) * cell + cell / 2;
              const cy = Math.floor(i / cols) * cell + cell / 2;
              const sickP = k === "tp" || k === "fn";
              const pos = k === "tp" || k === "fp";
              return (
                <g key={i}>
                  <circle cx={cx} cy={cy} r={3} fill={sickP ? "var(--fwd)" : "var(--rule)"} />
                  {pos && <circle cx={cx} cy={cy} r={4.4} fill="none" stroke="var(--ink)" strokeWidth={1.2} />}
                </g>
              );
            })}
        </svg>
        <Side>
          <Range label="How common the condition is:" value={prev} min={0.5} max={30} step={0.5} onChange={setPrev} format={(v) => `${v}%`} />
          <p className="text-xs text-ink-faint">
            1,000 people. <span className="font-semibold text-fwd">Blue</span> = has the condition. Ringed = tested positive. The test catches 90% of real cases and wrongly flags 9% of healthy people.
          </p>
          <Readout
            items={[
              { label: "Positive tests", value: String(truePos + falsePos) },
              { label: "…who are really ill", value: String(truePos) },
              { label: "Chance you’re ill if positive", value: `${(ppv * 100).toFixed(0)}%` },
            ]}
          />
          <Story>
            {prev <= 2
              ? "Most positives are healthy people! The condition is so rare that the 9% false alarms on the huge healthy crowd outnumber the real cases."
              : "As the condition becomes common, a positive result means much more. The test didn’t change; the starting odds did."}
          </Story>
        </Side>
      </Split>
    </ExplainFigure>
  );
}

/* ------------------------------------------------------------------ 3 */

/** Two tilted clouds: the features are strongly correlated inside each class. */
const TILTED: LabeledPoint[] = [
  ...makeCorrelated({ n: 100, angle: Math.PI / 4, major: 0.55, minor: 0.08, seed: 3 }).map((p) => ({ x: p.x - 0.22, y: p.y + 0.22, label: 0 as const })),
  ...makeCorrelated({ n: 100, angle: Math.PI / 4, major: 0.55, minor: 0.08, seed: 4 }).map((p) => ({ x: p.x + 0.22, y: p.y - 0.22, label: 1 as const })),
];
const BLOBS = makeClassification2D("blobs", { n: 200, noise: 0.08, seed: 5 });

/** Gaussian Naive Bayes: one bell curve per feature per class, drawn as axis-aligned ellipses. */
export function BellCurves() {
  const palette = usePalette();
  const [ds, setDs] = useState<"blobs" | "tilted">("blobs");
  const [mode, setMode] = useState<VarianceMode>("per-class");
  const data = ds === "blobs" ? BLOBS : TILTED;
  const model = useMemo(() => fit(data, mode, 1e-9), [data, mode]);
  const predict = useCallback((x: number, y: number) => posterior(model, x, y), [model]);
  const acc = accuracy(model, data);
  return (
    <ExplainFigure title="Bell curves for numbers" tryThis="Switch to the tilted clouds. The ellipses can stretch along x or y, but never diagonally.">
      <div className="mb-3 flex flex-wrap gap-3">
        <Choice label="Data" options={["blobs", "tilted"] as const} value={ds} onChange={setDs} format={(d) => (d === "blobs" ? "Two round clouds" : "Two tilted clouds")} />
        <Choice label="Spread" options={["per-class", "shared"] as const} value={mode} onChange={setMode} format={(m) => (m === "per-class" ? "Own spread per class" : "Shared spread")} />
      </div>
      <Split>
        <DecisionBoundary
          predict={predict}
          points={data}
          resolution={55}
          contours={[{ f: predict, level: 0.5, color: palette.ink, width: 2 }]}
          overlay={model.classes.map((c, j) =>
            [1, 2].map((k) => (
              <ellipse
                key={`${j}${k}`}
                cx={c.mean[0]}
                cy={c.mean[1]}
                rx={k * Math.sqrt(c.variance[0])}
                ry={k * Math.sqrt(c.variance[1])}
                fill="none"
                stroke={j === 1 ? palette.fwd : palette.bwd}
                strokeWidth={k === 1 ? 2 : 1}
                vectorEffect="non-scaling-stroke"
              />
            )),
          )}
          label="Two classes with the bell-curve ellipses Naive Bayes fits for each, and its boundary"
        />
        <Side>
          <Readout items={[{ label: "Correct", value: `${(acc * 100).toFixed(0)}%` }]} />
          <Story minLines={7}>
            {ds === "tilted"
              ? "Inside each cloud, x and y rise together: they are not independent. Naive Bayes assumes they are, so its ellipses stay upright and fat, and they overlap heavily. The boundary still separates the clouds fairly well: the probabilities are off, but the ranking often survives."
              : mode === "shared"
                ? "With one shared spread, the two classes’ ellipses have the same shape, and the boundary becomes a straight line."
                : "Each class gets a mean and a spread per feature: that’s its whole model. The boundary is where the two bell-curve products are equal. With different spreads it can curve."}
          </Story>
        </Side>
      </Split>
    </ExplainFigure>
  );
}
