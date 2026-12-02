"use client";

/**
 * Mini-interactives for explain.mdx: be the forger against a perfect detective
 * (1-D Gaussians, exact optimal discriminator), then watch a real 1-D GAN train.
 * Real vs fake are told apart by line style (dashed real, solid fake), not hue.
 */
import { useEffect, useState } from "react";
import { ExplainFigure } from "@/components/explain/ExplainFigure";
import { Choice, DataPlot, Range, Readout, Side, Split, Story, curvePath } from "@/components/explain/widgets";
import { Histogram } from "@/components/viz/Histogram";
import { createRng } from "@/lib/engine/random";
import { DEFAULTS, type State, type Target, TARGETS, algo, discriminate, generate, sampleReal } from "./algo";

const gauss = (x: number, m: number, s: number) => Math.exp(-0.5 * ((x - m) / s) ** 2) / (s * Math.sqrt(2 * Math.PI));
const REAL_M = 1;
const REAL_S = 0.5;

/* ------------------------------------------------------------------ 1 */

/** You are the forger: shape your fakes; a perfect detective tries to tell them apart. */
export function BeTheForger() {
  const [m, setM] = useState(-1);
  const [sd, setSd] = useState(1.2);
  const pr = (x: number) => gauss(x, REAL_M, REAL_S);
  const pg = (x: number) => gauss(x, m, sd);
  const dStar = (x: number) => pr(x) / (pr(x) + pg(x) + 1e-300);
  // Best possible detective accuracy with equal numbers of real and fake = ½ + ½·(total variation distance).
  let tv = 0;
  const dx = 0.01;
  for (let x = -6; x <= 7; x += dx) tv += Math.abs(pr(x) - pg(x)) * dx;
  const acc = 0.5 + 0.25 * tv;
  const yMax = Math.max(gauss(0, 0, REAL_S), gauss(0, 0, sd)) * 1.15;
  return (
    <ExplainFigure title="You are the forger" tryThis="Move and stretch your fakes until the detective is reduced to guessing (50%).">
      <Split ratio="1.2fr_1fr">
        <DataPlot
          extent={[-3.5, 4, -0.05, Math.max(1.1, yMax)]}
          aspect={0.62}
          axes={false}
          label="Where real and fake values fall, and the detective's estimate that a value is real"
          render={(s) => (
            <>
              <path d={curvePath(s, pr, 300)} fill="none" stroke="var(--ink)" strokeWidth={2} strokeDasharray="6 4" />
              <path d={curvePath(s, pg, 300)} fill="none" stroke="var(--ink)" strokeWidth={2} />
              <path d={curvePath(s, dStar, 300)} fill="none" stroke="var(--ink-faint)" strokeWidth={3} />
              <line x1={0} x2={s.W} y1={s.sy(0.5)} y2={s.sy(0.5)} stroke="var(--rule)" strokeDasharray="2 3" />
              <text x={s.W - 6} y={s.sy(0.5) - 5} fontSize={10} textAnchor="end" fill="var(--ink-faint)">50%: can’t tell</text>
            </>
          )}
        />
        <Side>
          <div className="flex flex-col gap-1 text-xs text-ink-soft">
            <span className="flex items-center gap-2"><svg width="26" height="6" aria-hidden="true"><line x1="0" y1="3" x2="26" y2="3" stroke="var(--ink)" strokeWidth="2" strokeDasharray="6 4" /></svg>where real values fall</span>
            <span className="flex items-center gap-2"><svg width="26" height="6" aria-hidden="true"><line x1="0" y1="3" x2="26" y2="3" stroke="var(--ink)" strokeWidth="2" /></svg>where your fakes fall</span>
            <span className="flex items-center gap-2"><svg width="26" height="6" aria-hidden="true"><line x1="0" y1="3" x2="26" y2="3" stroke="var(--ink-faint)" strokeWidth="3" /></svg>detective: chance a value is real</span>
          </div>
          <Range label="Typical value of your fakes:" value={m} min={-2.5} max={3} step={0.05} onChange={setM} format={(v) => v.toFixed(2)} />
          <Range label="How varied your fakes are:" value={sd} min={0.1} max={1.5} step={0.05} onChange={setSd} format={(v) => v.toFixed(2)} />
          <Readout items={[{ label: "Detective catches you", value: `${(acc * 100).toFixed(0)}% of the time` }]} />
          <Story>
            {acc > 0.9
              ? "Easy for the detective: real and fake values barely overlap."
              : acc > 0.6
                ? "Getting closer. Wherever one curve is higher than the other, the detective still has a clue."
                : "The detective is close to guessing. Your fakes are distributed just like the real thing."}
          </Story>
        </Side>
      </Split>
    </ExplainFigure>
  );
}

/* ------------------------------------------------------------------ 2 */

const TOTAL = 3000;
const PER_FRAME = 25;

/** Train a real 1-D GAN and watch generated values chase the real ones. */
export function WatchThemTrain() {
  const [target, setTarget] = useState<Target>("one");
  const [run, setRun] = useState(0);
  return (
    <ExplainFigure title="Watch a real GAN learn" tryThis="Train on one bump, then on two bumps. Does the generator find both?">
      <div className="mb-3 flex flex-wrap items-center gap-3">
        <Choice label="Real data" options={["one", "two"] as const} value={target as "one" | "two"} onChange={(t) => { setTarget(t); setRun(0); }} format={(t) => TARGETS[t].name} />
        <button type="button" className="btn btn-primary" onClick={() => setRun(run + 1)}>
          {run ? "Train again" : "Train"}
        </button>
      </div>
      {run ? <Training key={`${target}-${run}`} target={target} /> : <p className="text-sm text-ink-soft">Press Train: a generator and a discriminator, each a small neural network, train against each other for {TOTAL} rounds.</p>}
    </ExplainFigure>
  );
}

function Training({ target }: { target: Target }) {
  const [s, setS] = useState<State>(() => algo.init({ ...DEFAULTS, target }));
  useEffect(() => {
    let cur = algo.init({ ...DEFAULTS, target });
    let raf = 0;
    const tick = () => {
      for (let i = 0; i < PER_FRAME && cur.step < TOTAL; i++) cur = algo.step(cur);
      setS(cur);
      if (cur.step < TOTAL) raf = requestAnimationFrame(tick);
    };
    raf = requestAnimationFrame(tick);
    return () => cancelAnimationFrame(raf);
  }, [target]);
  const rng = createRng(11);
  const fake = Array.from({ length: 600 }, () => generate(s.G, rng.normal()));
  const rr = createRng(12);
  const real = Array.from({ length: 600 }, () => sampleReal(target, rr));
  const phase = s.step < 300 ? "early" : s.step < TOTAL ? "mid" : "done";
  return (
    <Split ratio="1.2fr_1fr">
      <div className="flex min-w-0 flex-col gap-2">
        <Histogram values={fake} compare={real} range={[-3.5, 3.5]} bins={40} color="var(--ink)" compareColor="var(--ink-faint)" height={110} label="Histogram of generated values (filled) and real values (outline)" />
        <DataPlot
          extent={[-3.5, 3.5, -0.05, 1.05]}
          aspect={0.25}
          axes={false}
          label="The discriminator's belief that a value is real"
          render={(sc) => (
            <>
              <line x1={0} x2={sc.W} y1={sc.sy(0.5)} y2={sc.sy(0.5)} stroke="var(--rule)" strokeDasharray="2 3" />
              <path d={curvePath(sc, (x) => discriminate(s.D, x), 200)} fill="none" stroke="var(--ink)" strokeWidth={2} />
            </>
          )}
        />
        <p className="text-xs text-ink-faint">Top: generated values (filled) vs real (outline). Bottom: the discriminator’s “real” score across values (dotted line = 50%).</p>
      </div>
      <Side>
        <Readout items={[{ label: "Training round", value: `${s.step} / ${TOTAL}` }]} />
        <Story minLines={8}>
          {phase === "early"
            ? "At first the generator outputs nonsense in the wrong place, and the discriminator quickly learns to score real-looking values high and the fakes low."
            : phase === "mid"
              ? "The generator follows the discriminator’s scores uphill, moving its output toward where the scores are high, while the discriminator keeps adjusting. Neither ever wins for good: they chase each other."
              : target === "one"
                ? "Done. The fakes sit on the real bump, though usually a bit narrower than the real data: GANs tend to play it safe and under-cover the variety, a mild form of mode collapse."
                : "Done. Compare the two histograms: does the generator cover both bumps evenly, or favour one? Getting a GAN to cover every mode is one of its classic difficulties."}
        </Story>
      </Side>
    </Split>
  );
}
