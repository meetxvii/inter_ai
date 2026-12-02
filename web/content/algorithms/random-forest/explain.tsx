"use client";

/**
 * Mini-interactives for explain.mdx: wisdom of crowds (and why the crowd must
 * be independent), a forest voting on noisy moons, and bootstrap bags.
 */
import { useCallback, useMemo, useState } from "react";
import { ExplainFigure } from "@/components/explain/ExplainFigure";
import { Bars, DataPlot, Range, Readout, Side, Split, Story } from "@/components/explain/widgets";
import { DecisionBoundary } from "@/components/viz/DecisionBoundary";
import { createRng } from "@/lib/engine/random";
import { predictTree } from "@/lib/ml/tree";
import { DEFAULTS, type State, algo, forestProb } from "./algo";

/* ------------------------------------------------------------------ 1 */

const TRUE_KG = 543;
const GUESSERS = 800;

/** Guess the ox: each guess = truth + own error (+ a shared error if people copy each other). */
export function CrowdGuess() {
  const [n, setN] = useState(1);
  const [copy, setCopy] = useState(false);
  const guesses = useMemo(() => {
    const rng = createRng(1906);
    const shared = 0.12 * TRUE_KG; // the loud expert everybody listens to
    return Array.from({ length: GUESSERS }, () => TRUE_KG + rng.normal() * 0.15 * TRUE_KG + (copy ? shared + rng.normal() * 0.03 * TRUE_KG : 0));
  }, [copy]);
  const used = guesses.slice(0, n);
  const avg = used.reduce((a, b) => a + b, 0) / n;
  const typical = used.reduce((a, g) => a + Math.abs(g - TRUE_KG), 0) / n;
  return (
    <ExplainFigure title="Guess the weight of the ox" tryThis="Slide the crowd from 1 person to 800. Then switch on ‘everyone listens to the same loud expert’ and do it again.">
      <Split ratio="1.2fr_1fr">
        <DataPlot
          extent={[300, 800, 0, 1]}
          aspect={0.45}
          axes={false}
          label="Each person's guess as a dot, with the crowd average and the true weight"
          render={(s) => {
            const rng = createRng(7);
            return (
              <>
                {used.map((g, i) => (
                  <circle key={i} cx={s.sx(g)} cy={s.sy(0.1 + 0.8 * rng.next())} r={n > 200 ? 2 : 3.5} fill="var(--ink-faint)" fillOpacity={0.7} />
                ))}
                <line x1={s.sx(TRUE_KG)} x2={s.sx(TRUE_KG)} y1={0} y2={s.H} stroke="var(--ink)" strokeWidth={2} strokeDasharray="5 4" />
                <line x1={s.sx(avg)} x2={s.sx(avg)} y1={0} y2={s.H} stroke="var(--ink)" strokeWidth={3} />
                <text x={s.sx(TRUE_KG) + 4} y={14} fontSize={11} fill="var(--ink-soft)">true weight</text>
              </>
            );
          }}
        />
        <Side>
          <Range label="People in the crowd:" value={n} min={1} max={GUESSERS} onChange={setN} />
          <label className="flex items-center gap-2 text-sm font-semibold text-ink-soft">
            <input type="checkbox" checked={copy} onChange={(e) => setCopy(e.target.checked)} className="size-4 accent-[var(--ink)]" />
            Everyone listens to the same loud expert
          </label>
          <Readout
            items={[
              { label: "A typical person is off by", value: `${typical.toFixed(0)} kg` },
              { label: "The crowd’s average is off by", value: `${Math.abs(avg - TRUE_KG).toFixed(0)} kg` },
            ]}
          />
          <Story>
            {copy
              ? "Everyone leans the same way, so their errors don’t cancel. A bigger crowd just repeats the same mistake more confidently."
              : n === 1
                ? "One person on their own is usually well off."
                : "Some guess high, some low. Averaged, the errors cancel, and the crowd beats nearly every individual."}
          </Story>
        </Side>
      </Split>
    </ExplainFigure>
  );
}

/* ------------------------------------------------------------------ 2 */

const MAXT = 60;

function grow(randomise: boolean): State[] {
  let s = algo.init({ ...DEFAULTS, bootstrap: randomise, randomFeature: randomise });
  const out = [s];
  for (let i = 0; i < MAXT; i++) {
    s = algo.step(s);
    out.push(s);
  }
  return out;
}

/** Add trees and watch the vote smooth out; compare with a forest of identical trees. */
export function ForestVote() {
  const [t, setT] = useState(1);
  const [randomise, setRandomise] = useState(true);
  const states = useMemo(() => grow(randomise), [randomise]);
  const s = states[t];
  const predict = useCallback((x: number, y: number) => forestProb(s.trees, x, y), [s]);
  const marks = [1, 2, 5, 10, 20, 40, 60];
  return (
    <ExplainFigure title="A forest votes" tryThis="Start with 1 tree, then add more. Then untick ‘make every tree different’ and add trees again.">
      <div className="grid grid-cols-4 gap-2">
        {[0, 1, 2, 3].map((i) => (
          <div key={i} className="min-w-0">
            <DecisionBoundary predict={(x, y) => predictTree(states[MAXT].trees[i], x, y)} points={[]} resolution={36} label={`Tree ${i + 1} on its own`} />
            <p className="mt-1 text-center text-xs text-ink-faint">tree {i + 1}</p>
          </div>
        ))}
      </div>
      <div className="mt-4">
        <Split>
          <DecisionBoundary predict={predict} points={s.train} resolution={60} label={`Forest of ${t} trees, shaded by the share of votes`} />
          <Side>
            <Range label="Trees in the forest:" value={t} min={1} max={MAXT} onChange={setT} />
            <label className="flex items-center gap-2 text-sm font-semibold text-ink-soft">
              <input type="checkbox" checked={randomise} onChange={(e) => setRandomise(e.target.checked)} className="size-4 accent-[var(--ink)]" />
              Make every tree different (random rows + random questions)
            </label>
            <Readout
              items={[
                { label: "One deep tree, on new data", value: `${(s.singleTreeAcc * 100).toFixed(0)}%` },
                { label: `Forest of ${t}, on new data`, value: `${(s.testAcc * 100).toFixed(0)}%` },
              ]}
            />
            <Bars values={marks.map((m) => states[m].testAcc * 100)} labels={marks.map(String)} highlight={marks.indexOf(t)} format={(v) => v.toFixed(0)} caption="% right on new data, by number of trees" height={5} />
            <Story>
              {randomise
                ? "Each tree on its own (top row) is jagged and overconfident, in different places. Their vote is smooth, and better than any of them."
                : "Same data and same questions: every tree is an identical copy. Adding copies changes nothing; diversity is the whole trick."}
            </Story>
          </Side>
        </Split>
      </div>
    </ExplainFigure>
  );
}

/* ------------------------------------------------------------------ 3 */

/** Draw 20 tickets with replacement: some repeat, about a third are left out. */
export function BootstrapBag() {
  const [seed, setSeed] = useState(3);
  const counts = useMemo(() => {
    const rng = createRng(seed);
    const c = new Array(20).fill(0);
    for (let i = 0; i < 20; i++) c[rng.int(20)]++;
    return c;
  }, [seed]);
  const left = counts.filter((c) => c === 0).length;
  return (
    <ExplainFigure title="Each tree gets its own bag of examples" tryThis="Draw several bags. Count the left-out tickets each time.">
      <div className="grid grid-cols-10 gap-1.5 sm:grid-cols-20">
        {counts.map((c, i) => (
          <div
            key={i}
            className="flex aspect-square flex-col items-center justify-center rounded-[3px] border text-xs"
            style={{ borderColor: c ? "var(--ink)" : "var(--rule)", background: c ? "var(--paper-raised)" : "transparent", color: c ? "var(--ink)" : "var(--ink-faint)" }}
          >
            <span className="num font-semibold">{i + 1}</span>
            <span className="num text-[10px]">{c ? `×${c}` : "out"}</span>
          </div>
        ))}
      </div>
      <div className="mt-3 flex flex-wrap items-center justify-between gap-3">
        <p className="text-sm text-ink-soft">
          20 draws from 20 examples, putting each one back after drawing. <b className="text-ink">{left}</b> examples never got picked: they are this tree’s “out-of-bag” test set.
        </p>
        <button type="button" className="btn btn-primary" onClick={() => setSeed(seed + 1)}>
          Draw a new bag
        </button>
      </div>
    </ExplainFigure>
  );
}
