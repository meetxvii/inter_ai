"use client";

/**
 * Mini-interactives for explain.mdx: REINFORCE on a three-option choice (sales
 * openers with hidden success rates), with and without a baseline, then the
 * page's REINFORCE agent on the gridworld with its move probabilities.
 */
import { useState } from "react";
import { ExplainFigure } from "@/components/explain/ExplainFigure";
import { HBars, Readout, Side, Split, Story } from "@/components/explain/widgets";
import { GridWorldView } from "@/components/viz/GridWorldView";
import { SeriesChart } from "@/components/viz/SeriesChart";
import { createRng } from "@/lib/engine/random";
import { trailToArray } from "@/lib/engine/trail";
import { DEFAULTS, type State, algo, softmax } from "./algo";

/* ------------------------------------------------------------------ 1 */

const OPENERS = [
  { name: "Opener A", rate: 0.3 },
  { name: "Opener B", rate: 0.5 },
  { name: "Opener C", rate: 0.7 },
];
const LR = 0.4;

interface Bandit {
  prefs: number[];
  rounds: number;
  wins: number;
  avg: number;
  last: { a: number; r: number } | null;
  seed: number;
}
const fresh = (seed = 1): Bandit => ({ prefs: [0, 0, 0], rounds: 0, wins: 0, avg: 0, last: null, seed });

function play(b: Bandit, n: number, baseline: boolean): Bandit {
  let cur = b;
  for (let k = 0; k < n; k++) {
    const rng = createRng(cur.seed * 9973 + cur.rounds);
    const probs = softmax(cur.prefs);
    let u = rng.next();
    let a = 0;
    while (a < 2 && u > probs[a]) u -= probs[a++];
    const r = rng.next() < OPENERS[a].rate ? 1 : 0;
    const base = baseline ? cur.avg : 0;
    const prefs = cur.prefs.map((p, i) => p + LR * (r - base) * ((i === a ? 1 : 0) - probs[i]));
    const rounds = cur.rounds + 1;
    cur = { prefs, rounds, wins: cur.wins + r, avg: cur.rounds === 0 ? r : 0.9 * cur.avg + 0.1 * r, last: { a, r }, seed: cur.seed };
  }
  return cur;
}

/** Each sale nudges the chosen opener's probability up; each failure (relative to average) nudges it down. */
export function DoMoreOfWhatWorked() {
  const [b, setB] = useState<Bandit>(() => fresh());
  const [baseline, setBaseline] = useState(true);
  const probs = softmax(b.prefs);
  return (
    <ExplainFigure title="Three ways to open a sales call" tryThis="Play 20 rounds at a time until one opener dominates. Then reset, untick the baseline, and compare how fast it settles.">
      <Split ratio="1fr_1fr">
        <Side>
          <p className="text-sm font-semibold">How likely the agent is to use each opener</p>
          <HBars rows={OPENERS.map((o, i) => ({ label: o.name, value: probs[i], bold: b.last?.a === i }))} max={1} format={(v) => `${(v * 100).toFixed(0)}%`} />
          <div className="flex flex-wrap gap-2">
            <button type="button" className="btn" onClick={() => setB(play(b, 1, baseline))}>
              One call
            </button>
            <button type="button" className="btn btn-primary" onClick={() => setB(play(b, 20, baseline))}>
              20 calls
            </button>
            <button type="button" className="btn" onClick={() => setB(fresh(b.seed + 1))}>
              Reset
            </button>
          </div>
          <label className="flex items-center gap-2 text-sm font-semibold text-ink-soft">
            <input type="checkbox" checked={baseline} onChange={(e) => setBaseline(e.target.checked)} className="size-4 accent-[var(--ink)]" />
            Compare each result with the recent average (baseline)
          </label>
        </Side>
        <Side>
          <Readout items={[{ label: "Calls", value: String(b.rounds) }, { label: "Sales", value: b.rounds ? `${b.wins} (${((b.wins / b.rounds) * 100).toFixed(0)}%)` : "—" }]} />
          <Story minLines={7}>
            {!b.last
              ? "The agent doesn’t know the openers’ success rates (30%, 50% and 70%, hidden from it). It starts by using each one a third of the time."
              : `Last call: ${OPENERS[b.last.a].name}, ${b.last.r ? "sale!" : "no sale"}. ${
                  baseline
                    ? b.last.r
                      ? "Better than the recent average, so that opener’s probability goes up."
                      : "Worse than the recent average, so that opener’s probability goes down."
                    : b.last.r
                      ? "A reward of 1, so that opener’s probability goes up."
                      : "A reward of 0: without a baseline, nothing is learned from a failure."
                }`}
          </Story>
        </Side>
      </Split>
    </ExplainFigure>
  );
}

/* ------------------------------------------------------------------ 2 */

const runEpisodes = (s: State, n: number) => {
  let cur = s;
  for (let i = 0; i < n && !algo.isDone!(cur); i++) cur = algo.step(cur);
  return cur;
};

/** REINFORCE in the gridworld: arrow lengths are move probabilities. */
export function PolicyInTheGrid() {
  const [s, setS] = useState<State>(() => algo.init(DEFAULTS));
  const probs = s.theta.map((t) => softmax(t));
  const trail = trailToArray(s.trail);
  // Smooth returns for the chart (running average over 20 episodes).
  const smooth = trail.map((t, i) => {
    const w = trail.slice(Math.max(0, i - 19), i + 1);
    return { x: t.episode, y: w.reduce((a, b) => a + b.ret, 0) / w.length };
  });
  return (
    <ExplainFigure title="Learning a policy in the gridworld" tryThis="Run 50 episodes at a time. Watch the arrows: each square’s probabilities shift toward moves that led to the goal.">
      <Split ratio="1.2fr_1fr">
        <div className="min-w-0">
          <GridWorldView grid={s.grid} probs={probs} path={s.lastPath} label={`Policy after ${s.episode} episodes; arrow length is the probability of each move`} />
          <p className="mt-2 text-xs text-ink-faint">Arrow length = probability of each move. The line is the last episode’s path.</p>
        </div>
        <Side>
          <div className="flex flex-wrap gap-2">
            <button type="button" className="btn" onClick={() => setS(runEpisodes(s, 1))}>
              One episode
            </button>
            <button type="button" className="btn btn-primary" onClick={() => setS(runEpisodes(s, 50))}>
              +50 episodes
            </button>
            <button type="button" className="btn" onClick={() => setS(algo.init(DEFAULTS))}>
              Reset
            </button>
          </div>
          <Readout items={[{ label: "Episodes", value: String(s.episode) }, { label: "Last episode’s reward", value: s.episode ? s.lastReturn.toFixed(2) : "—" }]} />
          {smooth.length > 1 && <SeriesChart series={[{ label: "reward per episode (average of last 20)", data: smooth }]} yRange={[-1.5, 1]} xLabel="episodes →" label="Average reward per episode over training" />}
          <Story minLines={4}>
            {s.episode < 20
              ? "At first every move is equally likely, so the agent staggers around. Episodes that happen to reach the goal make their moves more likely; episodes that hit the pit make theirs less likely."
              : "The probabilities have shifted: the policy now mostly heads for the goal, but keeps some randomness, which is how it keeps exploring."}
          </Story>
        </Side>
      </Split>
    </ExplainFigure>
  );
}
