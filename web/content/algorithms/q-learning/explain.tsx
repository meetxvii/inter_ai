"use client";

/**
 * Mini-interactives for explain.mdx: an agent learning the cliff walk by trial
 * and error (Q-values as shading, greedy moves as arrows), and the
 * explore/exploit dilemma with two restaurants.
 */
import { useMemo, useState } from "react";
import { ExplainFigure } from "@/components/explain/ExplainFigure";
import { HBars, Range, Readout, Side, Split, Story } from "@/components/explain/widgets";
import { GridWorldView } from "@/components/viz/GridWorldView";
import { createRng } from "@/lib/engine/random";
import { trailToArray } from "@/lib/engine/trail";
import { DEFAULTS, type State, algo, greedy } from "./algo";

/* ------------------------------------------------------------------ 1 */

const runSteps = (s: State, n: number) => {
  let cur = s;
  for (let i = 0; i < n && !algo.isDone!(cur); i++) cur = algo.step(cur);
  return cur;
};
const runEpisodes = (s: State, n: number) => {
  let cur = s;
  const target = cur.episode + n;
  while (cur.episode < target && !algo.isDone!(cur)) cur = algo.step(cur);
  return cur;
};

/** Watch the agent stumble, fall, and learn the cliff walk. */
export function CliffLearner() {
  const [s, setS] = useState<State>(() => algo.init(DEFAULTS));
  const rets = trailToArray(s.trail).map((t) => t.ret);
  const falls = rets.filter((r) => r < -0.5).length;
  const last = rets.length ? rets[rets.length - 1] : null;
  const values = s.Q.map((q, i) => (s.visited[i] ? Math.max(...q) : 0));
  return (
    <ExplainFigure title="Learning the cliff walk by trial and error" tryThis="Take single steps first, then whole episodes, then 50 at a time. Watch the arrows along the cliff edge.">
      <Split ratio="1.2fr_1fr">
        <div className="min-w-0">
          <GridWorldView grid={s.grid} values={values} policy={greedy(s)} agent={s.agent} path={s.path} label={`Q-learning on the cliff walk after ${s.episode} episodes`} />
          <p className="mt-2 text-xs text-ink-faint">Bottom row: the start, the cliff (“pit −1”: fall in and you start again) and the goal (+1). Each step costs a little. Shading: the best value the agent has learned for each square; arrows: its current favourite move.</p>
        </div>
        <Side>
          <div className="flex flex-wrap gap-2">
            <button type="button" className="btn" onClick={() => setS(runSteps(s, 1))}>
              One step
            </button>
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
          <Readout
            items={[
              { label: "Episodes", value: String(s.episode) },
              { label: "Fell off the cliff", value: String(falls) },
              { label: "Last episode’s total reward", value: last === null ? "—" : last.toFixed(2) },
            ]}
          />
          <Story minLines={7}>
            {s.episode === 0
              ? "The agent knows nothing: every move looks equally good. It wanders, bumps into edges and, sooner or later, falls off the cliff or stumbles on the goal. Every step updates one number: how good that move was from that square."
              : s.episode < 30
                ? "News of the goal is spreading backwards, one square per visit: squares near G learn first that heading right pays. Squares on the edge learn that ‘down’ is a disaster."
                : "The arrows now trace the shortest route, right along the cliff edge. The agent still occasionally explores a random move (10% of the time) and falls, which is the price of exploring."}
          </Story>
        </Side>
      </Split>
    </ExplainFigure>
  );
}

/* ------------------------------------------------------------------ 2 */

const NIGHTS = 100;
const SPOTS = [
  { name: "Your usual place", mean: 6, sd: 1 },
  { name: "The new place", mean: 8, sd: 2 },
];

/** ε-greedy choice between two restaurants: estimates start at 0, the usual place is tried first. */
export function ExploreOrExploit() {
  const [eps, setEps] = useState(0);
  const [seed, setSeed] = useState(1);
  const sim = useMemo(() => {
    const rng = createRng(seed * 101);
    const est = [0, 0];
    const visits = [0, 0];
    let total = 0;
    for (let n = 0; n < NIGHTS; n++) {
      const explore = rng.next() < eps;
      const a = explore ? rng.int(2) : est[1] > est[0] ? 1 : 0;
      const score = SPOTS[a].mean + SPOTS[a].sd * rng.normal();
      visits[a]++;
      est[a] += (score - est[a]) / visits[a];
      total += score;
    }
    return { est, visits, avg: total / NIGHTS };
  }, [eps, seed]);
  return (
    <ExplainFigure title="Your usual restaurant, or the new one?" tryThis="With exploration at 0, does the new place ever get a chance? Try 0.1 and 0.5, and a few different runs.">
      <Split ratio="1fr_1fr">
        <Side>
          <Range label="Exploration (ε): chance of trying a random place" value={eps} min={0} max={0.6} step={0.05} onChange={setEps} format={(v) => `${(v * 100).toFixed(0)}%`} />
          <button type="button" className="btn self-start" onClick={() => setSeed(seed + 1)}>
            Another 100 nights
          </button>
          <div>
            <p className="mb-1 text-sm font-semibold">Nights spent at each</p>
            <HBars rows={SPOTS.map((sp, i) => ({ label: sp.name, value: sim.visits[i] }))} max={NIGHTS} format={(v) => String(v)} />
          </div>
        </Side>
        <Side>
          <Readout
            items={[
              { label: "What you think the new place scores", value: sim.visits[1] ? sim.est[1].toFixed(1) : "never tried" },
              { label: "Average enjoyment per night", value: `${sim.avg.toFixed(1)} / 10` },
            ]}
          />
          <Story minLines={7}>
            {eps === 0
              ? "Never exploring, you go to your usual place on night one, enjoy it, and from then on it always looks better than the untried new place. You never find out the new place is better."
              : eps >= 0.4
                ? "Lots of exploring: you certainly discover the better place, but keep wasting nights on random picks. Average enjoyment suffers."
                : "A little exploring is enough to discover the new place is better, and you spend most nights there."}
          </Story>
        </Side>
      </Split>
    </ExplainFigure>
  );
}
