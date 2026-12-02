"use client";

/**
 * Mini-interactives for explain.mdx: values spreading out from the goal sweep
 * by sweep, how patience (γ), slipperiness and the cost of each step change
 * the best plan, and discounting as "a reward later is worth less".
 * Values: blue positive, orange negative (GridWorldView's convention).
 */
import { useMemo, useState } from "react";
import { ExplainFigure } from "@/components/explain/ExplainFigure";
import { Bars, Range, Readout, Side, Split, Story } from "@/components/explain/widgets";
import { GridWorldView } from "@/components/viz/GridWorldView";
import { startState } from "@/lib/rl/gridworld";
import { DEFAULTS, type Params, type State, algo, greedyPolicy } from "./algo";

function sweeps(params: Params, max = 40): State[] {
  let s = algo.init(params);
  const out = [s];
  for (let i = 0; i < max && !algo.isDone!(s); i++) {
    s = algo.step(s);
    out.push(s);
  }
  return out;
}

/* ------------------------------------------------------------------ 1 */

/** Bellman sweeps: each sweep, every square looks one step ahead. */
export function ValuesSpreadOut() {
  const states = useMemo(() => sweeps(DEFAULTS), []);
  const [k, setK] = useState(1);
  const s = states[Math.min(k, states.length - 1)];
  const policy = greedyPolicy(s.grid, s.V, s.params.slip, s.params.gamma);
  return (
    <ExplainFigure title="Values spreading out from the goal" tryThis="Step through the first few sweeps one at a time and watch the value ripple outward from the +1 square.">
      <Split ratio="1.2fr_1fr">
        <GridWorldView grid={s.grid} values={s.V} policy={k > 0 ? policy : undefined} label={`Gridworld values after ${s.sweep} sweeps`} />
        <Side>
          <Range label="Sweeps:" value={k} min={0} max={states.length - 1} onChange={setK} />
          <Readout items={[{ label: "Value of the start square", value: s.V[startState(s.grid)].toFixed(2) }, { label: "Biggest change this sweep", value: Number.isFinite(s.delta) ? s.delta.toFixed(4) : "—" }]} />
          <Story minLines={7}>
            {s.sweep === 0
              ? "Before any sweeps, nothing is known: every square is worth 0. G is the goal (+1), X is a pit (−1), the black square is a wall, S is the start."
              : s.sweep <= 3
                ? "Each sweep, every square asks: “if I take my best move, what do I expect to get next, plus the (discounted) value of where I land?” The squares next to the goal learn first; the news travels one square per sweep."
                : algo.isDone!(s)
                  ? "Converged: another sweep would change nothing (noticeably). The arrows now point along the best plan from every square."
                  : "The values are settling. The arrows already show a sensible route; later sweeps only fine-tune the numbers."}
          </Story>
        </Side>
      </Split>
    </ExplainFigure>
  );
}

/* ------------------------------------------------------------------ 2 */

/** Change the world's rules and see the best plan change. */
export function WhatChangesThePlan() {
  const [gamma, setGamma] = useState(0.9);
  const [slip, setSlip] = useState(0.2);
  const [cost, setCost] = useState(-0.04);
  const s = useMemo(() => {
    const st = sweeps({ ...DEFAULTS, gamma, slip, stepCost: cost }, 500);
    return st[st.length - 1];
  }, [gamma, slip, cost]);
  const policy = greedyPolicy(s.grid, s.V, slip, gamma);
  // The square left of the pit (row 1, col 2) shows the risk-taking decision most clearly.
  const nearPit = policy[6];
  const story =
    cost <= -1
      ? "Every step hurts about as much as the pit. The best plan is to end the episode as fast as possible, even by jumping into the pit."
      : cost > 0
        ? "Every step now pays, so the agent is in no hurry to finish: from many squares it avoids both exits and wanders, collecting step rewards."
        : slip >= 0.3 && nearPit === 3
          ? "On slippery ground the square beside the pit points away from it (into the wall!): bumping the wall is safer than risking a slip into the pit."
          : "A balanced world: head for the goal by a reasonably safe route.";
  return (
    <ExplainFigure title="Same grid, different rules" tryThis="Try step cost −2 (painful life), then +0.1. Then set slipperiness to 0.5 and look at the square left of the pit.">
      <Split ratio="1.2fr_1fr">
        <GridWorldView grid={s.grid} values={s.V} policy={policy} label="Converged values and best actions for the chosen rules" />
        <Side>
          <Range label="Patience (discount γ):" value={gamma} min={0.5} max={0.99} step={0.01} onChange={setGamma} format={(v) => v.toFixed(2)} />
          <Range label="Slipperiness (chance of sliding sideways):" value={slip} min={0} max={0.6} step={0.05} onChange={setSlip} format={(v) => `${(v * 100).toFixed(0)}%`} />
          <Range label="Reward for every step:" value={cost} min={-2} max={0.1} step={0.02} onChange={setCost} format={(v) => v.toFixed(2)} />
          <Story minLines={4}>{story}</Story>
        </Side>
      </Split>
    </ExplainFigure>
  );
}

/* ------------------------------------------------------------------ 3 */

/** A reward k steps in the future is worth γ^k now. */
export function LaterIsWorthLess() {
  const [gamma, setGamma] = useState(0.9);
  const ks = Array.from({ length: 21 }, (_, k) => k);
  const vals = ks.map((k) => gamma ** k);
  const half = Math.log(0.5) / Math.log(gamma);
  return (
    <ExplainFigure title="A reward later is worth less than a reward now" tryThis="Compare γ = 0.5 (impatient), 0.9 and 0.99 (very patient).">
      <Split ratio="1.2fr_1fr">
        <Bars values={vals.map((v) => v * 100)} labels={ks.map((k) => (k % 5 === 0 ? String(k) : ""))} highlight={0} format={(v) => (v >= 10 ? v.toFixed(0) : "")} caption="What 100 points received k steps from now is worth today" />
        <Side>
          <Range label="Discount γ:" value={gamma} min={0.3} max={0.99} step={0.01} onChange={setGamma} format={(v) => v.toFixed(2)} />
          <Readout items={[{ label: "A reward loses half its worth after", value: `${half.toFixed(1)} steps` }]} />
          <Story>Like money: a payment today beats the same payment in a year. γ sets how quickly the future fades. Close to 1, the agent plans far ahead; small γ makes it short-sighted.</Story>
        </Side>
      </Split>
    </ExplainFigure>
  );
}
