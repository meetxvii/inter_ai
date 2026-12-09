"use client";

import { useMemo, useState } from "react";
import { LabFrame, LossMatrix, f2, pct, type MatrixCol } from "@/components/losslab/common";
import { Note } from "@/components/viz/Controls";
import { REPLIES } from "@/lib/llm/alignment";
import { OBJECTIVES, scoreObjective } from "./labdata";

const f3 = (v: number) => v.toFixed(3);
const COLS: MatrixCol[] = [
  { id: "reward", label: "Expected reward", better: "high", fmt: f2, title: "Average reward of a sampled reply, under the true reward" },
  { id: "kl", label: "KL to SFT (nats)", better: "low", fmt: f3, title: "How far the policy moved from the SFT model" },
  { id: "entropy", label: "Entropy (nats)", better: "none", fmt: f3, title: "Diversity of replies. 0 = always the same reply" },
  { id: "win", label: "Win rate vs SFT", better: "high", fmt: pct, title: "Chance a sample beats an independent SFT sample on reward" },
  { id: "bad", label: "Bad-reply mass", better: "low", fmt: pct, title: "Probability of a reply with negative reward" },
];

/** Loss lab: one SFT model, five ways to optimise it. The tension is reward gained versus distance from the reference. */
export default function LossLab() {
  const [selected, setSelected] = useState("dpo-05");
  const results = useMemo(() => OBJECTIVES.map(scoreObjective), []);
  const chosen = results[OBJECTIVES.findIndex((o) => o.id === selected)];

  return (
    <LabFrame
      title="One SFT model, five objectives"
      subtitle="The same six-reply policy, starting from the SFT model. DPO rows are trained by gradient descent on all 15 preference pairs; the last row ignores the reference entirely."
    >
      <div data-tutor-region="Alignment objective loss lab" className="flex flex-col gap-5">
        <LossMatrix
          rowHeader="Objective"
          rows={OBJECTIVES.map((o) => ({ id: o.id, label: o.label }))}
          cols={COLS}
          values={results.map((r) => [r.score.reward, r.score.kl, r.score.entropy, r.score.winVsSft, r.score.badMass])}
          selected={selected}
          onSelect={setSelected}
          caption="Click a row to see its reply distribution"
        />
        <ul className="flex flex-col gap-1" aria-label="Reply distribution of the selected objective">
          {REPLIES.map((r, i) => (
            <li key={r.text} className="grid grid-cols-[10rem_minmax(0,1fr)_3rem] items-center gap-2 text-sm">
              <span className="truncate">{r.text}</span>
              <span className="block h-3 rounded-sm bg-[var(--ink-soft)]" style={{ width: `${chosen.policy[i] * 100}%`, minWidth: 2 }} />
              <span className="num text-right text-xs text-ink-soft">{(chosen.policy[i] * 100).toFixed(1)}%</span>
            </li>
          ))}
        </ul>
        <Note>Reward is only a proxy. A policy that chases it with nothing holding it back ends up repeating one reply: more reward, no diversity, and a large step away from the model that was trained on real text.</Note>
      </div>
    </LabFrame>
  );
}
