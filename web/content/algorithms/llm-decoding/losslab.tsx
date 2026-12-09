"use client";

import { useMemo, useState } from "react";
import { LabFrame, LossMatrix, f2, pct, type MatrixCol } from "@/components/losslab/common";
import { Note } from "@/components/viz/Controls";
import { LENGTH, SAMPLERS, SEEDS, sampleText, scoreSampler } from "./labdata";

const COLS: MatrixCol[] = [
  { id: "ppl", label: "Perplexity", better: "none", fmt: f2, title: "How surprising the text is to the model itself. Low is not automatically good: repetition is unsurprising" },
  { id: "d2", label: "Distinct bigrams", better: "high", fmt: pct, title: "Unique word pairs / pairs. 100% = never repeats a pair" },
  { id: "r3", label: "Repeated 3-grams", better: "low", fmt: pct, title: "Share of 3-word runs that already appeared earlier in the same text" },
];

/** Loss lab: the "loss" is the decoding rule. Same model, same prompt, six samplers, scored on surprise, diversity and repetition. */
export default function LossLab() {
  const [selected, setSelected] = useState("greedy");
  const scores = useMemo(() => SAMPLERS.map((s) => scoreSampler(s.settings)), []);
  const sampler = SAMPLERS.find((s) => s.id === selected)!;
  const samples = useMemo(() => [1, 2, 3].map((seed) => sampleText(sampler.settings, seed)), [sampler]);

  return (
    <LabFrame
      title="One model, six decoding rules"
      subtitle={`The same toy language model starts from “the” and writes ${LENGTH} tokens, ${SEEDS} times per rule. Perplexity is measured under the model's own unshaped distribution.`}
    >
      <div data-tutor-region="Decoding loss lab" className="flex flex-col gap-5">
        <LossMatrix
          rowHeader="Decoding rule"
          rows={SAMPLERS.map((s) => ({ id: s.id, label: s.label }))}
          cols={COLS}
          values={scores.map((s) => [s.perplexity, s.distinct2, s.repeat3])}
          selected={selected}
          onSelect={setSelected}
          caption="Click a row to read three samples"
        />
        <div>
          <h4 className="rail-heading">Samples: {sampler.label}</h4>
          <ul className="flex flex-col gap-1 text-sm">
            {samples.map((t, i) => (
              <li key={i} className="border-t border-rule py-1 font-mono text-xs">{t}</li>
            ))}
          </ul>
        </div>
        <Note>No single column is the goal. Perplexity rewards the safest text, so greedy decoding looks fine on it while being useless to read. Diversity alone rewards noise. You pick the rule by looking at samples and the task.</Note>
      </div>
    </LabFrame>
  );
}
