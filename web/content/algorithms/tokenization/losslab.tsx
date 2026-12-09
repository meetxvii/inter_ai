"use client";

import { useMemo, useState } from "react";
import { LabFrame, LossMatrix, f2, int, pct, type MatrixCol } from "@/components/losslab/common";
import { Note } from "@/components/viz/Controls";
import { END, encode } from "@/lib/llm/bpe";
import { BUDGETS, HELD_OUT, TRAIN_TEXT, scoreBudget, trainTo } from "./labdata";

const COLS: MatrixCol[] = [
  { id: "vocab", label: "Vocab size", better: "low", fmt: int, title: "Embedding-table rows the model must learn and store" },
  { id: "train", label: "Training text (tokens)", better: "low", fmt: int, title: "Sequence length of the training paragraph" },
  { id: "held", label: "Held-out text (tokens)", better: "low", fmt: int, title: "Sequence length of text the tokenizer never saw" },
  { id: "cpt", label: "Chars / token (held-out)", better: "high", fmt: f2 },
  { id: "single", label: "Single-char tokens (held-out)", better: "low", fmt: pct, title: "Share of held-out tokens with no learned piece" },
];

/** Loss lab: the "loss" is the merge budget (vocabulary size). Bigger vocabularies shorten sequences but cost embedding rows. */
export default function LossLab() {
  const [selected, setSelected] = useState(String(BUDGETS[3]));
  const scores = useMemo(() => BUDGETS.map(scoreBudget), []);
  const n = Number(selected);
  const tokens = useMemo(() => encode(HELD_OUT, trainTo(TRAIN_TEXT, n).merges), [n]);

  return (
    <LabFrame
      title="One corpus, six vocabulary sizes"
      subtitle="Train BPE on the same short paragraph with a growing merge budget, then tokenise text it has never seen. Every merge adds one vocabulary row and shortens sequences. The last row stops early because no pair repeats any more."
    >
      <div data-tutor-region="Tokenizer vocabulary-size loss lab" className="flex flex-col gap-5">
        <LossMatrix
          rowHeader="Merge budget"
          rows={scores.map((s, i) => ({ id: String(BUDGETS[i]), label: BUDGETS[i] === s.merges ? `${s.merges} merges` : `${BUDGETS[i]} (stops at ${s.merges})` }))}
          cols={COLS}
          values={scores.map((s) => [s.vocab, s.trainTokens, s.heldTokens, s.heldCharsPerToken, s.heldSingleChar])}
          selected={selected}
          onSelect={setSelected}
          caption="Click a row to see the held-out text tokenised"
        />
        <div>
          <h4 className="rail-heading">“{HELD_OUT}” with {scores[BUDGETS.indexOf(n as (typeof BUDGETS)[number])].merges} merges</h4>
          <div className="flex flex-wrap gap-1">
            {tokens.map((t, i) => (
              <span key={i} className="inline-block rounded border border-rule px-1.5 py-0.5 font-mono text-sm">
                {t.replaceAll(END, "·")}
              </span>
            ))}
          </div>
        </div>
        <Note>Training text shrinks faster than held-out text because the merges were learned from it. The unseen number 2026 never merges at all: numbers are why models read digits badly.</Note>
      </div>
    </LabFrame>
  );
}
