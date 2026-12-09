"use client";

import { useMemo, useState } from "react";
import { LabFrame, LossMatrix, f2, pct, type MatrixCol } from "@/components/losslab/common";
import { Note, Slider } from "@/components/viz/Controls";
import { DEFAULT_ASSUMPTIONS, POLICIES, effectiveRate, scorePolicy } from "./labdata";

const pct1 = (v: number) => (v === 0 ? "0%" : v < 0.001 ? "<0.1%" : pct(v));
const pct2 = (v: number) => `${(v * 100).toFixed(2)}%`;
const COLS: MatrixCol[] = [
  { id: "valid", label: "Valid output", better: "high", fmt: pct2, title: "Probability the caller ends up holding a valid object" },
  { id: "silent", label: "Silent bad output", better: "low", fmt: pct1, title: "Bad output that nothing detects" },
  { id: "loud", label: "Detected failure", better: "none", fmt: pct1, title: "Failures that surface as errors. Informational: detected is better than silent, but zero is best" },
  { id: "calls", label: "Model calls", better: "low", fmt: (v) => v.toFixed(3) },
  { id: "tokens", label: "Input + output tokens", better: "low", fmt: (v) => Math.round(v).toLocaleString("en-US"), title: "Expected tokens; retries re-send the failed reply and the feedback" },
];

/** Loss lab: the "loss" is the output-handling policy. You set how often one raw attempt is valid; the rest is exact. */
export default function LossLab() {
  const [p, setP] = useState(DEFAULT_ASSUMPTIONS.p);
  const [cosmetic, setCosmetic] = useState(DEFAULT_ASSUMPTIONS.cosmetic);
  const a = useMemo(() => ({ p, cosmetic }), [p, cosmetic]);
  const rows = useMemo(() => POLICIES.map((pol) => scorePolicy(pol, a)), [a]);

  return (
    <LabFrame
      title="Six ways to handle a model's JSON"
      subtitle="You supply two numbers you should measure on your own prompts; everything else follows exactly. Per-attempt validity is not a property of any particular model here."
    >
      <div data-tutor-region="Structured-output policy loss lab" className="flex flex-col gap-5">
        <div className="grid gap-4 sm:grid-cols-2">
          <Slider label="Chance one raw attempt is valid" value={p} min={0.5} max={0.99} step={0.01} format={(v) => `${Math.round(v * 100)}%`} onChange={setP} />
          <Slider label="Share of failures that are cosmetic (fences, prose)" value={cosmetic} min={0} max={1} step={0.05} format={(v) => `${Math.round(v * 100)}%`} onChange={setCosmetic} />
        </div>
        <LossMatrix
          rowHeader="Policy"
          rows={POLICIES.map((pol) => ({ id: pol.id, label: pol.label }))}
          cols={COLS}
          values={rows.map((r) => [r.valid, r.silent, r.loud, r.calls, r.tokens])}
          caption={`Tolerant parsing lifts the per-attempt rate from ${Math.round(p * 100)}% to ${(effectiveRate(POLICIES[4], a) * 100).toFixed(0)}%`}
        />
        <Note>
          Constrained decoding makes the <em>structure</em> valid by construction. It cannot make the <em>values</em> right: a well-formed object can still contain the wrong age. Validate meaning, not just shape. ({f2(rows[5].calls)} call, always.)
        </Note>
      </div>
    </LabFrame>
  );
}
