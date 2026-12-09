"use client";

import { useMemo } from "react";
import { LabFrame, LossMatrix, type MatrixCol } from "@/components/losslab/common";
import { Note } from "@/components/viz/Controls";
import { BUDGET, GEN, POLICIES, SHARED, USER, scorePolicy } from "./labdata";

const KIB = 1024;
const fmtKiB = (v: number) => (Number.isFinite(v) ? `${(v / KIB).toFixed(0)} KiB` : "–");
const fmtInt = (v: number) => (Number.isFinite(v) ? Math.round(v).toLocaleString("en-US") : "–");
const fmtM = (v: number) => (v >= 10 ? v.toFixed(1) : v.toFixed(2));

const COLS: MatrixCol[] = [
  { id: "processed", label: "Tokens computed", better: "low", fmt: fmtInt, title: "Tokens run through the network for one request" },
  { id: "pairs", label: "Attention pairs (M)", better: "low", fmt: fmtM, title: "Query-key pairs scored, in millions" },
  { id: "bpt", label: "KV per token", better: "low", fmt: fmtKiB, title: "Cache bytes stored per token across all layers" },
  { id: "capacity", label: "Requests in 20 GiB", better: "high", fmt: fmtInt, title: "Concurrent requests whose KV cache fits in the budget" },
];

/** Loss lab: the "loss" is the serving policy. One request, five ways to serve it. */
export default function LossLab() {
  const scores = useMemo(() => POLICIES.map(scorePolicy), []);
  return (
    <LabFrame
      title="One request, five serving policies"
      subtitle={`A ${SHARED}-token shared system prompt, a ${USER}-token user message, then ${GEN} generated tokens, on a 7B-class model with a ${BUDGET / 1024 ** 3} GiB cache budget. Each row adds one idea to the row above.`}
    >
      <div data-tutor-region="Inference serving-policy loss lab" className="flex flex-col gap-4">
        <LossMatrix
          rowHeader="Serving policy"
          rows={POLICIES.map((p) => ({ id: p.id, label: p.label }))}
          cols={COLS}
          values={scores.map((s) => [s.processed, s.pairsM, s.bytesPerToken, s.capacity])}
        />
        <Note>
          The cache turns quadratic recomputation into one new position per step. It then moves the bottleneck from compute to memory, which is why GQA, quantised KV values and prefix sharing all attack bytes, not FLOPs.
        </Note>
      </div>
    </LabFrame>
  );
}
