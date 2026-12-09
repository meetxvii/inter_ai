"use client";

import { useMemo, useState } from "react";
import { LabFrame, LossMatrix, pct, int, type MatrixCol } from "@/components/losslab/common";
import { Note } from "@/components/viz/Controls";
import { REQUESTS, STYLES, route, scoreStyle, type StyleId } from "./router";

const COLS: MatrixCol[] = [
  { id: "accuracy", label: "Right call", better: "high", fmt: pct, title: "Share of requests where the router chose the expected tool (or correctly chose none)" },
  { id: "wrong", label: "Wrong tool", better: "low", fmt: pct, title: "A tool was called, but the wrong one" },
  { id: "missed", label: "Missed call", better: "low", fmt: pct, title: "No tool was called although one was needed" },
  { id: "tokens", label: "Schema tokens", better: "low", fmt: int, title: "Approximate tokens the three descriptions add to every request" },
];

/** Loss lab: one toy router, four ways of writing the same three tool descriptions. */
export default function LossLab() {
  const [selected, setSelected] = useState<StyleId>("vague");
  const scores = useMemo(() => STYLES.map((s) => scoreStyle(s.descriptions)), []);
  const style = STYLES.find((s) => s.id === selected)!;
  const routed = useMemo(() => REQUESTS.map((r) => ({ ...r, got: route(r.text, style.descriptions).tool })), [style]);

  return (
    <LabFrame
      title="Same tools, four ways to describe them"
      subtitle="A toy router picks the tool whose description shares the most words with the request. It is not an LLM, but it isolates one thing real models also depend on: whether the description covers how users actually ask."
    >
      <div data-tutor-region="Tool description loss lab" className="flex flex-col gap-5">
        <LossMatrix
          rowHeader="Description style"
          rows={STYLES.map((s) => ({ id: s.id, label: s.label }))}
          cols={COLS}
          values={scores.map((s) => [s.accuracy, s.wrongTool, s.missedCall, s.schemaTokens])}
          selected={selected}
          onSelect={(id) => setSelected(id as StyleId)}
          caption="Click a row to see each request routed"
        />
        <div>
          <h4 className="rail-heading">Descriptions in “{style.label}”</h4>
          <ul className="text-xs text-ink-soft">
            {Object.entries(style.descriptions).map(([name, d]) => (
              <li key={name}>
                <span className="font-semibold text-ink">{name}</span>: {d}
              </li>
            ))}
          </ul>
        </div>
        <table className="loss-matrix" aria-label={`Routing of ${REQUESTS.length} requests under the ${style.label} descriptions`}>
          <thead>
            <tr>
              <th scope="col">Request</th>
              <th scope="col">Expected</th>
              <th scope="col">Router chose</th>
            </tr>
          </thead>
          <tbody>
            {routed.map((r) => (
              <tr key={r.text}>
                <td>{r.text}</td>
                <td>{r.expected}</td>
                <td className={r.got === r.expected ? "" : "font-semibold text-bwd"}>
                  {r.got} {r.got === r.expected ? "✓" : "✗"}
                </td>
              </tr>
            ))}
          </tbody>
        </table>
        <Note>The word-overlap router cannot tell that “hot” means weather or “plus” means maths. A real model can, which is why its failures are subtler: it picks plausible-but-wrong tools when descriptions overlap, not just when they are empty.</Note>
      </div>
    </LabFrame>
  );
}
