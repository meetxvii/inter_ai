"use client";

/**
 * Mini-interactives for explain.mdx: one LSTM step with hand-set gates, and
 * storing a value for 40 steps in a plain RNN vs an LSTM vs a GRU.
 */
import { useState } from "react";
import { ExplainFigure } from "@/components/explain/ExplainFigure";
import { Choice, DataPlot, Range, Readout, Side, Split, Story } from "@/components/explain/widgets";
import { runGru, runLstm, runScalarRnn } from "@/lib/ml/recurrent";

/* ------------------------------------------------------------------ 1 */

/** Operate the three gates of one LSTM cell by hand. */
export function GateControls() {
  const [cPrev, setCPrev] = useState(0.8);
  const [f, setF] = useState(1);
  const [i, setI] = useState(0);
  const [g, setG] = useState(-0.6);
  const [o, setO] = useState(1);
  const c = f * cPrev + i * g;
  const h = o * Math.tanh(c);
  const pct = (v: number) => `${(v * 100).toFixed(0)}%`;
  const preset = (p: "keep" | "replace" | "add" | "hide") => {
    if (p === "keep") { setF(1); setI(0); setO(1); }
    if (p === "replace") { setF(0); setI(1); setO(1); }
    if (p === "add") { setF(1); setI(1); setO(1); }
    if (p === "hide") { setF(1); setI(0); setO(0); }
  };
  return (
    <ExplainFigure title="One LSTM step, with you operating the gates" tryThis="Try the four presets, then make your own: how would you make the cell slowly forget?">
      <div className="mb-3 flex flex-wrap gap-2">
        {(["keep", "replace", "add", "hide"] as const).map((p) => (
          <button key={p} type="button" className="btn" onClick={() => preset(p)}>
            {p === "keep" ? "Keep memory" : p === "replace" ? "Replace memory" : p === "add" ? "Add to memory" : "Remember but stay quiet"}
          </button>
        ))}
      </div>
      <Split ratio="1fr_1fr">
        <Side>
          <Range label="Memory coming in (cell):" value={cPrev} min={-1} max={1} step={0.1} onChange={setCPrev} format={(v) => v.toFixed(1)} />
          <Range label="New information (candidate):" value={g} min={-1} max={1} step={0.1} onChange={setG} format={(v) => v.toFixed(1)} />
          <Range label="Forget gate: how much old memory to keep" value={f} min={0} max={1} step={0.05} onChange={setF} format={pct} />
          <Range label="Input gate: how much new information to write" value={i} min={0} max={1} step={0.05} onChange={setI} format={pct} />
          <Range label="Output gate: how much to reveal" value={o} min={0} max={1} step={0.05} onChange={setO} format={pct} />
        </Side>
        <Side>
          <div className="rounded-[4px] border border-rule p-3 text-sm leading-relaxed">
            <p className="num">
              new memory = <b>{pct(f)}</b> × {cPrev.toFixed(1)} + <b>{pct(i)}</b> × {g.toFixed(1)} = <b className="text-ink">{c.toFixed(2)}</b>
            </p>
            <p className="num mt-1">
              output = <b>{pct(o)}</b> × squash({c.toFixed(2)}) = <b className="text-ink">{h.toFixed(2)}</b>
            </p>
          </div>
          <Readout items={[{ label: "Memory passed on", value: c.toFixed(2) }, { label: "Output this step", value: h.toFixed(2) }]} />
          <Story minLines={5}>
            The memory (cell state) travels along a conveyor belt. The forget gate decides how much stays on the belt, the input gate how much new information is added, the output gate how much of it the rest of the network gets to see now. Each gate is a number from 0% to 100% that the network computes, and learns to compute, from the current input and its previous output.
          </Story>
        </Side>
      </Split>
    </ExplainFigure>
  );
}

/* ------------------------------------------------------------------ 2 */

/** Store a value at step 3; read what each cell still holds 40 steps later. */
export function HoldThatThought() {
  const [keep, setKeep] = useState(6);
  const [which, setWhich] = useState<"all" | "rnn" | "lstm" | "gru">("all");
  const T = 40;
  const lstm = runLstm({ T, writeAt: 3, value: 1, forgetBias: keep }).cell.map((v) => v / Math.tanh(2));
  const gru = runGru({ T, writeAt: 3, value: 1, keepBias: keep }).hidden.map((v) => v / Math.tanh(2));
  const rnn = runScalarRnn({ T, writeAt: 3, value: 1, w: 0.9 }).map((v) => v / Math.tanh(2));
  const lines = [
    { key: "rnn", label: "Plain RNN", data: rnn, dash: "2 4" },
    { key: "gru", label: "GRU", data: gru, dash: "7 5" },
    { key: "lstm", label: "LSTM", data: lstm },
  ].filter((l) => which === "all" || l.key === which);
  const end = (a: number[]) => `${Math.max(0, a[T - 1] * 100).toFixed(0)}%`;
  return (
    <ExplainFigure title="Holding on to one fact for 40 steps" tryThis="With the keep setting high, compare the three. Then lower it: what happens to the LSTM and GRU?">
      <div className="mb-3">
        <Choice label="Show" options={["all", "rnn", "gru", "lstm"] as const} value={which} onChange={setWhich} format={(w) => (w === "all" ? "All three" : w === "rnn" ? "Plain RNN" : w.toUpperCase())} />
      </div>
      <Split ratio="1.2fr_1fr">
        <div className="min-w-0">
          <DataPlot
            extent={[0, T - 1, -0.05, 1.1]}
            aspect={0.55}
            axes={false}
            label="How much of the stored value each cell still holds at each step"
            render={(s) => (
              <>
                <line x1={s.sx(3)} x2={s.sx(3)} y1={0} y2={s.H} stroke="var(--rule)" strokeDasharray="3 3" />
                <text x={s.sx(3) + 4} y={14} fontSize={11} fill="var(--ink-faint)">fact written</text>
                {lines.map((l) => (
                  <path key={l.key} d={l.data.map((v, t) => `${t === 0 ? "M" : "L"}${s.sx(t).toFixed(1)},${s.sy(Math.max(-0.05, v)).toFixed(1)}`).join("")} fill="none" stroke="var(--ink)" strokeWidth={2.5} strokeDasharray={l.dash} />
                ))}
                <text x={s.W - 6} y={s.H - 6} fontSize={11} textAnchor="end" fill="var(--ink-faint)">time step →</text>
              </>
            )}
          />
          <div className="mt-2 flex flex-wrap gap-x-5 text-xs text-ink-soft">
            {lines.map((l) => (
              <span key={l.key} className="flex items-center gap-1.5">
                <svg width="28" height="6" aria-hidden="true"><line x1="0" y1="3" x2="28" y2="3" stroke="var(--ink)" strokeWidth="2.5" strokeDasharray={l.dash} /></svg>
                {l.label}
              </span>
            ))}
          </div>
        </div>
        <Side>
          <Range label="Keep setting (forget-gate bias):" value={keep} min={0} max={8} step={0.5} onChange={setKeep} format={(v) => `${(100 / (1 + Math.exp(-v))).toFixed(1)}% kept per step`} />
          <Readout
            items={[
              { label: "Plain RNN after 40 steps", value: end(rnn) },
              { label: "LSTM", value: end(lstm) },
              { label: "GRU", value: end(gru) },
            ]}
          />
          <Story minLines={6}>
            {keep >= 5
              ? "The plain RNN squashes and re-multiplies its memory every step, so the fact fades within a few steps. The LSTM and GRU keep almost all of it: their gates simply say ‘keep’, and keeping is just multiplying by nearly 1."
              : "With the gates set to keep only part of the memory each step, the LSTM and GRU forget too. Real networks learn when to keep and when to forget; starting the forget-gate bias high (around 1) is a standard trick so they begin by remembering."}
          </Story>
        </Side>
      </Split>
    </ExplainFigure>
  );
}
