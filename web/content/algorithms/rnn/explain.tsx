"use client";

/**
 * Mini-interactives for explain.mdx: a one-number RNN reading a review word by
 * word (drawn unrolled, same weights every step), and how long a pulse
 * survives in a real RNN's state (and its gradient) as the recurrent weight changes.
 * Positive state = blue, negative = orange (sign convention).
 */
import { useMemo, useState } from "react";
import { ExplainFigure } from "@/components/explain/ExplainFigure";
import { Bars, Choice, Range, Readout, Side, Split, Story } from "@/components/explain/widgets";
import { useHydrated } from "@/lib/viz/useHydrated";
import { runRnn } from "@/lib/ml/recurrent";

/* ------------------------------------------------------------------ 1 */

const WORD_VALUE: Record<string, number> = {
  loved: 1.6, great: 1.2, good: 0.9, fun: 0.8, boring: -1.0, bad: -1.0, terrible: -1.6, slow: -0.6, ending: 0, start: 0, but: 0, the: 0, i: 0, was: 0, film: 0, and: 0, it: 0, a: 0, really: 0, very: 0,
};
const SENTENCES = [
  "i loved the start but the ending was terrible",
  "the film was slow and boring but the ending was great",
  "a really really really really good film but terrible",
];

/** h_t = tanh(memory · h_{t−1} + word value). */
export function ReadingOneWordAtATime() {
  const hydrated = useHydrated();
  const [si, setSi] = useState(0);
  const [mem, setMem] = useState(0.8);
  const [t, setT] = useState(4);
  const words = SENTENCES[si].split(" ");
  const hs: number[] = [];
  let h = 0;
  for (const w of words) {
    h = Math.tanh(mem * h + (WORD_VALUE[w] ?? 0));
    hs.push(h);
  }
  const shown = Math.min(t, words.length - 1);
  const W = 46 * words.length + 20;
  return (
    <ExplainFigure title="Reading a review one word at a time" tryThis="Step through each review. Then set memory to 0.2 and to 1.0. Which words decide the final mood?">
      <div className="mb-3">
        <Choice label="Review" options={[0, 1, 2] as const} value={si as 0 | 1 | 2} onChange={(v) => { setSi(v); setT(0); }} format={(i) => `Review ${i + 1}`} />
      </div>
      <div className="overflow-x-auto">
        <svg viewBox={`0 0 ${W} 150`} className="block h-auto w-full min-w-[30rem]" role="img" aria-label="The network unrolled over the words, with its mood after each word">
          {hydrated &&
            words.map((w, i) => {
              const x = 30 + i * 46;
              const v = hs[i];
              const active = i <= shown;
              return (
                <g key={i} opacity={active ? 1 : 0.3}>
                  {i > 0 && (
                    <>
                      <line x1={x - 32} x2={x - 14} y1={60} y2={60} stroke="var(--ink-faint)" strokeWidth={1.5} markerEnd="url(#rnn-arrow)" />
                      <text x={x - 23} y={52} fontSize={8} textAnchor="middle" fill="var(--ink-faint)">w</text>
                    </>
                  )}
                  <rect x={x - 14} y={42} width={28} height={36} rx={4} fill="var(--paper-raised)" stroke={i === shown ? "var(--ink)" : "var(--rule)"} strokeWidth={i === shown ? 2 : 1} />
                  <rect x={x - 10} y={v >= 0 ? 60 - Math.abs(v) * 16 : 60} width={20} height={Math.abs(v) * 16} fill={v >= 0 ? "var(--fwd)" : "var(--bwd)"} opacity={active ? 1 : 0} />
                  <line x1={x - 12} x2={x + 12} y1={60} y2={60} stroke="var(--rule)" />
                  <line x1={x} x2={x} y1={108} y2={80} stroke="var(--ink-faint)" strokeWidth={1.2} markerEnd="url(#rnn-arrow)" />
                  <text x={x} y={124} fontSize={11} textAnchor="middle" fill="var(--ink)" fontWeight={i === shown ? 700 : 400}>{w}</text>
                  {active && <text x={x} y={30} fontSize={9} textAnchor="middle" fill="var(--ink-soft)">{v.toFixed(2)}</text>}
                </g>
              );
            })}
          <defs>
            <marker id="rnn-arrow" viewBox="0 0 6 6" refX="5" refY="3" markerWidth="5" markerHeight="5" orient="auto">
              <path d="M0,0 L6,3 L0,6 z" fill="var(--ink-faint)" />
            </marker>
          </defs>
        </svg>
      </div>
      <div className="mt-3 grid gap-4 sm:grid-cols-2">
        <Side>
          <div className="flex flex-wrap gap-2">
            <button type="button" className="btn btn-primary" onClick={() => setT(Math.min(words.length - 1, shown + 1))} disabled={shown >= words.length - 1}>
              Read next word
            </button>
            <button type="button" className="btn" onClick={() => setT(words.length - 1)}>
              Read all
            </button>
            <button type="button" className="btn" onClick={() => setT(0)}>
              Start over
            </button>
          </div>
          <Range label="Memory (recurrent weight w):" value={mem} min={0} max={1.2} step={0.1} onChange={setMem} format={(v) => v.toFixed(1)} />
        </Side>
        <Side>
          <Readout items={[{ label: `Mood after “${words[shown]}”`, value: hs[shown].toFixed(2) }]} />
          <Story minLines={4}>
            Each box is the same little network, reused for every word. It takes its previous mood (the arrow from the left) and the new word, and produces an updated mood. Blue is positive, orange negative.
          </Story>
        </Side>
      </div>
    </ExplainFigure>
  );
}

/* ------------------------------------------------------------------ 2 */

/** A single pulse at step 3 in an 8-unit RNN: how much of it is still in the state, and how much gradient flows back. */
export function HowLongItRemembers() {
  const [rho, setRho] = useState(0.9);
  const run = useMemo(() => runRnn({ rho, T: 40, pulseAt: 3, linear: false }), [rho]);
  const mem = run.memory.slice(3);
  const grad = run.gradient;
  const at = (k: number) => mem[Math.min(k, mem.length - 1)] / Math.max(mem[0], 1e-12);
  const pct = (v: number) => (v >= 0.01 ? `${(v * 100).toFixed(0)}%` : v.toExponential(0));
  return (
    <ExplainFigure title="How long does an RNN remember?" tryThis="Try a recurrent strength of 0.5, 0.9, 1.0 and 1.3.">
      <Split ratio="1.2fr_1fr">
        <div className="flex min-w-0 flex-col gap-4">
          <Bars
            values={mem.map((v) => Math.max(0, Math.log10(Math.max(v, 1e-12)) + 6))}
            labels={mem.map((_, i) => (i % 5 === 0 ? String(i) : ""))}
            highlight={0}
            format={() => ""}
            caption="How much of one input is still in the hidden state, k steps later (log scale)"
            height={5}
          />
          <Bars
            values={grad.map((v) => Math.max(0, Math.log10(Math.max(v, 1e-12)) + 6))}
            labels={grad.map((_, i) => (i % 5 === 0 ? String(i) : ""))}
            highlight={39}
            format={() => ""}
            caption="Learning signal from the last step reaching each earlier step (log scale)"
            height={5}
          />
        </div>
        <Side>
          <Range label="Recurrent strength:" value={rho} min={0.3} max={1.5} step={0.05} onChange={setRho} format={(v) => v.toFixed(2)} />
          <Readout
            items={[
              { label: "Left after 10 steps", value: pct(at(10)) },
              { label: "Left after 30 steps", value: pct(at(30)) },
            ]}
          />
          <Story minLines={6}>
            {rho < 0.95
              ? "Every step multiplies what’s left by less than 1 (and tanh squashes it further), so the memory fades fast. The learning signal fades the same way: the network can’t learn that something 30 steps back mattered."
              : rho > 1.1
                ? "Strength above 1 makes signals grow until tanh pins every unit at ±1. The state stops reflecting the input, and in training the gradients can explode."
                : "Near 1, signals survive longest. But it is a knife edge: learning has to keep the weights balanced right there, which plain RNNs struggle to do."}
          </Story>
        </Side>
      </Split>
    </ExplainFigure>
  );
}
