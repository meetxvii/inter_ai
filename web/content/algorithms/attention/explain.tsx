"use client";

/**
 * Mini-interactives for explain.mdx: attention as a soft dictionary lookup
 * (drag the query), and self-attention over a sentence (click a word to see
 * what it attends to). Weights are shown as ink intensity: they are not classes.
 */
import { useMemo, useState } from "react";
import { ExplainFigure } from "@/components/explain/ExplainFigure";
import { DataPlot, HBars, Range, Readout, Side, Split, Story } from "@/components/explain/widgets";
import { attention } from "@/lib/ml/attention";

/* ------------------------------------------------------------------ 1 */

/** A tiny library: each book has a key (where its topic sits) and a value (its content). */
const BOOKS = [
  { title: "Baking bread", key: [-1.0, 0.8] },
  { title: "Cake decorating", key: [-0.6, 1.1] },
  { title: "Car repair", key: [1.0, -0.7] },
  { title: "Bicycle maintenance", key: [0.7, -1.0] },
  { title: "Garden vegetables", key: [-0.9, -0.6] },
  { title: "Space travel", key: [1.0, 0.9] },
];

/** Drag the question; every book answers in proportion to how well its key matches. */
export function SoftLookup() {
  const [q, setQ] = useState({ x: -0.6, y: 0.5 });
  const [drag, setDrag] = useState(false);
  const [sharp, setSharp] = useState(1);
  const K = BOOKS.map((b) => b.key.map((v) => v * 2));
  const { weights } = attention([[q.x * 2, q.y * 2]], K, K, { temperature: 1 / sharp });
  const w = weights[0];
  const top = w.indexOf(Math.max(...w));
  return (
    <ExplainFigure title="Asking a library a fuzzy question" tryThis="Drag the question (the ringed dot) around. Then raise the sharpness to make it behave like an exact lookup, or lower it to blend everything.">
      <Split ratio="1fr_1fr">
        <DataPlot
          extent={[-1.5, 1.5, -1.5, 1.5]}
          aspect={1}
          axes={false}
          label="Books placed by topic; a draggable question; line thickness shows attention weight"
          onDown={(p) => {
            setDrag(true);
            setQ(p);
          }}
          onMove={(p) => drag && setQ({ x: Math.max(-1.45, Math.min(1.45, p.x)), y: Math.max(-1.45, Math.min(1.45, p.y)) })}
          onUp={() => setDrag(false)}
          render={(s) => (
            <>
              {BOOKS.map((b, i) => (
                <line key={`l${i}`} x1={s.sx(q.x)} y1={s.sy(q.y)} x2={s.sx(b.key[0])} y2={s.sy(b.key[1])} stroke="var(--ink)" strokeOpacity={0.15 + 0.85 * w[i]} strokeWidth={0.5 + 8 * w[i]} />
              ))}
              {BOOKS.map((b, i) => (
                <g key={i}>
                  <rect x={s.sx(b.key[0]) - 6} y={s.sy(b.key[1]) - 6} width={12} height={12} rx={2} fill="var(--ink)" fillOpacity={0.25 + 0.75 * w[i]} />
                  <text x={s.sx(b.key[0])} y={s.sy(b.key[1]) - 11} fontSize={11} textAnchor="middle" fill="var(--ink)">{b.title}</text>
                </g>
              ))}
              <circle cx={s.sx(q.x)} cy={s.sy(q.y)} r={6} fill="var(--ink)" />
              <circle cx={s.sx(q.x)} cy={s.sy(q.y)} r={11} fill="none" stroke="var(--ink)" strokeWidth={1.5} />
            </>
          )}
        />
        <Side>
          <Range label="Sharpness:" value={sharp} min={0.2} max={4} step={0.1} onChange={setSharp} format={(v) => v.toFixed(1)} />
          <HBars rows={BOOKS.map((b, i) => ({ label: b.title, value: w[i], bold: i === top }))} max={1} format={(v) => `${(v * 100).toFixed(0)}%`} />
          <Story minLines={4}>
            The answer is a blend of every book, weighted by how well its key matches the question. Weights always add up to 100%. That blend is attention.
          </Story>
        </Side>
      </Split>
    </ExplainFigure>
  );
}

/* ------------------------------------------------------------------ 2 */

/** Hand-made 2-D meanings: animals in one region, actions in another; "it" sits near the animals. */
const SENTENCES = {
  bored: {
    words: ["the", "cat", "chased", "the", "dog", "because", "it", "was", "bored"],
    emb: [[0.1, 0], [1.2, 0.9], [-0.9, 1.1], [0.1, 0], [1.1, 1.0], [-0.2, -0.6], [1.0, 0.7], [-0.3, 0.2], [-0.8, 0.9]],
    note: "“It” has to find which noun it stands for. Its query matches the animal words most, so it pulls in mostly ‘cat’ and ‘dog’: a learned model with real context would push this further toward ‘cat’.",
  },
  bank: {
    words: ["she", "sat", "on", "the", "river", "bank", "and", "watched", "the", "water"],
    emb: [[0.2, 0.9], [-0.6, 0.6], [0, 0], [0.1, 0], [1.1, -0.9], [0.9, -0.6], [0, 0.1], [-0.6, 0.7], [0.1, 0], [1.2, -1.0]],
    note: "“Bank” attends to ‘river’ and ‘water’, so its new, context-mixed meaning moves toward the riverside sense rather than money.",
  },
} as const;
type SKey = keyof typeof SENTENCES;

/** Click a word to see how much it attends to every other word. */
export function WhoLooksAtWhom() {
  const [key, setKey] = useState<SKey>("bored");
  const S = SENTENCES[key];
  const [pick, setPick] = useState(6);
  const [temp, setTemp] = useState(0.5);
  const att = useMemo(() => {
    const X = S.emb.map((r) => [...r]);
    return attention(X, X, X, { temperature: temp });
  }, [S, temp]);
  const row = att.weights[Math.min(pick, S.words.length - 1)];
  return (
    <ExplainFigure title="Every word looks at every other word" tryThis="Click “it”, then “bank” in the second sentence. Click a small word like “the”: where does it look?">
      <div className="mb-3 flex flex-wrap gap-2">
        {(Object.keys(SENTENCES) as SKey[]).map((k) => (
          <button key={k} type="button" className="btn" aria-pressed={k === key} onClick={() => { setKey(k); setPick(k === "bored" ? 6 : 5); }} style={k === key ? { background: "var(--ink)", color: "var(--paper)", borderColor: "var(--ink)" } : undefined}>
            {k === "bored" ? "The cat chased the dog…" : "She sat on the river bank…"}
          </button>
        ))}
      </div>
      <div className="flex flex-wrap gap-1.5" role="group" aria-label="Words of the sentence; click one">
        {S.words.map((w, i) => (
          <button
            key={i}
            type="button"
            onClick={() => setPick(i)}
            className="rounded-[4px] border px-2 py-1 text-base"
            style={{
              borderColor: i === pick ? "var(--ink)" : "var(--rule)",
              borderWidth: i === pick ? 2 : 1,
              background: `rgb(from var(--ink) r g b / ${(row[i] * 0.85).toFixed(2)})`,
              color: row[i] > 0.4 ? "var(--paper)" : "var(--ink)",
            }}
          >
            {w}
          </button>
        ))}
      </div>
      <div className="mt-4 grid gap-4 sm:grid-cols-2">
        <Side>
          <Range label="Focus (lower = sharper):" value={temp} min={0.2} max={2} step={0.1} onChange={setTemp} format={(v) => v.toFixed(1)} />
          <Readout items={[{ label: `“${S.words[pick]}” looks most at`, value: `“${S.words[row.indexOf(Math.max(...row))]}” (${(Math.max(...row) * 100).toFixed(0)}%)` }]} />
        </Side>
        <Story minLines={5}>{pick === (S.words as readonly string[]).indexOf(key === "bored" ? "it" : "bank") ? S.note : "Each word’s new meaning becomes a blend of the words it attends to: the darker a word, the bigger its share."}</Story>
      </div>
    </ExplainFigure>
  );
}
