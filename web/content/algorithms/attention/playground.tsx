"use client";

import { useMemo, useState } from "react";
import { Note, PlaygroundFrame, Select, Slider, Toggle } from "@/components/viz/Controls";
import { Heatmap } from "@/components/viz/Heatmap";
import { PlaneView } from "@/components/viz/PlaneView";
import { attention } from "@/lib/ml/attention";
import { usePalette } from "@/lib/viz/palette";

const KEYS = [
  { x: -1.0, y: 0.8, label: "k1" },
  { x: 0.9, y: 0.9, label: "k2" },
  { x: 1.1, y: -0.6, label: "k3" },
  { x: -0.2, y: -1.1, label: "k4" },
  { x: -1.2, y: -0.4, label: "k5" },
  { x: 0.2, y: 0.2, label: "k6" },
];

// Hand-made 2-D embeddings: animals cluster together, as do actions; "it" sits near the animals.
const SENTENCES = {
  cat: { words: ["the", "cat", "chased", "the", "dog", "because", "it", "was", "bored"], emb: [[0.1, 0], [1.2, 0.9], [-0.9, 1.1], [0.1, 0], [1.1, 1.0], [-0.2, -0.6], [1.0, 0.7], [-0.3, 0.2], [-0.8, 0.9]] },
  code: { words: ["for", "i", "in", "range", "n", ":", "print", "i"], emb: [[-1, 0.4], [1.3, 0.2], [-0.8, 0.5], [0.2, -1.1], [0.4, -1.0], [0, 0], [-0.5, 1.2], [1.3, 0.2]] },
} as const;

export default function Playground() {
  const [query, setQuery] = useState({ x: 0.5, y: 0.6 });
  const [temperature, setTemperature] = useState(1);
  const [scale, setScale] = useState(true);
  const [sentence, setSentence] = useState<keyof typeof SENTENCES>("cat");
  const [causal, setCausal] = useState(false);
  const palette = usePalette();

  const K = KEYS.map((k) => [k.x * 2, k.y * 2]);
  const V = KEYS.map((k) => [k.x, k.y]);
  const single = attention([[query.x * 2, query.y * 2]], K, V, { scale, temperature });
  const w = single.weights[0];
  const outPt = single.out[0];
  const S = SENTENCES[sentence];
  const self = useMemo(() => attention(S.emb.map((r) => [...r]), S.emb.map((r) => [...r]), S.emb.map((r) => [...r]), { causal, temperature: 0.5 }), [S, causal]);

  return (
    <PlaygroundFrame>
      <div className="grid grid-cols-[minmax(0,1fr)] gap-8 lg:grid-cols-2">
        <section aria-label="Attention geometry">
          <h3 className="rail-heading">One query against six keys</h3>
          <PlaneView
            extent={[-1.6, 1.6, -1.6, 1.6]}
            points={[...KEYS.map((k, i) => ({ x: k.x, y: k.y, color: palette.ink, r: 3 + w[i] * 9 })), { x: query.x, y: query.y, color: palette.bwd, r: 6 }, { x: outPt[0], y: outPt[1], color: palette.fwd, r: 6 }]}
            overlay={KEYS.map((k, i) => (
              <line key={i} x1={query.x} y1={query.y} x2={k.x} y2={k.y} stroke="var(--ink)" strokeOpacity={0.15 + 0.85 * w[i]} strokeWidth={0.5 + w[i] * 6} vectorEffect="non-scaling-stroke" />
            ))}
            onPick={(x, y) => setQuery({ x, y })}
            label="Attention geometry: click to move the query"
          />
          <Note><span className="font-semibold text-bwd">Orange</span>: the query (click to move it). Ink dots: keys, sized by weight. <span className="font-semibold text-fwd">Blue</span>: the output, the weighted average of the values (here, the key positions).</Note>
          <div className="mt-3 grid grid-cols-2 gap-4">
            <Slider label="Temperature" value={temperature} min={0.1} max={5} step={0.1} onChange={setTemperature} format={(v) => v.toFixed(1)} />
            <Toggle label="Divide by √d" checked={scale} onChange={setScale} />
          </div>
          <table className="mt-3 w-full text-sm">
            <tbody>
              <tr className="text-xs text-ink-faint">{KEYS.map((k) => <td key={k.label} className="text-center">{k.label}</td>)}</tr>
              <tr>{w.map((v, i) => <td key={i} className="text-center font-semibold">{v.toFixed(2)}</td>)}</tr>
            </tbody>
          </table>
        </section>
        <section aria-label="Self-attention matrix">
          <h3 className="rail-heading">Self-attention over a sentence</h3>
          <div className="mb-3 grid grid-cols-2 gap-4">
            <Select label="Sentence" value={sentence} options={Object.keys(SENTENCES) as (keyof typeof SENTENCES)[]} onChange={setSentence} format={(k) => SENTENCES[k].words.join(" ")} />
            <Toggle label="Causal mask" checked={causal} onChange={setCausal} />
          </div>
          <Heatmap values={self.weights} rowLabels={[...S.words]} colLabels={[...S.words]} mode="sequential" scale={1} cellSize={30} label="Self-attention weights: each row is a query word" />
          <Note>Row = the word asking, column = the word attended to. With these toy embeddings, “it” attends most to the animals. The causal mask blanks every word after the query.</Note>
        </section>
      </div>
    </PlaygroundFrame>
  );
}
