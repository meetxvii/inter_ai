"use client";

import { useMemo, useState } from "react";
import { Note, PlaygroundFrame, Select, Toggle } from "@/components/viz/Controls";
import { Heatmap } from "@/components/viz/Heatmap";
import { createRng } from "@/lib/engine/random";
import { SENTENCES, forwardBlock } from "./algo";

export default function Playground() {
  const [sentence, setSentence] = useState<keyof typeof SENTENCES>("cat");
  const [heads, setHeads] = useState(2);
  const [positional, setPositional] = useState(true);
  const [causal, setCausal] = useState(false);
  const [shuffle, setShuffle] = useState(0);
  const words = useMemo(() => {
    const base = SENTENCES[sentence].split(" ");
    return shuffle === 0 ? base : createRng(shuffle).shuffle(base);
  }, [sentence, shuffle]);
  const r = useMemo(() => forwardBlock(words, { heads, positional, causal }), [words, heads, positional, causal]);
  const norm = (rows: number[][]) => rows.map((row) => Math.hypot(...row));

  return (
    <PlaygroundFrame>
      <div className="mb-5 grid grid-cols-2 gap-4 sm:grid-cols-5">
        <Select label="Sentence" value={sentence} options={Object.keys(SENTENCES) as (keyof typeof SENTENCES)[]} onChange={(s) => { setSentence(s); setShuffle(0); }} format={(k) => SENTENCES[k]} />
        <Select label="Heads" value={heads} options={[1, 2, 4]} onChange={setHeads} />
        <Toggle label="Positional encoding" checked={positional} onChange={setPositional} />
        <Toggle label="Causal mask" checked={causal} onChange={setCausal} />
        <div className="flex items-end gap-2">
          <button className="btn" onClick={() => setShuffle((s) => s + 1)}>Shuffle words</button>
          {shuffle > 0 && <button className="btn" onClick={() => setShuffle(0)}>Reset order</button>}
        </div>
      </div>
      <div className="grid grid-cols-[minmax(0,1fr)] gap-8 lg:grid-cols-2">
        <section aria-label="Input to the block">
          <h3 className="rail-heading">1. Token embedding {positional ? "+ positional encoding" : "(no position information)"}</h3>
          <Heatmap values={r.X} rowLabels={words} cellSize={18} label="Input vectors, one row per token" />
          {positional && (
            <>
              <h3 className="rail-heading mt-4">The positional encoding alone</h3>
              <Heatmap values={r.pe} rowLabels={words.map((_, i) => `pos ${i}`)} cellSize={18} label="Sinusoidal positional encodings" />
              <Note>Each column is a sine or cosine of a different frequency: low dimensions change fast with position, high ones slowly.</Note>
            </>
          )}
        </section>
        <section aria-label="Attention heads">
          <h3 className="rail-heading">2. Multi-head attention ({heads} head{heads > 1 ? "s" : ""})</h3>
          <div className={`grid gap-4 ${heads > 1 ? "sm:grid-cols-2" : ""}`}>
            {r.heads.map((w, k) => (
              <div key={k}>
                <p className="mb-1 text-xs text-ink-faint">Head {k + 1}</p>
                <Heatmap values={w} rowLabels={words} colLabels={words} mode="sequential" scale={1} cellSize={heads > 2 ? 22 : 28} label={`Attention weights of head ${k + 1}`} />
              </div>
            ))}
          </div>
          <h3 className="rail-heading mt-4">3. Residual stream size per token</h3>
          <table className="w-full text-sm">
            <thead><tr className="text-left text-xs text-ink-faint"><th className="font-normal">Token</th><th className="text-right font-normal">Input</th><th className="text-right font-normal">+ attention</th><th className="text-right font-normal">+ MLP</th></tr></thead>
            <tbody>
              {words.map((word, i) => (
                <tr key={i} className="border-t border-rule">
                  <td className="py-1">{word}</td>
                  <td className="text-right">{norm(r.X)[i].toFixed(2)}</td>
                  <td className="text-right">{norm(r.afterAttn)[i].toFixed(2)}</td>
                  <td className="text-right">{norm(r.out)[i].toFixed(2)}</td>
                </tr>
              ))}
            </tbody>
          </table>
          <Note>Weights are random (untrained), so the patterns carry no meaning yet; what matters is the machinery. Turn off positional encoding and shuffle: the attention maps only rearrange.</Note>
        </section>
      </div>
    </PlaygroundFrame>
  );
}
