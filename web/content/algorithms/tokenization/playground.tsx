"use client";

import { useMemo, useState } from "react";
import { Note, PlaygroundFrame, PlaygroundLayout, Select, Stat, Stats } from "@/components/viz/Controls";
import { PlayerControls } from "@/components/viz/PlayerControls";
import { useStepper } from "@/lib/engine/useStepper";
import { END, bestPair, compression, encode, pairCounts } from "@/lib/llm/bpe";
import { CORPORA, DEFAULTS, tokenizerFor, type CorpusId, type Params } from "./algo";

const show = (t: string) => t.replaceAll(END, "·");

function Chip({ text, fresh }: { text: string; fresh?: boolean }) {
  return (
    <span className={`inline-block rounded border px-1.5 py-0.5 font-mono text-sm ${fresh ? "border-[var(--ink)] font-semibold" : "border-rule"}`}>{show(text)}</span>
  );
}

export default function Playground() {
  const [params, setParams] = useState<Params>(DEFAULTS);
  const [text, setText] = useState("the newest cat sat");
  const algo = useMemo(() => tokenizerFor(params), [params]);
  const run = useStepper(algo, params, { initialSpeed: 1 });
  const s = run.state;
  const last = s.merges.at(-1)?.token;
  const best = bestPair(s);
  const top = useMemo(() => [...pairCounts(s).values()].sort((a, b) => b.count - a.count || a.pair.join("").localeCompare(b.pair.join(""))).slice(0, 8), [s]);
  const tokens = useMemo(() => encode(text, s.merges), [text, s.merges]);
  const totalSymbols = s.words.reduce((n, w) => n + w.symbols.length * w.count, 0);

  return (
    <PlaygroundFrame>
      <PlaygroundLayout
        settings={
          <>
            <Select label="Corpus" value={params.corpus} options={Object.keys(CORPORA) as CorpusId[]} onChange={(corpus) => setParams((p) => ({ ...p, corpus }))} format={(c) => CORPORA[c].label} />
            <Select label="Stop after merges" value={params.maxMerges} options={[4, 8, 12, 20, 40]} onChange={(maxMerges) => setParams((p) => ({ ...p, maxMerges }))} />
            <label className="col-span-2 flex flex-col gap-1 lg:col-span-1">
              <span className="field-label">Text to tokenise</span>
              <input className="select" value={text} maxLength={80} onChange={(e) => setText(e.target.value)} />
            </label>
          </>
        }
        main={
          <div className="flex flex-col gap-4" aria-label="Corpus split into tokens">
            <div>
              <h3 className="rail-heading">Corpus as tokens (count × word)</h3>
              <ul className="flex flex-col gap-1.5">
                {s.words.map((w, i) => (
                  <li key={i} className="flex flex-wrap items-center gap-1">
                    <span className="w-8 shrink-0 text-right text-xs text-ink-faint">{w.count}×</span>
                    {w.symbols.map((t, j) => (
                      <Chip key={j} text={t} fresh={t === last} />
                    ))}
                  </li>
                ))}
              </ul>
            </div>
            <Stats>
              <Stat label="Merges done" value={String(s.merges.length)} />
              <Stat label="Vocabulary size" value={String(s.vocab.length)} />
              <Stat label="Corpus length (tokens)" value={String(totalSymbols)} />
            </Stats>
            <Note>{best ? `Next merge: ${show(best.pair[0])} + ${show(best.pair[1])} (${best.count} occurrences). Press Step.` : "No pair occurs twice, so training stops here."}</Note>
          </div>
        }
        side={
          <>
            <div>
              <h3 className="rail-heading">Most frequent adjacent pairs</h3>
              <ol className="text-sm">
                {top.map((e, i) => (
                  <li key={e.pair.join("|")} className={`flex justify-between border-t border-rule py-1 ${i === 0 && best ? "font-semibold" : ""}`}>
                    <span className="font-mono">{show(e.pair[0])} + {show(e.pair[1])}</span>
                    <span>{e.count}</span>
                  </li>
                ))}
              </ol>
            </div>
            <div aria-label="Your text, tokenised with the learned merges">
              <h3 className="rail-heading">Your text</h3>
              <div className="flex flex-wrap gap-1">{tokens.map((t, i) => <Chip key={i} text={t} />)}</div>
              <p className="mt-2 text-xs text-ink-soft">
                {tokens.length} tokens, {compression(text, tokens).toFixed(2)} characters per token. Single characters mean the tokenizer had no learned piece for that spot.
              </p>
            </div>
            <div>
              <h3 className="rail-heading">Merges learned</h3>
              <p className="font-mono text-xs text-ink-soft">{s.merges.length ? s.merges.map((m) => show(m.token)).join("  ") : "none yet"}</p>
            </div>
          </>
        }
        transport={<PlayerControls run={run} stepLabel="Merge" />}
      />
    </PlaygroundFrame>
  );
}
