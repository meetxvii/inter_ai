"use client";

import { useMemo, useState } from "react";
import { Note, PlaygroundFrame, PlaygroundLayout, Select, Slider, Stat, Stats, Toggle } from "@/components/viz/Controls";
import { PlayerControls } from "@/components/viz/PlayerControls";
import { useStepper } from "@/lib/engine/useStepper";
import { entropy } from "@/lib/llm/sampling";
import { DEFAULTS, decodeFor, lm, shapedProbs, softmax, type DecodeParams } from "./algo";

export default function Playground() {
  const [params, setParams] = useState<DecodeParams>(DEFAULTS);
  const set = <K extends keyof DecodeParams>(key: K) => (value: DecodeParams[K]) => setParams((p) => ({ ...p, [key]: value }));
  const algo = useMemo(() => decodeFor(params), [params]);
  const run = useStepper(algo, params, { initialSpeed: 1 });
  const s = run.state;
  const prev = s.tokens[s.tokens.length - 1];
  // Preview of the NEXT choice: the model's raw distribution and what the sampler leaves of it.
  const logits = lm.logits[prev];
  const raw = useMemo(() => softmax(logits, 1), [logits]);
  const shaped = useMemo(() => (params.greedy ? raw.map((_, i) => (i === raw.indexOf(Math.max(...raw)) ? 1 : 0)) : shapedProbs(params, logits)), [params, logits, raw]);
  const order = useMemo(() => raw.map((_, i) => i).sort((a, b) => raw[b] - raw[a]), [raw]);
  const scale = 100 / Math.max(...raw, ...shaped); // bars are relative to the tallest, so flat distributions stay readable
  const nll = s.tokens.length > 1 ? -s.logProb / (s.tokens.length - 1) : 0;

  return (
    <PlaygroundFrame>
      <PlaygroundLayout
        settings={
          <>
            <Slider label="Temperature" value={params.temperature} min={0.1} max={2.5} step={0.05} format={(v) => v.toFixed(2)} onChange={set("temperature")} />
            <Select label="Top-k" value={params.topK} options={[0, 1, 2, 3, 5]} onChange={set("topK")} format={(k) => (k === 0 ? "off" : String(k))} />
            <Select label="Top-p" value={params.topP} options={[1, 0.9, 0.8, 0.6, 0.4]} onChange={set("topP")} format={(p) => (p === 1 ? "off" : String(p))} />
            <Toggle label="Greedy (always the top token)" checked={params.greedy} onChange={set("greedy")} />
            <Select label="Seed" value={params.seed} options={[1, 2, 3, 4, 5]} onChange={set("seed")} />
          </>
        }
        main={
          <div className="flex flex-col gap-4">
            <div aria-label="Generated text">
              <h3 className="rail-heading">Generated text</h3>
              <p className="min-h-16 text-lg leading-relaxed">
                {s.tokens.map((t, i) => (
                  <span key={i} className={i === s.tokens.length - 1 && i > 0 ? "rounded border border-[var(--ink)] px-1" : "px-1"}>
                    {lm.vocab[t]}
                  </span>
                ))}
              </p>
            </div>
            <Stats>
              <Stat label="Tokens" value={String(s.tokens.length)} />
              <Stat label="Surprise (bits/token)" value={nll.toFixed(2)} />
              <Stat label="Perplexity" value={(2 ** nll).toFixed(2)} />
            </Stats>
            <Note>Surprise is how unlikely the text is under the model&apos;s own, unshaped distribution. Greedy text is unsurprising and repetitive; hot sampling is varied and error-prone.</Note>
          </div>
        }
        side={
          <div aria-label={`Next-token distribution after "${lm.vocab[prev]}": model versus sampler`}>
            <h3 className="rail-heading">Next word after “{lm.vocab[prev]}”</h3>
            <ul className="flex flex-col gap-1">
              {order.map((i) => (
                <li key={i} className="grid grid-cols-[3.5rem_minmax(0,1fr)_3rem] items-center gap-2 text-sm">
                  <span>{lm.vocab[i]}</span>
                  <span className="relative block h-4">
                    <span className="absolute inset-y-0 left-0 rounded-sm bg-[var(--rule)]" style={{ width: `${raw[i] * scale}%` }} />
                    <span className="absolute inset-y-1 left-0 rounded-sm bg-[var(--ink-soft)]" style={{ width: `${shaped[i] * scale}%` }} />
                  </span>
                  <span className="num text-right text-xs text-ink-soft">{(shaped[i] * 100).toFixed(0)}%</span>
                </li>
              ))}
            </ul>
            <p className="mt-2 text-xs text-ink-soft">
              Bars are drawn relative to the tallest; the number is the sampler&apos;s probability. Light bar: the model&apos;s own. Dark bar: what the sampler may choose from. Entropy {entropy(shaped).toFixed(2)} bits (model: {entropy(raw).toFixed(2)}).
            </p>
          </div>
        }
        transport={<PlayerControls run={run} stepLabel="Token" />}
      />
    </PlaygroundFrame>
  );
}
