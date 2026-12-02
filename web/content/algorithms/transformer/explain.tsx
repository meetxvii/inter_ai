"use client";

/**
 * Mini-interactives for explain.mdx: a clickable map of the architecture, why
 * word order needs positional encoding (using the real block code), and the
 * generate-one-word-at-a-time loop with temperature (a toy counting model
 * stands in for the network so the loop itself is visible).
 */
import { useMemo, useState } from "react";
import { ExplainFigure } from "@/components/explain/ExplainFigure";
import { HBars, Range, Readout, Side, Split, Story } from "@/components/explain/widgets";
import { createRng } from "@/lib/engine/random";
import { forwardBlock } from "./algo";

/* ------------------------------------------------------------------ 1 */

const PARTS = [
  { id: "tokens", label: "Text → tokens", body: "The text is cut into tokens: whole words or pieces of words (“un”, “believ”, “able”). A typical model knows 30,000–200,000 different tokens. Each token becomes an ID number." },
  { id: "embed", label: "Token embeddings + positions", body: "Each ID is swapped for a learned vector (its embedding), and a position signal is added so the model knows which token came first, second, third…" },
  { id: "attn", label: "Self-attention (many heads)", body: "Every token looks at every other token (only earlier ones, in a text generator) and pulls in relevant information. Different heads learn different relationships." },
  { id: "norm1", label: "Add & normalise", body: "The attention result is added back onto the token’s vector (a residual shortcut), then normalised to a steady range." },
  { id: "mlp", label: "Feed-forward network (MLP)", body: "Each token’s vector goes through a small two-layer network on its own. This is where much of the model’s stored knowledge is thought to live." },
  { id: "norm2", label: "Add & normalise", body: "Again added back (shortcut) and normalised. Together, attention + MLP make one block." },
  { id: "repeat", label: "× N blocks", body: "The block is repeated: 12 times in the original BERT-base and GPT-2 small, around 100 in today’s largest models. Each block refines every token’s vector a little more." },
  { id: "out", label: "Next-token probabilities", body: "The final vector of the last token is turned into a score for every token in the vocabulary; softmax turns scores into probabilities for what comes next." },
] as const;

export function ArchitectureMap() {
  const [sel, setSel] = useState(2);
  return (
    <ExplainFigure title="The Transformer, from text to next word" tryThis="Click each part, bottom to top.">
      <Split ratio="1fr_1fr">
        <div className="flex flex-col-reverse gap-1.5">
          {PARTS.map((p, i) => {
            const inBlock = i >= 2 && i <= 5;
            return (
              <button
                key={i}
                type="button"
                onClick={() => setSel(i)}
                className={`rounded-[4px] border px-3 py-2 text-left text-sm font-semibold ${inBlock ? "ml-4" : ""}`}
                style={{
                  borderColor: sel === i ? "var(--ink)" : "var(--rule)",
                  borderWidth: sel === i ? 2 : 1,
                  background: sel === i ? "var(--ink)" : inBlock ? "var(--paper)" : "var(--paper-raised)",
                  color: sel === i ? "var(--paper)" : "var(--ink)",
                }}
              >
                {p.label}
              </button>
            );
          })}
        </div>
        <Side>
          <p className="text-sm font-semibold">{PARTS[sel].label}</p>
          <Story minLines={6}>{PARTS[sel].body}</Story>
          <p className="text-xs text-ink-faint">The indented parts form one Transformer block.</p>
        </Side>
      </Split>
    </ExplainFigure>
  );
}

/* ------------------------------------------------------------------ 2 */

const dist = (a: number[], b: number[]) => Math.sqrt(a.reduce((s, v, i) => s + (v - b[i]) ** 2, 0));

/** Without positions, "dog bites man" and "man bites dog" give "dog" exactly the same vector. */
const SENT_A = ["dog", "bites", "man"];
const SENT_B = ["man", "bites", "dog"];

export function WordOrder() {
  const [positional, setPositional] = useState(false);
  const ra = useMemo(() => forwardBlock(SENT_A, { heads: 2, positional, causal: false }), [positional]);
  const rb = useMemo(() => forwardBlock(SENT_B, { heads: 2, positional, causal: false }), [positional]);
  const dDog = dist(ra.out[0], rb.out[2]);
  const dMan = dist(ra.out[2], rb.out[0]);
  return (
    <ExplainFigure title="Does the model know word order?" tryThis="Switch position signals on and off and compare the readouts.">
      <label className="mb-3 flex items-center gap-2 text-sm font-semibold text-ink-soft">
        <input type="checkbox" checked={positional} onChange={(e) => setPositional(e.target.checked)} className="size-4 accent-[var(--ink)]" />
        Add position signals to the embeddings
      </label>
      <Split ratio="1fr_1fr">
        <Readout
          items={[
            { label: "“dog” after one block: dog-bites-man vs man-bites-dog", value: `difference ${dDog.toFixed(2)}` },
            { label: "“man” in the two sentences", value: `difference ${dMan.toFixed(2)}` },
          ]}
        />
        <Story minLines={6}>
          {positional
            ? "With position signals added, “dog” as the first word and “dog” as the last word start from different vectors, so the block produces different results: the model can tell who bit whom."
            : "Attention treats the sentence as a bag of words: it compares every word with every other regardless of where they are. Without position signals, “dog” gets exactly the same vector in both sentences (difference 0.00). The biter and the bitten are indistinguishable."}
        </Story>
      </Split>
      <p className="mt-2 text-xs text-ink-faint">Computed with one real Transformer block (random weights, 2 heads).</p>
    </ExplainFigure>
  );
}

/* ------------------------------------------------------------------ 3 */

const CORPUS = [
  "the cat sat on the mat",
  "the cat sat on the sofa",
  "the dog sat on the mat",
  "the dog ran to the park",
  "the cat ran to the door",
  "the cat chased the dog",
  "the dog chased the ball",
  "a cat sat by the window",
  "the bird sang on the roof",
  "the dog slept on the mat",
  "the cat slept on the sofa",
  "the cat sat in the sun",
];

/** Counts of which word follows which: a stand-in for the network's next-word scores. */
const NEXT: Map<string, Map<string, number>> = (() => {
  const m = new Map<string, Map<string, number>>();
  for (const s of CORPUS) {
    const w = s.split(" ");
    for (let i = 0; i < w.length; i++) {
      const cur = w[i];
      const nxt = i + 1 < w.length ? w[i + 1] : ".";
      if (!m.has(cur)) m.set(cur, new Map());
      m.get(cur)!.set(nxt, (m.get(cur)!.get(nxt) ?? 0) + 1);
    }
  }
  return m;
})();

function nextProbs(word: string, temperature: number) {
  const counts = [...(NEXT.get(word) ?? new Map([[".", 1]])).entries()];
  const logits = counts.map(([, c]) => Math.log(c) / temperature);
  const mx = Math.max(...logits);
  const e = logits.map((l) => Math.exp(l - mx));
  const z = e.reduce((a, b) => a + b, 0);
  return counts.map(([w], i) => ({ w, p: e[i] / z })).sort((a, b) => b.p - a.p);
}

/** Generate text one token at a time: predict, pick, append, repeat. */
export function NextWordGame() {
  const [temp, setTemp] = useState(1);
  const [text, setText] = useState<string[]>(["the"]);
  const [seed, setSeed] = useState(1);
  const last = text[text.length - 1];
  const probs = nextProbs(last, temp);
  const done = last === "." || text.length >= 14;
  const pickNext = () => {
    const rng = createRng(seed * 31 + text.length);
    let r = rng.next();
    let choice = probs[probs.length - 1].w;
    for (const { w, p } of probs) {
      if (r < p) {
        choice = w;
        break;
      }
      r -= p;
    }
    setText([...text, choice]);
  };
  return (
    <ExplainFigure title="Writing one word at a time" tryThis="Generate a few sentences at temperature 1. Then try 0.2 (always the safest word) and 3 (wild).">
      <Split ratio="1fr_1fr">
        <Side>
          <p className="min-h-[3.5rem] rounded-[4px] border border-rule p-3 text-lg">
            {text.join(" ").replace(" .", ".")}
            {!done && <span className="ml-1 inline-block w-2 animate-pulse text-ink-faint">▍</span>}
          </p>
          <div className="flex flex-wrap gap-2">
            <button type="button" className="btn btn-primary" onClick={pickNext} disabled={done}>
              Pick next word
            </button>
            <button type="button" className="btn" onClick={() => { setText(["the"]); setSeed(seed + 1); }}>
              Start again
            </button>
          </div>
          <Range label="Temperature:" value={temp} min={0.2} max={3} step={0.1} onChange={setTemp} format={(v) => v.toFixed(1)} />
        </Side>
        <Side>
          <p className="text-sm font-semibold">{done ? "Finished." : `Probabilities for the word after “${last}”`}</p>
          {!done && <HBars rows={probs.slice(0, 6).map((r) => ({ label: r.w === "." ? "(end)" : r.w, value: r.p }))} max={1} format={(v) => `${(v * 100).toFixed(0)}%`} />}
          <Story minLines={4}>
            {temp < 0.5
              ? "Low temperature sharpens the probabilities: the likeliest word nearly always wins. Safe and repetitive."
              : temp > 2
                ? "High temperature flattens them: unlikely words get a real chance. Creative, and soon nonsensical."
                : "The model predicts a probability for each possible next word, one is picked at random by those odds, appended, and the loop repeats."}
          </Story>
        </Side>
      </Split>
      <p className="mt-2 text-xs text-ink-faint">For clarity the probabilities here come from counting word pairs in 12 sentences. A real Transformer computes them with attention over the whole text so far, but the generation loop is exactly this.</p>
    </ExplainFigure>
  );
}
