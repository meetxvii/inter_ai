"use client";

/**
 * Mini-interactives for explain.mdx: words moving into meaningful places as
 * word2vec trains, nearest neighbours by cosine similarity, and a hand-made
 * map showing directions-as-meaning (analogies). Topic ids use the
 * categorical palette (categories, like cluster ids).
 */
import { useMemo, useState } from "react";
import { ExplainFigure } from "@/components/explain/ExplainFigure";
import { Choice, DataPlot, HBars, Range, Readout, Side, Split, Story } from "@/components/explain/widgets";
import { usePalette } from "@/lib/viz/palette";
import { DEFAULTS, TOPICS, type State, type Topic, VOCAB, algo, cosine, topicSimilarity } from "./algo";

const TOPIC_KEYS = Object.keys(TOPICS) as Topic[];

function train(): State[] {
  let s = algo.init(DEFAULTS);
  const out = [s];
  for (let i = 0; i < 60; i++) {
    s = algo.step(s);
    out.push(s);
  }
  return out;
}

/* ------------------------------------------------------------------ 1 */

/** Scrub through training: words that appear in similar sentences drift together. */
export function WordsFindTheirPlace() {
  const palette = usePalette();
  const states = useMemo(() => train(), []);
  const [epoch, setEpoch] = useState(0);
  const [pick, setPick] = useState(0);
  const s = states[epoch];
  const lim = Math.max(0.6, ...s.W.flat().map(Math.abs)) * 1.2;
  const centroid = (t: Topic) => {
    const ids = VOCAB.flatMap((v, i) => (v.topic === t ? [i] : []));
    return [ids.reduce((a, i) => a + s.W[i][0], 0) / ids.length, ids.reduce((a, i) => a + s.W[i][1], 0) / ids.length];
  };
  const { within, across } = topicSimilarity(s.W);
  const sims = VOCAB.map((v, i) => ({ word: v.word, topic: v.topic, sim: cosine(s.W[pick], s.W[i]), i }))
    .filter((r) => r.i !== pick)
    .sort((a, b) => b.sim - a.sim)
    .slice(0, 5);
  const color = (t: Topic) => palette.categorical[TOPIC_KEYS.indexOf(t) + 2];
  return (
    <ExplainFigure title="Teaching words where to live" tryThis="Drag training from 0 to 60. Then click a word to see its nearest neighbours.">
      <div className="flex flex-col gap-4">
        <DataPlot
          extent={[-lim / 0.62, lim / 0.62, -lim, lim]}
          aspect={0.62}
          label={`Word vectors after ${epoch} passes over the text`}
          onDown={(p) => {
            let best = 0;
            VOCAB.forEach((_, i) => {
              if (Math.hypot(s.W[i][0] - p.x, s.W[i][1] - p.y) < Math.hypot(s.W[best][0] - p.x, s.W[best][1] - p.y)) best = i;
            });
            setPick(best);
          }}
          render={(sc) => (
            <>
              {VOCAB.map((v, i) => (
                <g key={v.word}>
                  <line x1={sc.sx(0)} y1={sc.sy(0)} x2={sc.sx(s.W[i][0])} y2={sc.sy(s.W[i][1])} stroke={color(v.topic)} strokeOpacity={i === pick ? 0.9 : 0.15} strokeWidth={i === pick ? 2 : 1} />
                  <circle cx={sc.sx(s.W[i][0])} cy={sc.sy(s.W[i][1])} r={i === pick ? 6 : 4} fill={color(v.topic)} />
                  {(epoch === 0 || i === pick) && (
                    <text x={sc.sx(s.W[i][0]) + (i === pick && epoch > 0 ? 0 : 7)} y={sc.sy(s.W[i][1]) + (i === pick && epoch > 0 ? 22 : 4)} textAnchor={i === pick && epoch > 0 ? "middle" : "start"} fontSize={i === pick ? 13 : 11} fill="var(--ink)" fontWeight={i === pick ? 700 : 400}>
                      {v.word}
                    </text>
                  )}
                </g>
              ))}
              {epoch > 0 &&
                TOPIC_KEYS.map((t) => {
                  const [cx, cy] = centroid(t);
                  const n = Math.hypot(cx, cy) || 1;
                  const off = 26;
                  return (
                    <text key={t} x={sc.sx(cx) + (cx / n) * off} y={sc.sy(cy) - (cy / n) * off + 4} fontSize={12} textAnchor="middle" fontWeight={700} fill={color(t)}>
                      {t}
                    </text>
                  );
                })}
            </>
          )}
        />
        <div className="grid gap-4 sm:grid-cols-2">
        <Side>
          <Range label="Passes over the text:" value={epoch} min={0} max={states.length - 1} onChange={setEpoch} />
          <div className="flex flex-wrap gap-x-4 gap-y-1 text-xs">
            {TOPIC_KEYS.map((t) => (
              <span key={t} className="flex items-center gap-1.5">
                <span className="inline-block size-2.5 rounded-full" style={{ background: color(t) }} />
                {t}
              </span>
            ))}
          </div>
        </Side>
        <Side>
          <div>
            <p className="mb-2 text-sm font-semibold">Most similar to “{VOCAB[pick].word}”</p>
            <HBars rows={sims.map((r) => ({ label: r.word, value: Math.max(0, r.sim), color: color(r.topic) }))} max={1} />
          </div>
          <Readout items={[{ label: "Similarity within a topic", value: within.toFixed(2) }, { label: "Across topics", value: across.toFixed(2) }]} />
          <Story minLines={4}>
            {epoch === 0
              ? "Every word starts at a random spot. Nothing means anything yet."
              : "The only rule: words that appear near each other in sentences pull together, random pairs push apart. Nobody told it the topics, yet animals, colours and numbers each claim their own direction."}
          </Story>
        </Side>
        </div>
      </div>
    </ExplainFigure>
  );
}

/* ------------------------------------------------------------------ 2 */

type Analogy = "royal" | "capital" | "tense";
/** Hand-placed 2-D points: one axis per idea, so directions carry meaning. */
const MAPS: Record<Analogy, { pts: Record<string, [number, number]>; a: [string, string]; b: [string, string]; xAxis: string; yAxis: string; text: string }> = {
  royal: {
    pts: { man: [-0.7, -0.6], woman: [0.7, -0.6], king: [-0.7, 0.8], queen: [0.7, 0.8], boy: [-0.55, -1.1], girl: [0.55, -1.1] },
    a: ["man", "king"],
    b: ["woman", "queen"],
    xAxis: "← male · female →",
    yAxis: "royalty ↑",
    text: "king − man + woman lands next to queen: the step from man to king (‘add royalty’) is the same step from woman to queen.",
  },
  capital: {
    pts: { France: [-0.9, -0.5], Paris: [-0.6, 0.7], Japan: [0.4, -0.7], Tokyo: [0.7, 0.5], Italy: [-0.3, -0.9], Rome: [0, 0.3] },
    a: ["France", "Paris"],
    b: ["Japan", "Tokyo"],
    xAxis: "← Europe · Asia →",
    yAxis: "capital city of ↑",
    text: "Paris − France + Japan lands next to Tokyo: ‘capital of’ is a direction.",
  },
  tense: {
    pts: { walk: [-0.8, -0.6], walked: [-0.8, 0.6], swim: [0.2, -0.6], swam: [0.2, 0.6], run: [0.9, -0.5], ran: [0.9, 0.7] },
    a: ["walk", "walked"],
    b: ["swim", "swam"],
    xAxis: "different verbs →",
    yAxis: "past tense ↑",
    text: "walked − walk + swim lands next to swam: ‘past tense’ is a direction too, even for irregular verbs.",
  },
};

export function DirectionsHaveMeaning() {
  const [which, setWhich] = useState<Analogy>("royal");
  const m = MAPS[which];
  const [a0, a1] = m.a.map((w) => m.pts[w]);
  const b0 = m.pts[m.b[0]];
  const guess: [number, number] = [b0[0] + a1[0] - a0[0], b0[1] + a1[1] - a0[1]];
  return (
    <ExplainFigure title="Directions that mean something" tryThis="Switch between the three analogies. The two arrows always point the same way.">
      <div className="mb-3">
        <Choice label="Analogy" options={["royal", "capital", "tense"] as const} value={which} onChange={setWhich} format={(k) => (k === "royal" ? "King and queen" : k === "capital" ? "Capitals" : "Past tense")} />
      </div>
      <Split ratio="1.2fr_1fr">
        <DataPlot
          extent={[-1.4, 1.4, -1.4, 1.2]}
          aspect={0.85}
          axes={false}
          label="Words placed so that the same direction means the same relationship"
          render={(s) => {
            const arrow = (p: [number, number], q: [number, number], dashed?: boolean) => (
              <line x1={s.sx(p[0])} y1={s.sy(p[1])} x2={s.sx(q[0])} y2={s.sy(q[1])} stroke="var(--ink)" strokeWidth={2} strokeDasharray={dashed ? "6 4" : undefined} markerEnd="url(#emb-arrow)" />
            );
            return (
              <>
                <defs>
                  <marker id="emb-arrow" viewBox="0 0 8 8" refX="7" refY="4" markerWidth="7" markerHeight="7" orient="auto">
                    <path d="M0,0 L8,4 L0,8 z" fill="var(--ink)" />
                  </marker>
                </defs>
                {arrow(a0, a1)}
                {arrow(b0, guess, true)}
                {Object.entries(m.pts).map(([w, [x, y]]) => (
                  <g key={w}>
                    <circle cx={s.sx(x)} cy={s.sy(y)} r={5} fill="var(--ink)" />
                    <text x={s.sx(x) + 8} y={s.sy(y) + 4} fontSize={13} fill="var(--ink)">{w}</text>
                  </g>
                ))}
                <circle cx={s.sx(guess[0])} cy={s.sy(guess[1])} r={11} fill="none" stroke="var(--ink)" strokeWidth={1.5} strokeDasharray="3 3" />
                <text x={6} y={s.H - 8} fontSize={11} fill="var(--ink-faint)">{m.xAxis}</text>
                <text x={6} y={14} fontSize={11} fill="var(--ink-faint)">{m.yAxis}</text>
              </>
            );
          }}
        />
        <Side>
          <Story minLines={5}>{m.text}</Story>
          <p className="text-xs leading-snug text-ink-faint">
            This map is hand-drawn in 2 dimensions to show the idea. Real embeddings have hundreds of dimensions, learned from text, and analogies work approximately and not for every pair.
          </p>
        </Side>
      </Split>
    </ExplainFigure>
  );
}

/* ------------------------------------------------------------------ 3 */

/** One-hot (a list as long as the vocabulary) vs a dense embedding. */
export function OneHotVsDense() {
  const [vocab, setVocab] = useState(50000);
  const dims = 300;
  return (
    <ExplainFigure title="Why not just number the words?" tryThis="Raise the vocabulary size. Look at how long each word’s list becomes.">
      <Split ratio="1fr_1fr">
        <Side>
          <Range label="Vocabulary size:" value={vocab} min={1000} max={200000} step={1000} onChange={setVocab} format={(v) => v.toLocaleString("en-US")} />
          <Readout
            items={[
              { label: "One-hot: numbers per word", value: vocab.toLocaleString("en-US") },
              { label: "…of which are not zero", value: "1" },
              { label: "Embedding: numbers per word", value: String(dims) },
            ]}
          />
        </Side>
        <Story minLines={7}>
          A one-hot vector gives every word its own slot: “cat” is a 1 in slot 8,412 and zeros everywhere else. It is huge, almost entirely empty, and says nothing about meaning: “cat” is exactly as different from “kitten” as from “carburettor”. An embedding packs each word into a few hundred numbers where similar words get similar numbers.
        </Story>
      </Split>
    </ExplainFigure>
  );
}

