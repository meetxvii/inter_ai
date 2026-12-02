"use client";

import { useMemo, useState } from "react";
import { Note, PlaygroundFrame, PlaygroundLayout, Select, Stat, Stats } from "@/components/viz/Controls";
import { PlaneView } from "@/components/viz/PlaneView";
import { PlayerControls } from "@/components/viz/PlayerControls";
import { SeriesChart } from "@/components/viz/SeriesChart";
import { trailToArray } from "@/lib/engine/trail";
import { useStepper } from "@/lib/engine/useStepper";
import { usePalette } from "@/lib/viz/palette";
import { DEFAULTS, TOPICS, VOCAB, cosine, type Params, type Topic, algo, topicSimilarity } from "./algo";

const TOPIC_KEYS = Object.keys(TOPICS) as Topic[];

export default function Playground() {
  const [params, setParams] = useState<Params>(DEFAULTS);
  const set = <K extends keyof Params>(key: K) => (value: Params[K]) => setParams((p) => ({ ...p, [key]: value }));
  const [selected, setSelected] = useState(0);
  const run = useStepper(algo, params, { initialSpeed: 4 });
  const s = run.state;
  const palette = usePalette();
  const color = (t: Topic) => palette.categorical[TOPIC_KEYS.indexOf(t) + 2];
  const R = Math.max(1, ...s.W.map((v) => Math.max(Math.abs(v[0]), Math.abs(v[1])))) * 1.25;
  const extent: [number, number, number, number] = [-R, R, -R, R];
  const neighbours = useMemo(
    () => VOCAB.map((v, i) => ({ word: v.word, topic: v.topic, sim: cosine(s.W[selected], s.W[i]) })).filter((_, i) => i !== selected).sort((a, b) => b.sim - a.sim).slice(0, 5),
    [s.W, selected],
  );
  const sim = topicSimilarity(s.W);
  const trail = trailToArray(s.trail);

  return (
    <PlaygroundFrame>
      <PlaygroundLayout
        settings={
          <>
            <Select label="Context window" value={params.window} options={[1, 2, 3]} onChange={set("window")} />
            <Select label="Negatives per pair" value={params.negatives} options={[1, 3, 8]} onChange={set("negatives")} />
            <Select label="Learning rate" value={params.lr} options={[0.01, 0.05, 0.2]} onChange={set("lr")} />
            <Select label="Seed" value={params.seed} options={[1, 2, 3]} onChange={set("seed")} />
            <div className="col-span-2 text-xs leading-snug text-ink-soft lg:col-span-1">
              {TOPIC_KEYS.map((t) => (
                <span key={t} className="mr-3 inline-flex items-center gap-1.5">
                  <span className="inline-block size-2.5 rounded-full" style={{ background: color(t) }} />
                  {t}
                </span>
              ))}
            </div>
          </>
        }
        main={
          <>
            <PlaneView
              extent={extent}
              points={VOCAB.map((v, i) => ({ x: s.W[i][0], y: s.W[i][1], color: color(v.topic), r: i === selected ? 6 : 4, ring: i === selected }))}
              overlay={VOCAB.map((v, i) => (
                <text key={v.word} x={s.W[i][0]} y={-s.W[i][1] - R * 0.035} transform="scale(1,-1)" fontSize={R * 0.06} textAnchor="middle" fill="var(--ink)">
                  {v.word}
                </text>
              ))}
              onPick={(x, y) => {
                let best = 0;
                s.W.forEach((w, i) => { if (Math.hypot(w[0] - x, w[1] - y) < Math.hypot(s.W[best][0] - x, s.W[best][1] - y)) best = i; });
                setSelected(best);
              }}
              label={`2-D word vectors after ${s.epoch} epochs`}
            />
            <Note>Each word is a 2-D vector. Colours show the topic for your benefit only; the model never sees them. Click near a word to select it.</Note>
          </>
        }
        side={
          <>
            <div>
              <h3 className="rail-heading">Nearest to “{VOCAB[selected].word}” (cosine)</h3>
              <ol className="text-sm">
                {neighbours.map((n) => (
                  <li key={n.word} className="flex justify-between border-t border-rule py-1">
                    <span style={{ color: color(n.topic) }}>{n.word}</span>
                    <span className="font-semibold">{n.sim.toFixed(2)}</span>
                  </li>
                ))}
              </ol>
            </div>
            <SeriesChart series={[{ label: "Loss per pair", data: trail.map((t) => ({ x: t.epoch, y: t.loss })) }]} xLabel="epoch" label="Training loss" />
            <Stats>
              <Stat label="Epoch" value={String(s.epoch)} />
              <Stat label="Within topic" value={sim.within.toFixed(2)} />
              <Stat label="Across topics" value={sim.across.toFixed(2)} />
            </Stats>
          </>
        }
        transport={<PlayerControls run={run} stepLabel="Epoch" />}
      />
    </PlaygroundFrame>
  );
}
