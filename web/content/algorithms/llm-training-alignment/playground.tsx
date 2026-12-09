"use client";

import { useMemo, useState } from "react";
import { Note, PlaygroundFrame, PlaygroundLayout, Select, Stat, Stats } from "@/components/viz/Controls";
import { PlayerControls } from "@/components/viz/PlayerControls";
import { SeriesChart } from "@/components/viz/SeriesChart";
import { useStepper } from "@/lib/engine/useStepper";
import { loraParams, makeDelta, relativeError } from "@/lib/llm/lora";
import { softmax } from "@/lib/llm/sampling";
import { useHydrated } from "@/lib/viz/useHydrated";
import { ALIGN_DEFAULTS, DEMO_DIST, REPLIES, WEB_DIST, alignFor, entropyNats, expectedReward, kl, type AlignParams, type Phase } from "./algo";

const PHASES: { id: Phase; label: string; blurb: string }[] = [
  { id: "pretrain", label: "1. Pretrain", blurb: "Predict the next reply on web text. The model learns what people write, good and bad." },
  { id: "sft", label: "2. SFT", blurb: "Imitate curated, helpful demonstrations. Replies that never appear in them lose probability." },
  { id: "dpo", label: "3. Preference tuning (DPO)", blurb: "Raise the probability of preferred replies over rejected ones, while β keeps it near the SFT model." },
];

const D_TOY = 8;
const RANKS = [1, 2, 4, 8] as const;

export default function Playground() {
  const [params, setParams] = useState<AlignParams>(ALIGN_DEFAULTS);
  const [rank, setRank] = useState<(typeof RANKS)[number]>(2);
  const algo = useMemo(() => alignFor(params), [params]);
  const run = useStepper(algo, params, { initialSpeed: 15 });
  const s = run.state;
  const hydrated = useHydrated();

  const probs = useMemo(() => softmax(s.theta), [s.theta]);
  const target = s.phase === "dpo" ? s.refLogp.map(Math.exp) : s.phase === "sft" ? DEMO_DIST : WEB_DIST;
  const targetLabel = s.phase === "dpo" ? "SFT model (frozen reference)" : s.phase === "sft" ? "Demonstrations" : "Web text";
  const phase = PHASES.find((p) => p.id === s.phase)!;
  const klRef = s.phase === "dpo" && s.step > 0 ? kl(probs, target) : 0;

  const lora = useMemo(() => makeDelta(D_TOY, 2, 0.15, 5), []);
  const errCurve = useMemo(() => Array.from({ length: D_TOY + 1 }, (_, r) => ({ x: r, y: relativeError(lora, r) })), [lora]);
  const full = 4096 * 4096;

  return (
    <PlaygroundFrame>
      <PlaygroundLayout
        settings={
          <>
            <Select label="DPO β (tie to reference)" value={params.beta} options={[0.25, 0.5, 1, 2]} onChange={(beta) => setParams((p) => ({ ...p, beta }))} />
            <Select label="Learning rate" value={params.lr} options={[0.2, 0.5, 1]} onChange={(lr) => setParams((p) => ({ ...p, lr }))} />
            <div className="col-span-2 flex flex-col gap-1.5 lg:col-span-1">
              <span className="field-label">Stage</span>
              {PHASES.map((p) => (
                <span key={p.id} className={`text-sm ${p.id === s.phase && s.step > 0 ? "font-semibold" : "text-ink-soft"}`}>
                  {p.id === s.phase && s.step > 0 ? "▸ " : "  "}
                  {p.label}
                </span>
              ))}
            </div>
          </>
        }
        main={
          <div className="flex flex-col gap-4" aria-label="Policy over six candidate replies">
            <div>
              <h3 className="rail-heading">{s.step === 0 ? "Untrained policy (uniform)" : phase.label}</h3>
              {s.step > 0 && <p className="mb-2 text-xs text-ink-soft">{phase.blurb}</p>}
              <ul className="flex flex-col gap-1">
                {REPLIES.map((r, i) => (
                  <li key={r.text} className="grid grid-cols-[10rem_minmax(0,1fr)_3rem] items-center gap-2 text-sm">
                    <span className="truncate">{r.text}</span>
                    <span className="relative block h-4">
                      <span className="absolute inset-y-0 left-0 rounded-sm bg-[var(--rule)]" style={{ width: `${target[i] * 100}%` }} />
                      <span className="absolute inset-y-1 left-0 rounded-sm bg-[var(--ink-soft)]" style={{ width: `${probs[i] * 100}%` }} />
                    </span>
                    <span className="num text-right text-xs text-ink-soft">{(probs[i] * 100).toFixed(0)}%</span>
                  </li>
                ))}
              </ul>
              <p className="mt-1 text-xs text-ink-soft">Dark: the policy. Light: {targetLabel}.</p>
            </div>
            <Stats>
              <Stat label="Step" value={`${s.step} / ${3 * params.steps}`} />
              <Stat label="Expected reward" value={expectedReward(probs).toFixed(2)} />
              <Stat label="KL to SFT (nats)" value={s.phase === "dpo" ? klRef.toFixed(3) : "–"} />
            </Stats>
            <Note>Entropy {entropyNats(probs).toFixed(2)} nats. Watch pretraining copy the messy web, SFT sharpen it, then DPO trade extra reward against distance from the SFT model (smaller β allows more).</Note>
          </div>
        }
        side={
          <>
            <div>
              <h3 className="rail-heading">Reward and KL during training</h3>
              {hydrated && s.rewardTrail.length > 1 && (
                <SeriesChart
                  series={[
                    { label: "Expected reward", data: s.rewardTrail.map((y, x) => ({ x: x + 1, y })) },
                    { label: "KL to SFT (DPO only)", data: s.klTrail.map((y, x) => ({ x: x + 1, y })), dash: "4 3" },
                  ]}
                  height={110}
                  yRange={[Math.min(0, ...s.rewardTrail), Math.max(0.1, ...s.rewardTrail, ...s.klTrail)]}
                  markerX={s.step}
                  xLabel="training step"
                  label="Expected reward and KL divergence over training steps"
                />
              )}
              {s.rewardTrail.length <= 1 && <p className="text-sm text-ink-soft">Press Play.</p>}
            </div>
            <div aria-label="LoRA rank versus approximation error">
              <h3 className="rail-heading">LoRA: how small can the update be?</h3>
              <Select label="Rank r" value={rank} options={RANKS} onChange={setRank} />
              <p className="mt-2 text-xs text-ink-soft">
                For a 4096×4096 layer: {loraParams(4096, rank).toLocaleString("en-US")} trainable numbers instead of {full.toLocaleString("en-US")} ({((loraParams(4096, rank) / full) * 100).toFixed(2)}%).
              </p>
              {hydrated && <SeriesChart series={[{ label: "Toy 8×8 update: error left after rank r", data: errCurve }]} height={90} markerX={rank} xLabel="rank r" label="Relative approximation error of a toy weight update versus LoRA rank" />}
              <p className="mt-1 text-xs text-ink-soft">The toy update has two strong directions, so rank 2 already removes {((1 - relativeError(lora, 2)) * 100).toFixed(0)}% of it by norm. Real fine-tuning updates are similarly close to low rank.</p>
            </div>
          </>
        }
        transport={<PlayerControls run={run} stepLabel="Step" />}
      />
    </PlaygroundFrame>
  );
}
