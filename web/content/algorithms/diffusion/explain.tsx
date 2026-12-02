"use client";

/**
 * Mini-interactives for explain.mdx: the forward process dissolving a picture
 * and a point cloud into noise, a single denoising guess at different noise
 * levels, and generation from pure noise (animated, on request).
 * Uses the page's exact denoiser (weighted average of training points).
 */
import { useEffect, useMemo, useState } from "react";
import { ExplainFigure } from "@/components/explain/ExplainFigure";
import { DataPlot, Range, Readout, Side, Split, Story } from "@/components/explain/widgets";
import { createRng } from "@/lib/engine/random";
import { useHydrated } from "@/lib/viz/useHydrated";
import { ALPHA_BAR, DEFAULTS, type State, T, type XY, algo, denoise, noised, trainingData } from "./algo";

const DATA = trainingData("moons");

/** A 16×16 smiley, values in [−1, 1]. */
const FACE: number[][] = Array.from({ length: 16 }, (_, r) =>
  Array.from({ length: 16 }, (_, c) => {
    const dx = c - 7.5;
    const dy = r - 7.5;
    const d = Math.hypot(dx, dy);
    const eye = Math.hypot(c - 5, r - 5.5) < 1.3 || Math.hypot(c - 10, r - 5.5) < 1.3;
    const mouth = r >= 9 && r <= 11 && Math.abs(Math.hypot(dx, r - 6) - 4.5) < 0.9;
    return d > 7.2 ? -1 : eye || mouth ? -0.8 : 0.9;
  }),
);

function Pixels({ img, label }: { img: number[][]; label: string }) {
  // Pixel shades come from Math.sqrt/log/cos noise: render after hydration only (see useHydrated).
  const hydrated = useHydrated();
  const n = img.length;
  if (!hydrated) return <div className="aspect-square w-full rounded-[3px] border border-rule" aria-hidden="true" />;
  return (
    <svg viewBox={`0 0 ${n} ${n}`} className="block h-auto w-full rounded-[3px] border border-rule" role="img" aria-label={label} shapeRendering="crispEdges">
      {img.map((row, r) =>
        row.map((v, c) => {
          const g = Math.round(((Math.max(-1.5, Math.min(1.5, v)) + 1.5) / 3) * 255);
          return <rect key={`${r}-${c}`} x={c} y={r} width={1} height={1} fill={`rgb(${g},${g},${g})`} />;
        }),
      )}
    </svg>
  );
}

/* ------------------------------------------------------------------ 1 */

/** Slide the noise level: picture and points dissolve into static. */
export function DissolveIntoNoise() {
  const [t, setT] = useState(0);
  const a = t === 0 ? 1 : ALPHA_BAR[t - 1];
  const img = useMemo(() => {
    const rng = createRng(9);
    return FACE.map((row) => row.map((v) => Math.sqrt(a) * v + Math.sqrt(1 - a) * rng.normal()));
  }, [a]);
  const pts = useMemo(() => (t === 0 ? DATA : noised(DATA, t - 1, 5)), [t]);
  return (
    <ExplainFigure title="Adding noise, a little at a time" tryThis="Slide from 0 to 100 steps. Around which step can you no longer tell what the picture was?">
      <div className="grid grid-cols-2 gap-4">
        <div>
          <p className="mb-1 text-xs font-semibold">A tiny picture</p>
          <Pixels img={img} label={`A 16 by 16 picture after ${t} noise steps`} />
        </div>
        <div>
          <p className="mb-1 text-xs font-semibold">Points (each is a 2-number “picture”)</p>
          <DataPlot
            extent={[-3, 3, -3, 3]}
            aspect={1}
            axes={false}
            label={`Training points after ${t} noise steps`}
            render={(s) => (
              <>
                {pts.map(([x, y], i) => (
                  <circle key={i} cx={s.sx(x)} cy={s.sy(y)} r={2.6} fill="var(--ink)" fillOpacity={0.65} />
                ))}
              </>
            )}
          />
        </div>
      </div>
      <div className="mt-4 grid gap-4 sm:grid-cols-2">
        <Range label="Noise steps:" value={t} min={0} max={T} onChange={setT} />
        <Readout items={[{ label: "Signal left", value: `${(Math.sqrt(a) * 100).toFixed(0)}%` }, { label: "Noise", value: `${(Math.sqrt(1 - a) * 100).toFixed(0)}%` }]} />
      </div>
    </ExplainFigure>
  );
}

/* ------------------------------------------------------------------ 2 */

/** Click anywhere: the denoiser's best guess of the clean point, at the chosen noise level. */
export function OneDenoisingGuess() {
  const [p, setP] = useState<XY>([1.6, 1.2]);
  const [t, setT] = useState(70);
  const guess = denoise(DATA, p, t, 1);
  const sa = Math.sqrt(ALPHA_BAR[t]);
  return (
    <ExplainFigure title="One denoising guess" tryThis="Click a spot far from the data. At high noise the guess lands in the middle of everything; lower the noise and it snaps onto the nearest moon.">
      <Split ratio="1.2fr_1fr">
        <DataPlot
          extent={[-2.2, 2.2, -1.8, 1.8]}
          aspect={0.82}
          axes={false}
          label="Training points, a clicked noisy point and the denoiser's guess of where it came from"
          onDown={(q) => setP([q.x, q.y])}
          render={(s) => (
            <>
              {DATA.map(([x, y], i) => (
                <circle key={i} cx={s.sx(x)} cy={s.sy(y)} r={2.6} fill="var(--ink-faint)" />
              ))}
              <line x1={s.sx(p[0])} y1={s.sy(p[1])} x2={s.sx(guess[0])} y2={s.sy(guess[1])} stroke="var(--ink)" strokeWidth={2} strokeDasharray="5 4" />
              <circle cx={s.sx(p[0])} cy={s.sy(p[1])} r={6} fill="none" stroke="var(--ink)" strokeWidth={2} />
              <circle cx={s.sx(guess[0])} cy={s.sy(guess[1])} r={6} fill="var(--ink)" />
            </>
          )}
        />
        <Side>
          <Range label="How noisy we think it is (step):" value={t} min={1} max={T - 1} onChange={setT} />
          <Readout items={[{ label: "Signal left at this step", value: `${(sa * 100).toFixed(0)}%` }]} />
          <Story minLines={7}>
            {t > 60
              ? "Very noisy: the point could have come from almost anywhere, so the best guess is a blend of all the training points, near the middle. This is where the big shapes get decided."
              : t > 20
                ? "Medium noise: only the nearby part of the data is plausible, so the guess moves toward the closer moon."
                : "Little noise: the point must have come from very close by, so the guess snaps onto the nearest training points. This is where fine detail is filled in."}
          </Story>
        </Side>
      </Split>
    </ExplainFigure>
  );
}

/* ------------------------------------------------------------------ 3 */

const PER_FRAME = 2;

/** Start from 300 random points and denoise step by step. */
export function FromNoiseToData() {
  const [run, setRun] = useState(0);
  return (
    <ExplainFigure title="Generating from pure noise" tryThis="Press Generate and watch the cloud of random points organise itself into the two moons.">
      <div className="mb-3">
        <button type="button" className="btn btn-primary" onClick={() => setRun(run + 1)}>
          {run ? "Generate again" : "Generate"}
        </button>
      </div>
      {run ? <Generation key={run} seed={run} /> : <p className="text-sm text-ink-soft">300 points will start as pure random noise and be denoised over {T} small steps.</p>}
    </ExplainFigure>
  );
}

function Generation({ seed }: { seed: number }) {
  const [s, setS] = useState<State>(() => algo.init({ ...DEFAULTS, seed }));
  useEffect(() => {
    let cur = algo.init({ ...DEFAULTS, seed });
    let raf = 0;
    const tick = () => {
      for (let i = 0; i < PER_FRAME && !algo.isDone!(cur); i++) cur = algo.step(cur);
      setS(cur);
      if (!algo.isDone!(cur)) raf = requestAnimationFrame(tick);
    };
    raf = requestAnimationFrame(tick);
    return () => cancelAnimationFrame(raf);
  }, [seed]);
  const done = algo.isDone!(s);
  return (
    <Split ratio="1.2fr_1fr">
      <DataPlot
        extent={[-3, 3, -2.4, 2.4]}
        aspect={0.8}
        axes={false}
        label="Generated points moving from noise toward the data"
        render={(sc) => (
          <>
            {s.trails.map((tr, i) => (
              <path key={`t${i}`} d={tr.map(([x, y], k) => `${k === 0 ? "M" : "L"}${sc.sx(x).toFixed(1)},${sc.sy(y).toFixed(1)}`).join("")} fill="none" stroke="var(--ink-faint)" strokeWidth={1} />
            ))}
            {s.samples.map(([x, y], i) => (
              <circle key={i} cx={sc.sx(x)} cy={sc.sy(y)} r={2.4} fill="var(--ink)" fillOpacity={0.7} />
            ))}
          </>
        )}
      />
      <Side>
        <Readout items={[{ label: "Noise steps remaining", value: String(done ? 0 : s.t + 1) }]} />
        <Story minLines={6}>
          {done
            ? "Done: random noise turned into points that look like the training data. Grey lines trace a few points’ journeys: big moves early, small adjustments at the end."
            : s.t > 60
              ? "Early steps: the points drift toward the overall middle and the rough shape forms."
              : "Later steps: each point commits to one moon and settles onto it."}
        </Story>
      </Side>
    </Split>
  );
}
