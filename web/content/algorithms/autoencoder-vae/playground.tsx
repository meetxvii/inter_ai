"use client";

import { useMemo, useState } from "react";
import { Note, PlaygroundFrame, PlaygroundLayout, Select, Stat, Stats } from "@/components/viz/Controls";
import { PlaneView, type PlanePoint } from "@/components/viz/PlaneView";
import { PlayerControls } from "@/components/viz/PlayerControls";
import { SeriesChart } from "@/components/viz/SeriesChart";
import { createRng } from "@/lib/engine/random";
import { trailToArray } from "@/lib/engine/trail";
import { useStepper } from "@/lib/engine/useStepper";
import { usePalette } from "@/lib/viz/palette";
import { DEFAULTS, SHAPES, type Params, type Shape, algo, decode, encode } from "./algo";

export default function Playground() {
  const [params, setParams] = useState<Params>(DEFAULTS);
  const set = <K extends keyof Params>(key: K) => (value: Params[K]) => setParams((p) => ({ ...p, [key]: value }));
  const run = useStepper(algo, params, { initialSpeed: 60 });
  const s = run.state;
  const palette = usePalette();
  const recon = s.data.map((p) => decode(s.dec, encode(s.enc, p)[0]));
  const manifold = useMemo(() => Array.from({ length: 121 }, (_, i) => decode(s.dec, -3 + i * 0.05)), [s.dec]);
  const samples = useMemo(() => {
    if (params.mode !== "vae") return [];
    const rng = createRng(5);
    return Array.from({ length: 120 }, () => decode(s.dec, rng.normal()));
  }, [s.dec, params.mode]);
  const points: PlanePoint[] = [
    ...s.data.map((p) => ({ x: p.x, y: p.y, color: palette.ink, r: 2.6 })),
    ...recon.map(([x, y]) => ({ x, y, color: palette.fwd, r: 2.6 })),
    ...samples.map(([x, y]) => ({ x, y, color: palette.bwd, hollow: true, r: 3 })),
  ];
  const trail = trailToArray(s.trail).filter((t) => Number.isFinite(t.recon));

  return (
    <PlaygroundFrame>
      <PlaygroundLayout
        settings={
          <>
            <Select label="Data" value={params.shape} options={Object.keys(SHAPES) as Shape[]} onChange={set("shape")} format={(k) => SHAPES[k]} />
            <Select label="Model" value={params.mode} options={["ae", "vae"] as const} onChange={set("mode")} format={(m) => (m === "ae" ? "Autoencoder" : "Variational (VAE)")} />
            {params.mode === "vae" && <Select label="KL weight β" value={params.beta} options={[0.002, 0.02, 0.1, 0.5]} onChange={set("beta")} />}
            <Select label="Learning rate" value={params.lr} options={[0.003, 0.01, 0.03]} onChange={set("lr")} />
            <Select label="Seed" value={params.seed} options={[1, 2, 3]} onChange={set("seed")} />
          </>
        }
        main={
          <>
            <PlaneView
              extent={[-1.6, 1.6, -1.6, 1.6]}
              points={points}
              overlay={
                <>
                  <polyline points={manifold.map(([x, y]) => `${x},${y}`).join(" ")} fill="none" stroke="var(--fwd)" strokeWidth={2} strokeOpacity={0.7} vectorEffect="non-scaling-stroke" />
                  {s.data.map((p, i) => <line key={i} x1={p.x} y1={p.y} x2={recon[i][0]} y2={recon[i][1]} stroke="var(--ink-faint)" strokeWidth={0.75} vectorEffect="non-scaling-stroke" />)}
                </>
              }
              label={`${params.mode === "ae" ? "Autoencoder" : "VAE"} reconstructions after ${s.step} steps`}
            />
            <Note>
              Ink: data. <span className="font-semibold text-fwd">Blue</span>: reconstructions through a 1-number code, and the line is everything the decoder can produce (the learned curve).
              {params.mode === "vae" && <> <span className="font-semibold text-bwd">Orange rings</span>: brand-new samples decoded from random z ~ N(0, 1).</>}
            </Note>
          </>
        }
        side={
          <>
            <SeriesChart
              series={[
                { label: "Reconstruction error", data: trail.map((t) => ({ x: t.step, y: t.recon })) },
                ...(params.mode === "vae" ? [{ label: "KL to N(0, 1)", data: trail.map((t) => ({ x: t.step, y: t.kl })), color: "var(--bwd)", dash: "5 4" }] : []),
              ]}
              yRange={[0, 1]}
              xLabel="step"
              label="Training losses"
            />
            <Stats>
              <Stat label="Step" value={String(s.step)} />
              <Stat label="Recon. error" value={Number.isFinite(s.recon) ? s.recon.toFixed(3) : "–"} />
              <Stat label="KL" value={params.mode === "vae" ? s.kl.toFixed(2) : "n/a"} />
            </Stats>
          </>
        }
        transport={<PlayerControls run={run} />}
      />
    </PlaygroundFrame>
  );
}
