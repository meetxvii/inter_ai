"use client";

import { useCallback, useMemo, useState } from "react";
import { Note, PlaygroundFrame, PlaygroundLayout, Select, Slider, Stat, Stats, Toggle } from "@/components/viz/Controls";
import { PlaneView } from "@/components/viz/PlaneView";
import { PlayerControls } from "@/components/viz/PlayerControls";
import { SeriesChart } from "@/components/viz/SeriesChart";
import { trailToArray } from "@/lib/engine/trail";
import { useStepper } from "@/lib/engine/useStepper";
import { mix, usePalette } from "@/lib/viz/palette";
import { DEFAULTS, OPTIMIZERS, OPT_KEYS, SURFACES, type Opt, type Params, type Surface, algo } from "./algo";

export default function Playground() {
  const [params, setParams] = useState<Params>(DEFAULTS);
  const set = <K extends keyof Params>(key: K) => (value: Params[K]) => setParams((p) => ({ ...p, [key]: value }));
  const [shown, setShown] = useState<Record<Opt, boolean>>({ sgd: true, momentum: true, nesterov: false, rmsprop: false, adam: true });
  const run = useStepper(algo, params, { initialSpeed: 15 });
  const s = run.state;
  const palette = usePalette();
  const S = SURFACES[params.surface];
  const colorOf = (o: Opt) => palette.categorical[OPT_KEYS.indexOf(o)];

  const fmax = useMemo(() => Math.max(S.f(S.extent[0], S.extent[2]), S.f(S.extent[1], S.extent[3]), S.f(S.extent[0], S.extent[3])), [S]);
  const fmin = useMemo(() => {
    let m = Infinity;
    for (let i = 0; i <= 60; i++) for (let j = 0; j <= 60; j++) m = Math.min(m, S.f(S.extent[0] + (i / 60) * (S.extent[1] - S.extent[0]), S.extent[2] + (j / 60) * (S.extent[3] - S.extent[2])));
    return m;
  }, [S]);
  const norm = useCallback((x: number, y: number) => Math.log1p(Math.max(0, S.f(x, y) - fmin)) / Math.log1p(fmax - fmin), [S, fmin, fmax]);
  const shade = useCallback((x: number, y: number) => mix(palette.raised, palette.inkFaint, Math.min(1, norm(x, y)) * 0.6), [norm, palette]);
  const contours = useMemo(() => [0.08, 0.2, 0.35, 0.5, 0.65, 0.8].map((level) => ({ f: norm, level, color: palette.inkFaint, width: 0.9 })), [norm, palette]);
  const paths = useMemo(() => Object.fromEntries(OPT_KEYS.map((o) => [o, trailToArray(s.runners[o].trail)])) as Record<Opt, { x: number; y: number; loss: number }[]>, [s.runners]);
  const visible = OPT_KEYS.filter((o) => shown[o]);

  return (
    <PlaygroundFrame>
      <PlaygroundLayout
        settings={
          <>
            <Select label="Surface" value={params.surface} options={Object.keys(SURFACES) as Surface[]} onChange={set("surface")} format={(k) => SURFACES[k].name} />
            <Select label="Learning rate" value={params.lr} options={[0.001, 0.01, 0.03, 0.1, 0.3, 0.6]} onChange={set("lr")} />
            <Slider label="Gradient noise" value={params.noise} min={0} max={2} step={0.1} onChange={set("noise")} format={(v) => v.toFixed(1)} />
            <div className="col-span-2 grid grid-cols-2 gap-x-3 lg:col-span-1 lg:grid-cols-1">
              {OPT_KEYS.map((o) => (
                <div key={o} className="flex items-center gap-2">
                  <span className="inline-block size-3 rounded-full" style={{ background: colorOf(o) }} aria-hidden="true" />
                  <Toggle label={OPTIMIZERS[o]} checked={shown[o]} onChange={(v) => setShown((prev) => ({ ...prev, [o]: v }))} />
                </div>
              ))}
            </div>
          </>
        }
        main={
          <>
            <PlaneView
              extent={S.extent}
              aspect={(S.extent[3] - S.extent[2]) / (S.extent[1] - S.extent[0])}
              shade={shade}
              contours={contours}
              resolution={70}
              points={visible.map((o) => ({ x: s.runners[o].p[0], y: s.runners[o].p[1], color: colorOf(o), r: 5.5 }))}
              overlay={visible.map((o) => (
                <polyline key={o} points={paths[o].map((p) => `${p.x},${p.y}`).join(" ")} fill="none" stroke={colorOf(o)} strokeWidth={2} vectorEffect="non-scaling-stroke" />
              ))}
              label={`${visible.length} optimizers on the ${S.name} surface after ${s.step} steps`}
            />
            <Note>Darker = higher loss. Each coloured line is one optimizer’s path from the shared start.</Note>
          </>
        }
        side={
          <>
            <SeriesChart
              series={visible.map((o) => ({ label: OPTIMIZERS[o], color: colorOf(o), data: paths[o].map((p, i) => ({ x: i, y: Math.log10(Math.max(p.loss - fmin, 1e-10)) })) }))}
              yRange={[-10, Math.log10(Math.max(fmax, 1))]}
              height={150}
              xLabel="step"
              label="log10 of the loss above the minimum, per optimizer"
            />
            <table className="w-full text-sm">
              <caption className="rail-heading text-left">Loss now</caption>
              <tbody>
                {visible.map((o) => (
                  <tr key={o} className="border-t border-rule">
                    <td className="py-1" style={{ color: colorOf(o) }}>{OPTIMIZERS[o]}</td>
                    <td className="text-right">{s.runners[o].diverged ? "diverged" : (S.f(...s.runners[o].p) - fmin).toExponential(1)}</td>
                  </tr>
                ))}
              </tbody>
            </table>
            <Stats>
              <Stat label="Step" value={String(s.step)} />
              <Stat label="Surface" value={S.name.split(" ")[0]} />
              <Stat label="Noise" value={params.noise.toFixed(1)} />
            </Stats>
          </>
        }
        transport={<PlayerControls run={run} />}
      />
    </PlaygroundFrame>
  );
}
