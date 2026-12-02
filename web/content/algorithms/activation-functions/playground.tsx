"use client";

import { useMemo, useState } from "react";
import { Note, PlaygroundFrame, PlaygroundLayout, Select, Slider, Stat, Stats } from "@/components/viz/Controls";
import { FunctionPlot } from "@/components/viz/FunctionPlot";
import { SeriesChart } from "@/components/viz/SeriesChart";
import { usePalette } from "@/lib/viz/palette";
import { ACTS, type ActName, df, f, gradientByLayer } from "./algo";

const NAMES = Object.keys(ACTS) as ActName[];

export default function Playground() {
  const [act, setAct] = useState<ActName>("relu");
  const [depth, setDepth] = useState(20);
  const [init, setInit] = useState<"recommended" | "xavier">("recommended");
  const palette = usePalette();
  const names = NAMES;
  const curves = useMemo(() => NAMES.map((a) => ({ a, g: gradientByLayer(a, depth, init) })), [depth, init]);
  const current = curves.find((c) => c.a === act)!;
  const ratio = current.g[0] / current.g[depth - 1];

  return (
    <PlaygroundFrame>
      <PlaygroundLayout
        settings={
          <>
            <Select label="Activation" value={act} options={names} onChange={setAct} format={(a) => ACTS[a]} />
            <Slider label="Depth (layers)" value={depth} min={2} max={30} step={1} onChange={setDepth} />
            <Select label="Initialisation" value={init} options={["recommended", "xavier"] as const} onChange={setInit} format={(v) => (v === "recommended" ? "Matched to activation" : "Xavier for all")} />
          </>
        }
        main={
          <>
            <FunctionPlot
              points={[]}
              extent={[-4, 4, -1.5, 3]}
              curves={[
                { f: (z) => f(act, z), color: "var(--fwd)", width: 3 },
                { f: (z) => df(act, z), color: "var(--ink)", width: 2, dash: "6 4" },
              ]}
              label={`${ACTS[act]} and its derivative`}
            />
            <Note>
              <span className="font-semibold text-fwd">Blue</span>: {ACTS[act]}. Dashed: its slope, the factor every gradient gets multiplied by on the way back.
            </Note>
          </>
        }
        side={
          <>
            <SeriesChart
              series={curves.map((c, i) => ({
                label: ACTS[c.a],
                data: c.g.map((v, l) => ({ x: l + 1, y: Math.log10(Math.max(v, 1e-12)) })),
                color: c.a === act ? "var(--ink)" : palette.categorical[i % palette.categorical.length],
                dash: c.a === act ? undefined : "3 3",
              }))}
              yRange={[-12, 3]}
              height={160}
              xLabel="layer (1 = first)"
              label="log10 of the gradient norm reaching each layer"
            />
            <Note>Gradient size reaching each layer (log scale, solid = selected). Lines sinking toward layer 1 are vanishing gradients.</Note>
            <Stats>
              <Stat label="Max slope" value={Math.max(...Array.from({ length: 161 }, (_, i) => df(act, -4 + i * 0.05))).toFixed(2)} />
              <Stat label="Layer 1 ÷ top" value={ratio < 1e-3 || ratio > 1e3 ? ratio.toExponential(0) : ratio.toFixed(2)} />
              <Stat label="Depth" value={String(depth)} />
            </Stats>
          </>
        }
      />
    </PlaygroundFrame>
  );
}
