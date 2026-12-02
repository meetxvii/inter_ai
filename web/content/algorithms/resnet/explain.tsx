"use client";

/**
 * Mini-interactives for explain.mdx: signals passing through many blocks
 * (rewrite vs edit), the learning signal reaching each block, and a training
 * race between a plain and a residual deep network.
 */
import { useEffect, useMemo, useState } from "react";
import { ExplainFigure } from "@/components/explain/ExplainFigure";
import { Bars, Choice, DataPlot, Range, Readout, Side, Split, Story, curvePath } from "@/components/explain/widgets";
import { SeriesChart } from "@/components/viz/SeriesChart";
import { createRng } from "@/lib/engine/random";
import { trailToArray } from "@/lib/engine/trail";
import { DEFAULTS, type State, algo, gradientProfile, runPlain, runResid } from "./algo";

/* ------------------------------------------------------------------ 1 */

const STARTS = [-0.9, -0.55, -0.2, 0.15, 0.5, 0.85];
const BLOCKS = 30;

/** Six inputs pushed through 30 one-number blocks: replace (plain) vs add a correction (residual). */
export function EditNotRewrite() {
  const [mode, setMode] = useState<"plain" | "resid">("plain");
  const [strength, setStrength] = useState(1);
  const paths = useMemo(() => {
    const rng = createRng(17);
    const ws = Array.from({ length: BLOCKS }, () => ({ w: strength * (0.6 + rng.next() * 0.8) * (rng.next() < 0.5 ? -1 : 1), b: (rng.next() - 0.5) * 0.3, v: (rng.next() - 0.5) * 0.15 }));
    return STARTS.map((x0) => {
      const out = [x0];
      let h = x0;
      for (const { w, b, v } of ws) {
        h = mode === "plain" ? Math.tanh(w * h + b) : h + v * Math.tanh(w * h + b);
        out.push(h);
      }
      return out;
    });
  }, [mode, strength]);
  const finals = paths.map((p) => p[p.length - 1]);
  const spread = Math.max(...finals) - Math.min(...finals);
  return (
    <ExplainFigure title="Rewrite the message, or edit it?" tryThis="Compare the two modes. In plain mode, try different weight strengths: can six different inputs stay different for 30 blocks?">
      <div className="mb-3">
        <Choice label="Block type" options={["plain", "resid"] as const} value={mode} onChange={setMode} format={(m) => (m === "plain" ? "Plain: each block replaces" : "Residual: each block adds an edit")} />
      </div>
      <Split ratio="1.2fr_1fr">
        <DataPlot
          extent={[0, BLOCKS, -1.3, 1.3]}
          aspect={0.6}
          label="Six input values traced through thirty blocks"
          render={(s) => (
            <>
              {paths.map((p, i) => (
                <path key={i} d={p.map((v, l) => `${l === 0 ? "M" : "L"}${s.sx(l).toFixed(1)},${s.sy(Math.max(-1.3, Math.min(1.3, v))).toFixed(1)}`).join("")} fill="none" stroke="var(--ink)" strokeOpacity={0.35 + i * 0.1} strokeWidth={2} />
              ))}
              <text x={s.W - 6} y={s.H - 6} fontSize={11} textAnchor="end" fill="var(--ink-faint)">block →</text>
            </>
          )}
        />
        <Side>
          {mode === "plain" && <Range label="Weight strength:" value={strength} min={0.4} max={2.5} step={0.1} onChange={setStrength} format={(v) => v.toFixed(1)} />}
          <Readout items={[{ label: "Spread of the six inputs at the start", value: (STARTS[5] - STARTS[0]).toFixed(2) }, { label: "…after 30 blocks", value: spread.toFixed(2) }]} />
          <Story minLines={7}>
            {mode === "plain"
              ? "Each plain block throws away its input and writes a new value. After 30 rewrites the six lines have either collapsed into one or snapped into a couple of clumps: the information about which input you started from is gone, like a message passed through 30 people."
              : "Each residual block keeps its input and only adds a small correction. The lines stay distinct all the way: early information survives, and each block can make a small, useful change."}
          </Story>
        </Side>
      </Split>
    </ExplainFigure>
  );
}

/* ------------------------------------------------------------------ 2 */

/** Learning signal reaching each block at the start of training. */
export function ExpressLane() {
  const [depth, setDepth] = useState(20);
  const prof = useMemo(() => gradientProfile({ ...DEFAULTS, depth }), [depth]);
  const norm = (a: number[]) => a.map((v) => Math.max(0, Math.log10(Math.max(v, 1e-12)) + 8));
  const ratio = (a: number[]) => a[0] / Math.max(a[a.length - 1], 1e-30);
  const fmt = (v: number) => (v >= 0.01 && v < 1000 ? v.toPrecision(2) : v.toExponential(0));
  const labels = prof.plain.map((_, i) => (i === 0 || (i + 1) % 5 === 0 ? String(i + 1) : ""));
  return (
    <ExplainFigure title="How much learning signal reaches each block?" tryThis="Raise the depth from 6 to 40 and compare the first block with the last in each row.">
      <Split ratio="1.2fr_1fr">
        <div className="flex min-w-0 flex-col gap-4">
          <Bars values={norm(prof.plain)} labels={labels} highlight={0} format={() => ""} caption="Plain network: gradient size per block (log scale), block 1 on the left" height={5} />
          <Bars values={norm(prof.resid)} labels={labels} highlight={0} format={() => ""} caption="Residual network: gradient size per block (log scale)" height={5} />
        </div>
        <Side>
          <Range label="Blocks:" value={depth} min={6} max={40} step={2} onChange={setDepth} />
          <Readout
            items={[
              { label: "Plain: block 1 vs last block", value: `${fmt(ratio(prof.plain))}×` },
              { label: "Residual: block 1 vs last block", value: `${fmt(ratio(prof.resid))}×` },
            ]}
          />
          <Story minLines={6}>
            In the plain network the learning signal has to squeeze back through every layer, shrinking each time, so the first blocks hear almost nothing. The residual network’s shortcuts are an express lane: the signal reaches the first block at full strength, however deep the network.
          </Story>
        </Side>
      </Split>
    </ExplainFigure>
  );
}

/* ------------------------------------------------------------------ 3 */

const RACE_STEPS = 300;
const PER_FRAME = 6;

/** Train a plain and a residual network of the same depth on the same curve. */
export function TrainingRace() {
  const [depth, setDepth] = useState(20);
  const [go, setGo] = useState(false);
  return (
    <ExplainFigure title="Same depth, same data: plain vs residual" tryThis="Train at depth 4, then at 20 and 30.">
      <div className="mb-3 flex flex-wrap items-end gap-3">
        <div className="min-w-[12rem] flex-1">
          <Range label="Blocks:" value={depth} min={4} max={30} step={2} onChange={(v) => { setDepth(v); setGo(false); }} />
        </div>
        <button type="button" className="btn btn-primary" onClick={() => setGo(true)} disabled={go}>
          {go ? "Trained" : `Train both (${RACE_STEPS} steps)`}
        </button>
      </div>
      {go ? <RaceResult depth={depth} /> : <p className="text-sm text-ink-soft">Press train: both networks learn to draw the same wavy curve, with the same optimiser, step size and number of steps.</p>}
    </ExplainFigure>
  );
}

function RaceResult({ depth }: { depth: number }) {
  const [s, setS] = useState<State>(() => algo.init({ ...DEFAULTS, depth, plainAct: "tanh" }));
  // Train a few steps per animation frame so the page stays responsive and the curves visibly learn.
  useEffect(() => {
    let cur = algo.init({ ...DEFAULTS, depth, plainAct: "tanh" });
    let raf = 0;
    const tick = () => {
      for (let i = 0; i < PER_FRAME && cur.step < RACE_STEPS; i++) cur = algo.step(cur);
      setS(cur);
      if (cur.step < RACE_STEPS) raf = requestAnimationFrame(tick);
    };
    raf = requestAnimationFrame(tick);
    return () => cancelAnimationFrame(raf);
  }, [depth]);
  const trail = trailToArray(s.trail);
  const L = s.params.depth;
  return (
    <Split>
      <DataPlot
        extent={[-1.1, 1.1, -1.2, 1.2]}
        aspect={0.7}
        label="Target curve with the plain network's fit (solid) and the residual network's fit (dashed)"
        render={(sc) => (
          <>
            {s.xs.map((x, i) => (
              <circle key={i} cx={sc.sx(x)} cy={sc.sy(s.ys[i])} r={2.6} fill="var(--ink-faint)" />
            ))}
            <path d={curvePath(sc, (x) => runPlain(s.plain.p, L, "tanh", x), 200)} fill="none" stroke="var(--ink)" strokeWidth={2} />
            <path d={curvePath(sc, (x) => runResid(s.resid.p, L, x), 200)} fill="none" stroke="var(--ink)" strokeWidth={2.5} strokeDasharray="6 4" />
          </>
        )}
      />
      <Side>
        <SeriesChart
          series={[
            { label: "plain", data: trail.map((t) => ({ x: t.step, y: t.plain })) },
            { label: "residual", data: trail.map((t) => ({ x: t.step, y: t.resid })), dash: "6 4" },
          ]}
          yRange={[0, 0.4]}
          xLabel={`step ${s.step} of ${RACE_STEPS} →`}
          label="Training error over steps for both networks"
        />
        <Readout items={[{ label: "Plain: error", value: (s.plainLoss * 100).toFixed(1) }, { label: "Residual: error", value: (s.residLoss * 100).toFixed(1) }]} />
        <Story minLines={4}>
          {depth <= 6
            ? "Shallow: both networks learn the curve. Depth isn’t a problem yet."
            : "Deep: the residual network (dashed) learns the curve, while the plain one struggles to get going, even though it has the same number of layers and could in principle do anything the shallow one can."}
        </Story>
      </Side>
    </Split>
  );
}
