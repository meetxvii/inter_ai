"use client";

/**
 * Mini-interactives for explain.mdx. Running example: building the widest
 * straight road between two villages. Blue = class 1, orange = class 0.
 */
import { useCallback, useMemo, useState } from "react";
import { ExplainFigure } from "@/components/explain/ExplainFigure";
import { Choice, DataPlot, Range, Readout, Side, Split, Story, type Scales } from "@/components/explain/widgets";
import { DecisionBoundary } from "@/components/viz/DecisionBoundary";
import { makeClassification2D, type LabeledPoint } from "@/lib/datasets/classification2d";
import { createRng } from "@/lib/engine/random";
import { usePalette } from "@/lib/viz/palette";
import { DEFAULTS, type Kernel, type State, algo, decision, kernel, linearW, supportVectors } from "./algo";

/** Train the SVM on arbitrary points (mirrors algo.init, which uses the shared datasets). */
function train(data: LabeledPoint[], k: Kernel, C: number, gamma = 2): State {
  const n = data.length;
  const K = new Float64Array(n * n);
  for (let i = 0; i < n; i++) for (let j = 0; j < n; j++) K[i * n + j] = kernel(k, gamma, data[i].x, data[i].y, data[j].x, data[j].y);
  let s: State = {
    params: { ...DEFAULTS, kernel: k, C, gamma },
    train: data,
    test: data,
    y: data.map((p) => (p.label === 1 ? 1 : -1)),
    K,
    alpha: new Array(n).fill(0),
    b: 0,
    passes: 0,
    quietPasses: 0,
    lastChanged: 0,
    rngState: createRng(1).state,
  };
  while (!algo.isDone!(s)) s = algo.step(s);
  return s;
}

/** Two villages, 16 houses. */
const VILLAGES: LabeledPoint[] = (() => {
  const rng = createRng(40);
  return [
    ...Array.from({ length: 8 }, () => ({ x: -0.55 + rng.normal() * 0.22, y: 0.35 + rng.normal() * 0.22, label: 0 as const })),
    ...Array.from({ length: 8 }, () => ({ x: 0.45 + rng.normal() * 0.22, y: -0.4 + rng.normal() * 0.22, label: 1 as const })),
  ];
})();
const EXT: [number, number, number, number] = [-1.4, 1.4, -1.2, 1.2];

interface Road {
  /** direction of the normal (radians) */
  theta: number;
  /** offset along the normal */
  c: number;
}

/** Signed clearance of every house from the road's centre line (positive = right side). */
const clearances = (data: LabeledPoint[], r: Road) => data.map((p) => (p.label === 1 ? 1 : -1) * (Math.cos(r.theta) * p.x + Math.sin(r.theta) * p.y - r.c));

function roadFromSvm(s: State): Road & { half: number } {
  const [wx, wy] = linearW(s);
  const norm = Math.hypot(wx, wy);
  return { theta: Math.atan2(wy, wx), c: -s.b / norm, half: 1 / norm };
}

function RoadDrawing({ s, r, half, color }: { s: Scales; r: Road; half: number; color: string }) {
  const nx = Math.cos(r.theta);
  const ny = Math.sin(r.theta);
  // Points far along the road direction (-ny, nx).
  const L = 4;
  const at = (off: number, t: number) => ({ x: nx * (r.c + off) - ny * t, y: ny * (r.c + off) + nx * t });
  const poly = [at(-half, -L), at(-half, L), at(half, L), at(half, -L)].map((p) => `${s.sx(p.x)},${s.sy(p.y)}`).join(" ");
  const line = (off: number, dash?: string, w = 1.5) => {
    const a = at(off, -L);
    const b = at(off, L);
    return <line x1={s.sx(a.x)} y1={s.sy(a.y)} x2={s.sx(b.x)} y2={s.sy(b.y)} stroke={color} strokeWidth={w} strokeDasharray={dash} />;
  };
  return (
    <>
      {half > 0 && <polygon points={poly} fill="var(--rule)" fillOpacity={0.7} />}
      {half > 0 && line(-half)}
      {half > 0 && line(half)}
      {line(0, "6 5", 2)}
    </>
  );
}

function Houses({ s, data, ring }: { s: Scales; data: LabeledPoint[]; ring?: Set<number> }) {
  return (
    <>
      {data.map((p, i) => (
        <g key={i}>
          <circle cx={s.sx(p.x)} cy={s.sy(p.y)} r={5.5} fill={p.label ? "var(--fwd)" : "var(--bwd)"} stroke="var(--paper-raised)" strokeWidth={1.25} />
          {ring?.has(i) && <circle cx={s.sx(p.x)} cy={s.sy(p.y)} r={10} fill="none" stroke="var(--ink)" strokeWidth={1.75} />}
        </g>
      ))}
    </>
  );
}

/* ------------------------------------------------------------------ 1 */

/** Turn and slide a straight road; it is as wide as the nearest house allows. */
export function WidestRoad() {
  const best = useMemo(() => roadFromSvm(train(VILLAGES, "linear", 1000)), []);
  const [theta, setTheta] = useState(0.2);
  const [c, setC] = useState(-0.15);
  const road = { theta, c };
  const cl = clearances(VILLAGES, road);
  const margin = Math.min(...cl);
  const wrong = cl.filter((v) => v < 0).length;
  const touching = new Set(cl.flatMap((v, i) => (margin > 0 && v - margin < 1e-3 ? [i] : [])));
  return (
    <ExplainFigure title="Build the widest road between two villages" tryThis="Turn and slide the road to make it as wide as possible without demolishing a house. Then show the SVM’s road and compare widths.">
      <Split ratio="1.2fr_1fr">
        <DataPlot
          extent={EXT}
          aspect={0.86}
          axes={false}
          label="Two groups of houses and a straight road between them; the road widens until it touches the nearest house"
          render={(s) => (
            <>
              <RoadDrawing s={s} r={road} half={Math.max(0, margin)} color="var(--ink)" />
              <Houses s={s} data={VILLAGES} ring={touching} />
            </>
          )}
        />
        <Side>
          <Range label="Turn the road:" value={theta} min={-Math.PI / 2} max={Math.PI / 2} step={0.02} onChange={setTheta} format={(v) => `${((v * 180) / Math.PI).toFixed(0)}°`} />
          <Range label="Slide the road:" value={c} min={-0.8} max={0.8} step={0.01} onChange={setC} format={(v) => v.toFixed(2)} />
          <Readout
            items={[
              { label: "Road width", value: wrong ? "—" : (2 * margin * 100).toFixed(0) + " m" },
              { label: "Best possible", value: (2 * best.half * 100).toFixed(0) + " m" },
            ]}
          />
          <Story>
            {wrong
              ? `The road runs through a village: ${wrong} ${wrong === 1 ? "house is" : "houses are"} on the wrong side. Turn or slide it.`
              : `The road is ${(2 * margin * 100).toFixed(0)} m wide and stops at the ringed ${touching.size === 1 ? "house" : "houses"}. Those are the only houses that limit it.`}
          </Story>
          <button
            type="button"
            className="btn btn-primary self-start"
            onClick={() => {
              const t = best.theta > Math.PI / 2 ? best.theta - Math.PI : best.theta < -Math.PI / 2 ? best.theta + Math.PI : best.theta;
              const flip = t !== best.theta;
              setTheta(t);
              setC(flip ? -best.c : best.c);
            }}
          >
            Show the SVM’s road
          </button>
        </Side>
      </Split>
    </ExplainFigure>
  );
}

/* ------------------------------------------------------------------ 2 */

/** Drag houses: only the support vectors move the road. */
export function OnlyTheEdges() {
  const [data, setData] = useState(VILLAGES);
  const [drag, setDrag] = useState<number | null>(null);
  const s = useMemo(() => train(data, "linear", 1000), [data]);
  const road = roadFromSvm(s);
  const sv = new Set(supportVectors(s));
  const move = (p: { x: number; y: number }) => {
    if (drag === null) return;
    setData((d) => d.map((h, i) => (i === drag ? { ...h, x: Math.max(-1.35, Math.min(1.35, p.x)), y: Math.max(-1.15, Math.min(1.15, p.y)) } : h)));
  };
  return (
    <ExplainFigure title="Only the houses at the roadside matter" tryThis="Drag a house far from the road anywhere you like (but keep it on its own side). Then drag a ringed house.">
      <Split ratio="1.2fr_1fr">
        <DataPlot
          extent={EXT}
          aspect={0.86}
          axes={false}
          label="Draggable houses; the best road is recomputed and its support vectors ringed"
          onDown={(p) => {
            let best = 0;
            data.forEach((h, i) => {
              if (Math.hypot(h.x - p.x, h.y - p.y) < Math.hypot(data[best].x - p.x, data[best].y - p.y)) best = i;
            });
            if (Math.hypot(data[best].x - p.x, data[best].y - p.y) < 0.2) setDrag(best);
          }}
          onMove={move}
          onUp={() => setDrag(null)}
          render={(sc) => (
            <>
              <RoadDrawing s={sc} r={road} half={road.half} color="var(--ink)" />
              <Houses s={sc} data={data} ring={sv} />
            </>
          )}
        />
        <Side>
          <Readout items={[{ label: "Support vectors", value: String(sv.size) }, { label: "Road width", value: `${(2 * road.half * 100).toFixed(0)} m` }]} />
          <Story minLines={6}>
            The ringed houses are the <b>support vectors</b>: the road rests on them. Move any other house around and the road doesn’t budge. You could delete every un-ringed house and get exactly the same road.
          </Story>
          <button type="button" className="btn self-start" onClick={() => setData(VILLAGES)}>
            Reset houses
          </button>
        </Side>
      </Split>
    </ExplainFigure>
  );
}

/* ------------------------------------------------------------------ 3 */

const MESSY = makeClassification2D("blobs", { n: 120, noise: 0.18, seed: 23 });
const CS = [0.01, 0.1, 1, 10, 100];

/** C: how expensive it is to let a house stand in the road (or on the wrong side). */
export function StrictOrForgiving() {
  const palette = usePalette();
  const [ci, setCi] = useState(1);
  const models = useMemo(() => CS.map((C) => train(MESSY, "linear", C)), []);
  const s = models[ci];
  const f = useCallback((x: number, y: number) => decision(s, x, y), [s]);
  const predict = useCallback((x: number, y: number) => 1 / (1 + Math.exp(-2 * decision(s, x, y))), [s]);
  const sv = useMemo(() => new Set(supportVectors(s)), [s]);
  const half = 1 / Math.hypot(...linearW(s));
  const wrong = MESSY.filter((p) => (decision(s, p.x, p.y) >= 0 ? 1 : 0) !== p.label).length;
  return (
    <ExplainFigure title="Overlapping villages: how strict should we be?" tryThis="Slide C from 0.01 to 100. Watch the road width and the number of ringed houses.">
      <Split>
        <DecisionBoundary
          predict={predict}
          points={MESSY}
          ringed={sv}
          resolution={50}
          contours={[
            { f, level: 0, color: palette.ink, width: 2.5 },
            { f, level: 1, color: palette.ink, width: 1 },
            { f, level: -1, color: palette.ink, width: 1 },
          ]}
          label={`Soft-margin SVM with C = ${CS[ci]}`}
        />
        <Side>
          <Range label="C (penalty for houses in the road):" value={ci} min={0} max={CS.length - 1} onChange={setCi} format={(i) => String(CS[i])} />
          <Readout
            items={[
              { label: "Road width", value: `${(2 * half * 100).toFixed(0)} m` },
              { label: "Support vectors", value: String(sv.size) },
              { label: "On the wrong side", value: String(wrong) },
            ]}
          />
          <Story>
            {CS[ci] <= 0.1
              ? "Small C: houses in the road are cheap, so the road is wide and many houses lean on it. Calm, simple, might be too loose."
              : CS[ci] >= 10
                ? "Large C: every house in the road is expensive, so the road narrows to squeeze around them. It follows individual houses closely: risk of overfitting."
                : "Middle C: a fair trade between a wide road and few houses inside it."}
          </Story>
        </Side>
      </Split>
    </ExplainFigure>
  );
}

/* ------------------------------------------------------------------ 4 */

/** 1-D points that no single cut separates, lifted onto a parabola where a straight line does. */
const LINE_PTS = (() => {
  const rng = createRng(5);
  return Array.from({ length: 18 }, (_, i) => {
    const x = -1 + (2 * (i + rng.next() * 0.8)) / 18;
    return { x, label: (Math.abs(x) < 0.5 ? 1 : 0) as 0 | 1 };
  });
})();

export function LiftToSeparate() {
  const [lifted, setLifted] = useState(false);
  return (
    <ExplainFigure title="The kernel trick in one picture" tryThis="Press Lift. Now a straight line splits them.">
      <Split ratio="1.2fr_1fr">
        <DataPlot
          extent={[-1.15, 1.15, -0.25, 1.15]}
          aspect={0.6}
          axes={false}
          label={lifted ? "Points lifted to height x squared, separated by a horizontal line" : "Points on a line: blue in the middle, orange on both ends"}
          render={(s) => (
            <>
              <line x1={0} x2={s.W} y1={s.sy(0)} y2={s.sy(0)} stroke="var(--rule)" />
              {lifted && <line x1={0} x2={s.W} y1={s.sy(0.25)} y2={s.sy(0.25)} stroke="var(--ink)" strokeWidth={2} strokeDasharray="6 5" />}
              {LINE_PTS.map((p, i) => (
                <circle
                  key={i}
                  cx={s.sx(p.x)}
                  cy={s.sy(lifted ? p.x * p.x : 0)}
                  r={6}
                  fill={p.label ? "var(--fwd)" : "var(--bwd)"}
                  stroke="var(--paper-raised)"
                  strokeWidth={1.25}
                  style={{ transition: "cy 600ms ease" }}
                />
              ))}
              {lifted && (
                <text x={s.W - 6} y={s.sy(0.25) - 6} fontSize={11} textAnchor="end" fill="var(--ink-soft)">
                  a straight cut now works
                </text>
              )}
            </>
          )}
        />
        <Side>
          <button type="button" className="btn btn-primary self-start" onClick={() => setLifted(!lifted)}>
            {lifted ? "Flatten again" : "Lift: height = x²"}
          </button>
          <Story minLines={7}>
            {lifted
              ? "Each point got a second coordinate, its x squared. Middle points stay low, end points rise. In this 2-D view, one straight line separates the colours. Bring the line back down to 1-D and it becomes two cuts: exactly the boundary we needed."
              : "Blue points sit in the middle, orange on both ends. No single cut point separates them: any cut leaves orange on both sides."}
          </Story>
        </Side>
      </Split>
    </ExplainFigure>
  );
}

/* ------------------------------------------------------------------ 5 */

const MOONS = makeClassification2D("moons", { n: 140, noise: 0.12, seed: 23 });
const GAMMAS = [0.3, 1, 3, 10, 40];

/** RBF kernel: gamma sets how far each support vector's influence reaches. */
export function BendyBoundary() {
  const palette = usePalette();
  const [mode, setMode] = useState<Kernel>("rbf");
  const [gi, setGi] = useState(2);
  const s = useMemo(() => train(MOONS, mode, 1, GAMMAS[gi]), [mode, gi]);
  const f = useCallback((x: number, y: number) => decision(s, x, y), [s]);
  const predict = useCallback((x: number, y: number) => 1 / (1 + Math.exp(-2 * decision(s, x, y))), [s]);
  const sv = useMemo(() => new Set(supportVectors(s)), [s]);
  const correct = MOONS.filter((p) => (decision(s, p.x, p.y) >= 0 ? 1 : 0) === p.label).length;
  return (
    <ExplainFigure title="Curved roads with the RBF kernel" tryThis="Switch to the RBF kernel and slide gamma from 0.3 to 40.">
      <div className="mb-3">
        <Choice label="Kernel" options={["linear", "rbf"] as const} value={mode} onChange={setMode} format={(k) => (k === "linear" ? "Straight (linear)" : "Curved (RBF)")} />
      </div>
      <Split>
        <DecisionBoundary predict={predict} points={MOONS} ringed={sv} resolution={55} contours={[{ f, level: 0, color: palette.ink, width: 2.5 }]} label={`SVM with ${mode} kernel`} />
        <Side>
          {mode === "rbf" && <Range label="gamma (reach of each house):" value={gi} min={0} max={GAMMAS.length - 1} onChange={setGi} format={(i) => String(GAMMAS[i])} />}
          <Readout items={[{ label: "Correct", value: `${correct} of ${MOONS.length}` }, { label: "Support vectors", value: String(sv.size) }]} />
          <Story>
            {mode === "linear"
              ? "A straight road can’t follow two interlocking moons."
              : GAMMAS[gi] <= 1
                ? "Small gamma: each support vector influences a wide area, so the boundary is a gentle curve."
                : GAMMAS[gi] >= 10
                  ? "Large gamma: each support vector only influences its immediate surroundings, so the boundary wraps tightly around single points. Overfitting."
                  : "Medium gamma: curved enough to follow the moons, smooth enough to trust."}
          </Story>
        </Side>
      </Split>
    </ExplainFigure>
  );
}
