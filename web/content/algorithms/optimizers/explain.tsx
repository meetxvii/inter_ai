"use client";

/**
 * Mini-interactives for explain.mdx: plain gradient descent zig-zagging down a
 * ravine, then a race between plain steps, momentum and Adam. Paths are ink
 * (told apart by dash pattern): colour stays reserved for data.
 */
import { useCallback, useMemo, useState, type ReactNode } from "react";
import { ExplainFigure } from "@/components/explain/ExplainFigure";
import { Choice, Range, Readout, Side, Story } from "@/components/explain/widgets";
import { PlaneView } from "@/components/viz/PlaneView";
import { trailToArray } from "@/lib/engine/trail";
import { mix, usePalette } from "@/lib/viz/palette";
import { OPTIMIZERS, SURFACES, type Opt, type State, type Surface, algo } from "./algo";

function Terrain({ surface, children, label }: { surface: Surface; children: ReactNode; label: string }) {
  const palette = usePalette();
  const S = SURFACES[surface];
  const [x0, x1, y0, y1] = S.extent;
  const fmin = surface === "saddle" ? -1.2 : 0;
  const shade = useCallback(
    (x: number, y: number) => {
      const h = Math.log1p(Math.max(0, S.f(x, y) - fmin));
      return mix(palette.raised, palette.inkFaint, Math.min(0.45, h * 0.12));
    },
    [S, fmin, palette],
  );
  const levels = surface === "ravine" ? [0.05, 0.2, 0.5, 1, 2, 3.5] : surface === "rosenbrock" ? [0.1, 0.5, 2, 5, 15, 40] : surface === "saddle" ? [-0.8, -0.3, 0.3, 1, 2.5] : [0.25, 1, 2, 3.5];
  return (
    <PlaneView
      extent={S.extent}
      aspect={(y1 - y0) / (x1 - x0)}
      shade={shade}
      resolution={80}
      contours={levels.map((level) => ({ f: S.f, level, color: palette.rule, width: 1.25 }))}
      overlay={children}
      label={label}
    />
  );
}

function pathOf(s: State, o: Opt, upto: number) {
  return trailToArray(s.runners[o].trail).slice(0, upto + 1);
}

/* ------------------------------------------------------------------ 1 */

/** Plain gradient descent in a long, narrow valley. */
export function ZigZag() {
  const palette = usePalette();
  const [lr, setLr] = useState(0.4);
  const [t, setT] = useState(40);
  const states = useMemo(() => {
    let s = algo.init({ surface: "ravine", lr, noise: 0, seed: 1 });
    for (let i = 0; i < 150; i++) s = algo.step(s);
    return s;
  }, [lr]);
  const pts = pathOf(states, "sgd", t);
  const last = pts[pts.length - 1];
  const diverged = states.runners.sgd.diverged && pts.length <= t;
  return (
    <ExplainFigure title="Walking downhill in a narrow valley" tryThis="Try step sizes 0.1, 0.4 and 0.55. Watch how far the walker gets along the valley floor in 40 steps.">
      <Terrain surface="ravine" label="A long narrow valley with the path of plain gradient descent">
        <polyline points={pts.map((p) => `${p.x},${p.y}`).join(" ")} fill="none" stroke={palette.ink} strokeWidth={1.75} vectorEffect="non-scaling-stroke" />
        {last && <circle cx={last.x} cy={last.y} r={0.07} fill={palette.ink} />}
        <circle cx={0} cy={0} r={0.06} fill="none" stroke={palette.ink} strokeWidth={1.5} vectorEffect="non-scaling-stroke" />
      </Terrain>
      <div className="mt-4 grid gap-4 sm:grid-cols-2">
        <Side>
          <Range label="Step size (learning rate):" value={lr} min={0.05} max={0.6} step={0.05} onChange={setLr} format={(v) => v.toFixed(2)} />
          <Range label="Steps taken:" value={t} min={0} max={150} onChange={setT} />
        </Side>
        <Side>
          <Readout items={[{ label: "Height now", value: diverged ? "blew up" : last ? (last.loss * 100).toFixed(1) : "—" }, { label: "Distance left to the bottom", value: diverged ? "—" : last ? Math.hypot(last.x, last.y).toFixed(2) : "—" }]} />
          <Story minLines={5}>
            {lr >= 0.5
              ? "The walls are so steep that each step overshoots the other wall by more than it started: the walker is flung out of the valley."
              : lr >= 0.3
                ? "Steep walls, gentle floor. Gradient descent mostly sees the walls, so it bounces from side to side and crawls along the floor."
                : "Small steps don’t bounce, but on the nearly flat floor they barely move: the bottom (ringed) is far away."}
          </Story>
        </Side>
      </div>
    </ExplainFigure>
  );
}

/* ------------------------------------------------------------------ 2 */

const RACERS: { o: Opt; dash?: string; label: string }[] = [
  { o: "sgd", label: "Plain (SGD)" },
  { o: "momentum", dash: "7 5", label: "Momentum" },
  { o: "adam", dash: "2 4", label: "Adam" },
];
const LR: Record<Surface, number> = { ravine: 0.1, rosenbrock: 0.01, saddle: 0.05, bowl: 0.1 };

/** Plain steps vs momentum vs Adam on three landscapes, with optional mini-batch noise. */
export function Race() {
  const palette = usePalette();
  const [surface, setSurface] = useState<Surface>("ravine");
  const [noise, setNoise] = useState(0);
  const [t, setT] = useState(60);
  const s = useMemo(() => {
    let st = algo.init({ surface, lr: LR[surface], noise, seed: 3 });
    for (let i = 0; i < 200; i++) st = algo.step(st);
    return st;
  }, [surface, noise]);
  const paths = RACERS.map((r) => ({ ...r, pts: pathOf(s, r.o, t) }));
  return (
    <ExplainFigure title="Three ways to walk downhill" tryThis="Race on each landscape. Then add some noise (like small mini-batches) to the ravine.">
      <div className="mb-3">
        <Choice label="Landscape" options={["ravine", "saddle", "rosenbrock"] as const} value={surface} onChange={(v) => setSurface(v)} format={(v) => (v === "ravine" ? "Narrow valley" : v === "saddle" ? "Saddle (a pass)" : "Curved valley")} />
      </div>
      <Terrain surface={surface} label={`Paths of three optimisers on the ${SURFACES[surface].name}`}>
        {paths.map((p) => (
          <polyline key={p.o} points={p.pts.map((q) => `${q.x},${q.y}`).join(" ")} fill="none" stroke={palette.ink} strokeWidth={p.o === "sgd" ? 1.5 : 2.25} strokeDasharray={p.dash} vectorEffect="non-scaling-stroke" />
        ))}
      </Terrain>
      <div className="mt-2 flex flex-wrap gap-x-5 gap-y-1 text-xs text-ink-soft">
        {RACERS.map((r) => (
          <span key={r.o} className="flex items-center gap-1.5">
            <svg width="28" height="6" aria-hidden="true">
              <line x1="0" y1="3" x2="28" y2="3" stroke="var(--ink)" strokeWidth="2" strokeDasharray={r.dash} />
            </svg>
            {r.label}
          </span>
        ))}
      </div>
      <div className="mt-4 grid gap-4 sm:grid-cols-2">
        <Side>
          <Range label="Steps:" value={t} min={0} max={200} onChange={setT} />
          <Range label="Noise in each slope reading:" value={noise} min={0} max={1} step={0.25} onChange={setNoise} format={(v) => (v === 0 ? "none" : v.toFixed(2))} />
        </Side>
        <Side>
          <Readout
            items={paths.map((p) => {
              const last = p.pts[p.pts.length - 1];
              return { label: OPTIMIZERS[p.o], value: s.runners[p.o].diverged && p.pts.length <= t ? "blew up" : (last.loss * 100).toFixed(1) };
            })}
          />
          <Story minLines={5}>
            {surface === "ravine"
              ? "Momentum builds up speed along the valley floor while its side-to-side swings cancel out. Adam gives each direction its own step size, so the gentle floor gets big steps and the steep walls small ones."
              : surface === "saddle"
                ? "On a mountain pass the slope is almost zero in the middle, so every walker hovers there at first. Momentum gathers a little sideways speed and slides off first; the other two follow a few dozen steps later."
                : "A long, curved valley: the classic stress test. Momentum overshoots the bends but races along the floor; plain steps creep. Adam is slowest here: each Adam step is roughly the step size in length (0.01), whatever the slope, so 200 steps can’t cover the distance. A bigger step size fixes it."}
          </Story>
        </Side>
      </div>
      <p className="mt-2 text-xs text-ink-faint">Readouts show the height reached (lower is better).</p>
    </ExplainFigure>
  );
}
