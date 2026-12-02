"use client";

/**
 * Mini-interactives for explain.mdx ("Explained simply"). One metaphor throughout:
 * the plane is a 3 km × 3 km town, points are houses, centroids are pizza shops.
 * Cluster colours use the categorical palette (cluster ids are the one exception
 * to the two-hue rule, see ARCHITECTURE.md §6).
 */
import { useCallback, useMemo, useState, type ReactNode } from "react";
import { ExplainFigure } from "@/components/explain/ExplainFigure";
import { Bars, DragSurface, Readout } from "@/components/explain/widgets";
import { PlaneView, type Extent, type PlanePoint } from "@/components/viz/PlaneView";
import { makeClusters, type ClusterDataset, type Point2 } from "@/lib/datasets/unlabeled2d";
import { mix, usePalette } from "@/lib/viz/palette";
import { DEFAULTS, type State, type XY, algo, nearestCentroid, runToEnd } from "./algo";

const EXTENT: Extent = [-1.5, 1.5, -1.5, 1.5];
const dist = (a: XY, b: XY) => Math.hypot(a.x - b.x, a.y - b.y);

/** The small town used by the first two figures: 60 houses in three neighbourhoods. */
const TOWN: Point2[] = makeClusters("blobs3", { n: 60, seed: 3 });

function km(v: number) {
  return `${v.toFixed(2)} km`;
}

/** Lloyd's algorithm on arbitrary data from given starting centres (pure, uses algo.step). */
function startState(data: Point2[], centroids: XY[]): State {
  return {
    params: { ...DEFAULTS, k: centroids.length },
    data,
    centroids,
    assign: data.map(() => -1),
    phase: "init",
    iteration: 0,
    inertia: data.reduce((s, p) => s + Math.min(...centroids.map((c) => (p.x - c.x) ** 2 + (p.y - c.y) ** 2)), 0),
    converged: false,
    paths: centroids.map((c) => [c]),
    trail: null,
  };
}

function solve(data: Point2[], centroids: XY[]): State {
  let s = startState(data, centroids);
  for (let i = 0; i < 200 && !s.converged; i++) s = algo.step(s);
  return s;
}

/* ------------------------------------------------------------------ 1 */

const START_SHOPS: XY[] = [
  { x: -1.05, y: -1.05 },
  { x: 0.05, y: 1.15 },
  { x: 1.1, y: -0.15 },
];

/** Drag three pizza shops; every house goes to its nearest one. */
export function ShopTerritories() {
  const palette = usePalette();
  const colors = palette.categorical;
  const [shops, setShops] = useState<XY[]>(START_SHOPS);
  const [drag, setDrag] = useState<number | null>(null);
  const best = useMemo(() => solve(TOWN, START_SHOPS).centroids, []);

  const owner = TOWN.map((h) => nearestCentroid(h, shops));
  const walks = TOWN.map((h, i) => dist(h, shops[owner[i]]));
  const avg = walks.reduce((a, b) => a + b, 0) / walks.length;
  const bestAvg = TOWN.reduce((s, h) => s + dist(h, best[nearestCentroid(h, best)]), 0) / TOWN.length;

  const shade = useCallback((x: number, y: number) => mix(palette.raised, colors[nearestCentroid({ x, y }, shops)], 0.14), [palette, colors, shops]);
  const points: PlanePoint[] = [
    ...TOWN.map((h, i) => ({ x: h.x, y: h.y, color: colors[owner[i]], r: 3.6 })),
    ...shops.map((s, j) => ({ x: s.x, y: s.y, color: colors[j], ring: true, r: 8 })),
  ];

  return (
    <ExplainFigure
      title="Three pizza shops, sixty houses"
      tryThis={
        <>
          Drag the shops (the big ringed dots) until the average walk is as short as you can get it. Then press <b>Show k-means’ answer</b> and compare.
        </>
      }
    >
      <DragSurface
        extent={EXTENT}
        onDown={(p) => {
          const j = nearestCentroid(p, shops);
          setDrag(j);
          setShops(shops.map((s, i) => (i === j ? p : s)));
        }}
        onMove={(p) => drag !== null && setShops((prev) => prev.map((s, i) => (i === drag ? p : s)))}
        onUp={() => setDrag(null)}
      >
        <PlaneView
          extent={EXTENT}
          shade={shade}
          resolution={60}
          points={points}
          overlay={TOWN.map((h, i) => (
            <line key={i} x1={h.x} y1={h.y} x2={shops[owner[i]].x} y2={shops[owner[i]].y} stroke={colors[owner[i]]} strokeOpacity={0.35} strokeWidth={1} vectorEffect="non-scaling-stroke" />
          ))}
          label="A town map: houses coloured by their nearest pizza shop, with a line from each house to its shop"
        />
      </DragSurface>
      <div className="mt-3 flex flex-wrap items-end justify-between gap-3">
        <Readout
          items={[
            { label: "Average walk to a shop", value: km(avg) },
            { label: "Longest walk", value: km(Math.max(...walks)) },
            { label: "k-means’ average", value: km(bestAvg) },
          ]}
        />
        <div className="flex gap-2">
          <button type="button" className="btn" onClick={() => setShops(best)}>
            Show k-means’ answer
          </button>
          <button type="button" className="btn" onClick={() => setShops(START_SHOPS)}>
            Reset
          </button>
        </div>
      </div>
    </ExplainFigure>
  );
}

/* ------------------------------------------------------------------ 2 */

/** A deliberately poor start: all three shops crowded in the top-left corner. */
const CROWDED: XY[] = [
  { x: -1.25, y: 1.25 },
  { x: -0.95, y: 1.3 },
  { x: -1.3, y: 0.9 },
];

/** Step through Lloyd's algorithm one plain-language move at a time. */
export function TwoMoves() {
  const palette = usePalette();
  const colors = palette.categorical;
  const [history, setHistory] = useState<State[]>(() => [startState(TOWN, CROWDED)]);
  const s = history[history.length - 1];
  const prev = history.length > 1 ? history[history.length - 2] : null;

  const next = () => !s.converged && setHistory((h) => [...h, algo.step(h[h.length - 1])]);
  const back = () => setHistory((h) => (h.length > 1 ? h.slice(0, -1) : h));
  const reset = () => setHistory([startState(TOWN, CROWDED)]);

  let story: ReactNode;
  if (s.phase === "init") story = "Three shops open, all squeezed into one corner of town. Nobody has picked a shop yet.";
  else if (s.phase === "assigned") {
    const switched = prev && prev.phase === "updated" ? s.assign.filter((a, i) => a !== prev.assign[i]).length : TOWN.length;
    story = s.converged ? (
      <>
        <b>Done.</b> Every house checked again and not a single one switched shop, so the shops would not move either. k-means stops here.
      </>
    ) : prev?.phase === "init" ? (
      <>
        <b>Move 1: every house picks its nearest shop.</b> The lines show who goes where. Most of the town is stuck walking a long way.
      </>
    ) : (
      <>
        <b>Move 1 again: houses re-pick.</b> Now that the shops have moved, {switched} {switched === 1 ? "house finds" : "houses find"} a closer shop and switch.
      </>
    );
  } else {
    const moved = prev ? s.centroids.reduce((a, c, j) => a + dist(c, prev.centroids[j]), 0) : 0;
    story = (
      <>
        <b>Move 2: each shop moves to the middle of its customers.</b> Together they travelled {km(moved)}. The dashed lines are their paths so far.
      </>
    );
  }

  const shade = useCallback((x: number, y: number) => mix(palette.raised, colors[nearestCentroid({ x, y }, s.centroids)], s.phase === "init" ? 0.06 : 0.12), [palette, colors, s.centroids, s.phase]);
  const points: PlanePoint[] = [
    ...TOWN.map((h, i) => (s.assign[i] < 0 ? { x: h.x, y: h.y, color: palette.inkFaint, hollow: true, r: 3.4 } : { x: h.x, y: h.y, color: colors[s.assign[i]], r: 3.6 })),
    ...s.centroids.map((c, j) => ({ x: c.x, y: c.y, color: colors[j], ring: true, r: 8 })),
  ];
  const overlay = (
    <>
      {s.phase === "assigned" &&
        TOWN.map((h, i) => (
          <line key={i} x1={h.x} y1={h.y} x2={s.centroids[s.assign[i]].x} y2={s.centroids[s.assign[i]].y} stroke={colors[s.assign[i]]} strokeOpacity={0.35} strokeWidth={1} vectorEffect="non-scaling-stroke" />
        ))}
      {s.paths.map((path, j) => (
        <polyline key={`p${j}`} points={path.map((c) => `${c.x},${c.y}`).join(" ")} fill="none" stroke={colors[j]} strokeWidth={2} strokeDasharray="4 3" vectorEffect="non-scaling-stroke" />
      ))}
    </>
  );

  const scored = history.filter((h) => h.phase !== "init");
  const nextLabel = s.converged ? "Finished" : s.phase === "assigned" ? "Next: shops move" : "Next: houses pick";

  return (
    <ExplainFigure
      title="The two moves, one at a time"
      tryThis="Press the button until it says Finished. Watch the effort bars underneath: they never go up."
    >
      <div className="grid gap-4 sm:grid-cols-[minmax(0,1fr)_minmax(0,0.8fr)]">
        <PlaneView extent={EXTENT} shade={shade} resolution={60} points={points} overlay={overlay} label={`k-means on the town, step ${history.length - 1}`} />
        <div className="flex min-w-0 flex-col gap-4">
          <p className="min-h-[6.5rem] text-sm leading-relaxed text-ink-soft" aria-live="polite">
            {story}
          </p>
          <div className="flex flex-wrap gap-2">
            <button type="button" className="btn btn-primary" onClick={next} disabled={s.converged}>
              {nextLabel}
            </button>
            <button type="button" className="btn" onClick={back} disabled={history.length < 2}>
              Back
            </button>
            <button type="button" className="btn" onClick={reset} disabled={history.length < 2}>
              Start over
            </button>
          </div>
          {scored.length > 0 && (
            <Bars
              values={scored.map((h) => h.inertia)}
              highlight={scored.length - 1}
              labels={scored.map((h) => (h.phase === "assigned" ? "pick" : "move"))}
              caption="Total effort after each move (every walk squared, then added up). Lower is better."
            />
          )}
        </div>
      </div>
    </ExplainFigure>
  );
}

/* ------------------------------------------------------------------ 3 */

const FIVE: ClusterDataset = "blobs5";
/** Lowest effort any start finds on the five-neighbourhood town: the "right" answer. */
const FIVE_BEST = Math.min(...[1, 2, 3, 4, 5, 6, 7, 8].map((seed) => runToEnd({ dataset: FIVE, k: 5, init: "plusplus", seed }).inertia));
const isStuck = (s: State) => s.inertia > FIVE_BEST * 1.15;
/** Seed 4: the random start gets stuck and k-means++ doesn't, so the point shows straight away. */
const FIRST_SEED = 4;
type Tally = { tries: number; random: number; plus: number };
function tallyFor(seed: number, t: Tally): Tally {
  const stuck = (init: "random" | "plusplus") => (isStuck(runToEnd({ dataset: FIVE, k: 5, init, seed })) ? 1 : 0);
  return { tries: t.tries + 1, random: t.random + stuck("random"), plus: t.plus + stuck("plusplus") };
}

function StartPanel({ title, s, palette }: { title: string; s: State; palette: ReturnType<typeof usePalette> }) {
  const colors = palette.categorical;
  const points: PlanePoint[] = [
    ...s.data.map((p, i) => ({ x: p.x, y: p.y, color: colors[s.assign[i]], r: 2.6 })),
    ...s.paths.map((path) => ({ x: path[0].x, y: path[0].y, color: palette.ink, hollow: true, r: 5 })),
    ...s.centroids.map((c, j) => ({ x: c.x, y: c.y, color: colors[j], ring: true, r: 6.5 })),
  ];
  const stuck = isStuck(s);
  return (
    <div className="min-w-0">
      <p className="mb-2 text-sm font-semibold">{title}</p>
      <PlaneView
        extent={EXTENT}
        points={points}
        resolution={40}
        overlay={s.paths.map((path, j) => (
          <polyline key={j} points={path.map((c) => `${c.x},${c.y}`).join(" ")} fill="none" stroke={colors[j]} strokeWidth={1.5} strokeDasharray="3 3" vectorEffect="non-scaling-stroke" />
        ))}
        label={`${title}: ${stuck ? "stuck in a poor solution" : "found all five groups"}`}
      />
      <p className="mt-2 text-sm text-ink-soft">
        <span className="font-semibold text-ink">{stuck ? "Stuck." : "Found all five."}</span>{" "}
        {stuck ? "Two shops share one neighbourhood while another pair of neighbourhoods shares one shop." : "One shop per neighbourhood."}{" "}
        <span className="num text-ink-faint">Effort {s.inertia.toFixed(1)}</span>
      </p>
    </div>
  );
}

/** Same town, many starts: random starting spots vs k-means++ (spread out). */
export function UnluckyStart() {
  const palette = usePalette();
  const [seed, setSeed] = useState(FIRST_SEED);
  const [counts, setCounts] = useState(() => tallyFor(FIRST_SEED, { tries: 0, random: 0, plus: 0 }));
  const random = useMemo(() => runToEnd({ dataset: FIVE, k: 5, init: "random", seed }), [seed]);
  const plus = useMemo(() => runToEnd({ dataset: FIVE, k: 5, init: "plusplus", seed }), [seed]);

  const again = () => {
    setCounts(tallyFor(seed + 1, counts));
    setSeed(seed + 1);
  };

  return (
    <ExplainFigure
      title="Same town, two ways to open the shops"
      tryThis="Press New start a few times and keep an eye on the tally. Hollow circles show where the shops started."
    >
      <div className="grid gap-4 sm:grid-cols-2">
        <StartPanel title="Random spots" s={random} palette={palette} />
        <StartPanel title="Spread out (k-means++)" s={plus} palette={palette} />
      </div>
      <div className="mt-3 flex flex-wrap items-center justify-between gap-3">
        <p className="num text-sm text-ink-soft">
          Stuck so far: random <b className="text-ink">{counts.random}</b> of {counts.tries}, spread out <b className="text-ink">{counts.plus}</b> of {counts.tries}
        </p>
        <button type="button" className="btn btn-primary" onClick={again}>
          New start
        </button>
      </div>
    </ExplainFigure>
  );
}

/* ------------------------------------------------------------------ 4 */

const KS = [1, 2, 3, 4, 5, 6, 7, 8];

/** Slide k and watch the total effort: big drops, then an elbow. */
export function HowManyGroups() {
  const palette = usePalette();
  const colors = palette.categorical;
  const [k, setK] = useState(2);
  const runs = useMemo(() => KS.map((kk) => runToEnd({ dataset: "blobs3", k: kk, init: "plusplus", seed: 1 })), []);
  const s = runs[k - 1];
  const shade = useCallback((x: number, y: number) => mix(palette.raised, colors[nearestCentroid({ x, y }, s.centroids) % colors.length], 0.12), [palette, colors, s.centroids]);
  const points: PlanePoint[] = [
    ...s.data.map((p, i) => ({ x: p.x, y: p.y, color: colors[s.assign[i] % colors.length], r: 2.6 })),
    ...s.centroids.map((c, j) => ({ x: c.x, y: c.y, color: colors[j % colors.length], ring: true, r: 6.5 })),
  ];
  const drop = k > 1 ? 1 - s.inertia / runs[k - 2].inertia : 0;
  const story =
    k === 1
      ? "One shop for the whole town. Everyone walks to the middle. Huge effort."
      : k < 3
        ? `${k} shops for 3 neighbourhoods: two neighbourhoods are forced to share. Adding this shop cut effort by ${(drop * 100).toFixed(0)}%.`
        : k === 3
          ? `One shop per neighbourhood. This shop cut effort by ${(drop * 100).toFixed(0)}%. That is the elbow: from here on, extra shops barely help.`
          : `${k} shops: a neighbourhood gets split in two. Effort only fell by ${(drop * 100).toFixed(0)}%. More shops always lower effort, but each one is worth less.`;
  // Only 6 categorical hues: from k = 7 on, two clusters share a colour (said so below the plot).
  return (
    <ExplainFigure title="How many shops should the town have?" tryThis="Slide from 1 to 8. Where does the bar chart stop falling steeply?">
      <div className="grid gap-4 sm:grid-cols-2">
        <div className="min-w-0">
          <PlaneView extent={EXTENT} shade={shade} points={points} resolution={50} label={`k-means with ${k} clusters`} />
          {k > colors.length && <p className="mt-1 text-xs text-ink-faint">Only six colours exist, so two shops share a colour.</p>}
        </div>
        <div className="flex min-w-0 flex-col gap-4">
          <label className="flex flex-col gap-1">
            <span className="field-label">
              Number of shops k = <span className="num">{k}</span>
            </span>
            <input type="range" min={1} max={8} step={1} value={k} onChange={(e) => setK(Number(e.target.value))} className="h-9" />
          </label>
          <p className="min-h-[5rem] text-sm leading-relaxed text-ink-soft" aria-live="polite">
            {story}
          </p>
          <Bars values={runs.map((r) => r.inertia)} highlight={k - 1} labels={KS.map(String)} caption="Total effort for k = 1 to 8 shops. The bend is the elbow." />
        </div>
      </div>
    </ExplainFigure>
  );
}

/* ------------------------------------------------------------------ 5 */

const SHAPES: { id: ClusterDataset; label: string; k: number; note: string }[] = [
  { id: "rings", label: "A ring around a pond", k: 2, note: "k-means cuts the town in half like a cake. It can only draw straight borders, so it can never say ‘inside ring’ and ‘outer ring’." },
  { id: "elongated", label: "Two long streets", k: 2, note: "Each street is long and thin. Points at the ends of a street are closer to the other street’s middle, so the streets get chopped across." },
  { id: "uneven", label: "One big suburb, two hamlets", k: 3, note: "The suburb is so spread out that splitting it in two saves more walking than giving each hamlet its own shop. So the suburb gets two shops and the two hamlets, far apart, have to share one." },
];

/** What a person sees vs what k-means finds, on shapes that break its assumptions. */
export function WhatItMisses() {
  const palette = usePalette();
  const colors = palette.categorical;
  const [which, setWhich] = useState(0);
  const shape = SHAPES[which];
  const s = useMemo(() => runToEnd({ dataset: shape.id, k: shape.k, init: "plusplus", seed: 1 }), [shape]);
  const truth: PlanePoint[] = s.data.map((p) => ({ x: p.x, y: p.y, color: colors[p.truth ?? 0], r: 2.6 }));
  const found: PlanePoint[] = [
    ...s.data.map((p, i) => ({ x: p.x, y: p.y, color: colors[s.assign[i]], r: 2.6 })),
    ...s.centroids.map((c, j) => ({ x: c.x, y: c.y, color: colors[j], ring: true, r: 6.5 })),
  ];
  const shade = useCallback((x: number, y: number) => mix(palette.raised, colors[nearestCentroid({ x, y }, s.centroids)], 0.12), [palette, colors, s.centroids]);
  return (
    <ExplainFigure title="Shapes k-means gets wrong">
      <div className="segmented mb-4 max-w-full overflow-x-auto" role="group" aria-label="Town layout">
        {SHAPES.map((sh, i) => (
          <button key={sh.id} type="button" aria-pressed={i === which} onClick={() => setWhich(i)} className="whitespace-nowrap">
            {sh.label}
          </button>
        ))}
      </div>
      <div className="grid gap-4 sm:grid-cols-2">
        <div className="min-w-0">
          <p className="mb-2 text-sm font-semibold">The groups a person sees</p>
          <PlaneView extent={EXTENT} points={truth} resolution={40} label={`${shape.label}: the true groups`} />
        </div>
        <div className="min-w-0">
          <p className="mb-2 text-sm font-semibold">What k-means finds (k = {shape.k})</p>
          <PlaneView extent={EXTENT} shade={shade} points={found} resolution={50} label={`${shape.label}: k-means clusters`} />
        </div>
      </div>
      <p className="mt-3 text-sm leading-relaxed text-ink-soft">{shape.note}</p>
    </ExplainFigure>
  );
}
