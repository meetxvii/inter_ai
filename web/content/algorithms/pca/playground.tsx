"use client";

import { useMemo, useState } from "react";
import { Note, PlaygroundFrame, PlaygroundLayout, Slider, Stat, Stats, Toggle } from "@/components/viz/Controls";
import { PlaneView, type PlanePoint } from "@/components/viz/PlaneView";
import { SeriesChart } from "@/components/viz/SeriesChart";
import { makeCorrelated } from "@/lib/datasets/unlabeled2d";
import { usePalette } from "@/lib/viz/palette";
import { fitPca, pc1Angle, projectedVariance, reconstructionError, standardise } from "./algo";

const EXTENT: [number, number, number, number] = [-1.5, 1.5, -1.5, 1.5];
const deg = (r: number) => (r * 180) / Math.PI;

export default function Playground() {
  const [tilt, setTilt] = useState(30);
  const [flatness, setFlatness] = useState(0.25);
  const [units, setUnits] = useState(false);
  const [std, setStd] = useState(false);
  const [angle, setAngle] = useState(100);
  const palette = usePalette();

  const data = useMemo(() => {
    let pts = makeCorrelated({ n: 120, angle: (tilt * Math.PI) / 180, major: 0.42, minor: 0.42 * flatness, seed: 8 });
    if (units) pts = pts.map((p) => ({ x: p.x * 3, y: p.y }));
    if (std) pts = standardise(pts);
    return pts;
  }, [tilt, flatness, units, std]);
  const pca = useMemo(() => fitPca(data), [data]);
  const theta = (angle * Math.PI) / 180;
  const v = { x: Math.cos(theta), y: Math.sin(theta) };
  const kept = projectedVariance(pca, theta);
  const lost = reconstructionError(data, pca, theta);
  const curve = useMemo(() => Array.from({ length: 91 }, (_, i) => ({ x: i * 2, y: projectedVariance(pca, (i * 2 * Math.PI) / 180) })), [pca]);
  const { mean } = pca;

  const projections = data.map((p) => {
    const t = (p.x - mean.x) * v.x + (p.y - mean.y) * v.y;
    return { p, q: { x: mean.x + t * v.x, y: mean.y + t * v.y } };
  });
  const points: PlanePoint[] = [
    ...data.map((p) => ({ x: p.x, y: p.y, color: palette.ink, r: 3 })),
    ...projections.map(({ q }) => ({ x: q.x, y: q.y, color: palette.fwd, r: 2.6 })),
  ];
  const arrow = (k: 0 | 1) => {
    const len = 2 * Math.sqrt(pca.values[k]);
    const e = pca.vectors[k];
    return <line x1={mean.x - e.x * len} y1={mean.y - e.y * len} x2={mean.x + e.x * len} y2={mean.y + e.y * len} stroke={k === 0 ? "var(--ink)" : "var(--ink-faint)"} strokeWidth={k === 0 ? 2.5 : 2} vectorEffect="non-scaling-stroke" />;
  };

  return (
    <PlaygroundFrame>
      <PlaygroundLayout
        settings={
          <>
            <Slider label="Cloud tilt" value={tilt} min={0} max={180} step={5} onChange={setTilt} format={(v) => `${v}°`} />
            <Slider label="Flatness" value={flatness} min={0.1} max={1} step={0.05} onChange={setFlatness} format={(v) => (v >= 0.95 ? "round" : v.toFixed(2))} />
            <Toggle label="x in other units (×3)" checked={units} onChange={setUnits} />
            <Toggle label="Standardise features" checked={std} onChange={setStd} />
            <div className="col-span-2 lg:col-span-1">
              <Slider label="Projection angle" value={angle} min={0} max={180} step={1} onChange={setAngle} format={(v) => `${v}°`} />
            </div>
            <button className="btn col-span-2 lg:col-span-1" onClick={() => setAngle(Math.round(deg(pc1Angle(pca))))}>
              Snap to PC1
            </button>
          </>
        }
        main={
          <>
            <PlaneView
              extent={EXTENT}
              points={points}
              overlay={
                <>
                  {projections.map(({ p, q }, i) => (
                    <line key={i} x1={p.x} y1={p.y} x2={q.x} y2={q.y} stroke="var(--bwd)" strokeWidth={1} strokeOpacity={0.75} vectorEffect="non-scaling-stroke" />
                  ))}
                  <line x1={mean.x - v.x * 3} y1={mean.y - v.y * 3} x2={mean.x + v.x * 3} y2={mean.y + v.y * 3} stroke="var(--fwd)" strokeWidth={1.75} vectorEffect="non-scaling-stroke" />
                  {arrow(0)}
                  {arrow(1)}
                </>
              }
              label={`Projection of the data onto a line at ${angle} degrees`}
            />
            <Note>
              <span className="font-semibold text-fwd">Blue</span>: the projection line and each point’s shadow on it. <span className="font-semibold text-bwd">Orange</span>: what the projection loses.
              Ink axes: PC1 (dark) and PC2 (light), ±2 standard deviations.
            </Note>
          </>
        }
        side={
          <>
            <SeriesChart series={[{ label: "Variance kept along the line", data: curve }]} markerX={angle} xLabel="angle 0° to 180°" label="Variance captured for each projection angle" />
            <Stats>
              <Stat label="Variance kept" value={kept.toFixed(4)} />
              <Stat label="Error (lost)" value={lost.toFixed(4)} />
              <Stat label="Total" value={pca.total.toFixed(4)} />
            </Stats>
            <Stats>
              <Stat label="PC1 angle" value={`${deg(pc1Angle(pca)).toFixed(0)}°`} />
              <Stat label="PC1 explains" value={`${((pca.values[0] / pca.total) * 100).toFixed(1)}%`} />
              <Stat label="PC2 explains" value={`${((pca.values[1] / pca.total) * 100).toFixed(1)}%`} />
            </Stats>
            <Note>Kept + lost always equals the total. Maximising one minimises the other.</Note>
          </>
        }
      />
    </PlaygroundFrame>
  );
}
