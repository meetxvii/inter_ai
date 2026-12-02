"use client";

import { useCallback, useMemo, type ComponentProps } from "react";
import type { LabeledPoint } from "@/lib/datasets/classification2d";
import { mix, usePalette } from "@/lib/viz/palette";
import { PlaneView, type PlanePoint } from "./PlaneView";

type PlaneProps = ComponentProps<typeof PlaneView>;

interface Props extends Pick<PlaneProps, "contours" | "overlay" | "onPick" | "resolution"> {
  /** Probability of class 1 at (x, y). */
  predict: (x: number, y: number) => number;
  points: LabeledPoint[];
  /** Plot covers [-domain, domain]². */
  domain?: number;
  /** Indices of `points` to ring (support vectors, neighbours, …). */
  ringed?: ReadonlySet<number>;
  /** Extra points drawn on top (e.g. a query point). */
  extraPoints?: PlanePoint[];
  label: string;
}

/**
 * Shared classification-2d view: background = model confidence (orange → class 0,
 * blue → class 1, paper = unsure), dots = data coloured by true label.
 */
export function DecisionBoundary({ predict, points, domain = 1.5, ringed, extraPoints, label, ...rest }: Props) {
  const palette = usePalette();
  const shade = useCallback(
    (x: number, y: number) => {
      const p = predict(x, y);
      return mix(palette.raised, p >= 0.5 ? palette.fwd : palette.bwd, Math.min(1, Math.abs(p - 0.5) * 2) * 0.5);
    },
    [predict, palette],
  );
  const planePoints = useMemo<PlanePoint[]>(
    () => [
      ...points.map((p, i) => ({ x: p.x, y: p.y, color: p.label === 1 ? palette.fwd : palette.bwd, ring: ringed?.has(i) })),
      ...(extraPoints ?? []),
    ],
    [points, ringed, extraPoints, palette],
  );
  const extent = useMemo<[number, number, number, number]>(() => [-domain, domain, -domain, domain], [domain]);
  return <PlaneView extent={extent} shade={shade} points={planePoints} label={label} {...rest} />;
}
