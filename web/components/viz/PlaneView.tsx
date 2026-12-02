"use client";

import { useEffect, useRef, useState, type ReactNode } from "react";
import { usePalette } from "@/lib/viz/palette";
import { useHydrated } from "@/lib/viz/useHydrated";

/** [xmin, xmax, ymin, ymax] in data units. */
export type Extent = [number, number, number, number];

export interface PlanePoint {
  x: number;
  y: number;
  color: string;
  /** Extra ring around the point (support vectors, k nearest neighbours, …). */
  ring?: boolean;
  /** Outline only (test points, unlabeled data). */
  hollow?: boolean;
  r?: number;
}

export interface Contour {
  f: (x: number, y: number) => number;
  level: number;
  color?: string;
  /** Only reliable for long smooth contours: dashes restart on each marching-squares segment. Prefer colour/width. */
  dash?: number[];
  width?: number;
}

interface Props {
  extent?: Extent;
  /** Background colour per location, or null for plain paper. */
  shade?: (x: number, y: number) => readonly [number, number, number] | null;
  resolution?: number;
  points?: PlanePoint[];
  contours?: Contour[];
  contourResolution?: number;
  /** SVG drawn in data coordinates, y up. Use vectorEffect="non-scaling-stroke" on strokes. */
  overlay?: ReactNode;
  /** Called with data coordinates when the plot is clicked or tapped. */
  onPick?: (x: number, y: number) => void;
  /** height / width */
  aspect?: number;
  label: string;
}

/**
 * The shared 2-D plane: background shading, contour lines, data points and an
 * SVG overlay, all in data coordinates. Classifier, clustering and PCA views
 * build on it.
 */
export function PlaneView({
  extent = [-1.5, 1.5, -1.5, 1.5],
  shade,
  resolution = 60,
  points = [],
  contours = [],
  contourResolution = 110,
  overlay,
  onPick,
  aspect = 1,
  label,
}: Props) {
  const canvasRef = useRef<HTMLCanvasElement>(null);
  const palette = usePalette();
  const hydrated = useHydrated();
  const [width, setWidth] = useState(0);

  useEffect(() => {
    const canvas = canvasRef.current;
    if (!canvas) return;
    const ro = new ResizeObserver((entries) => setWidth(Math.round(entries[0].contentRect.width)));
    ro.observe(canvas);
    return () => ro.disconnect();
  }, []);

  useEffect(() => {
    const canvas = canvasRef.current;
    if (!canvas || width === 0) return;
    const dpr = window.devicePixelRatio || 1;
    const W = Math.round(width * dpr);
    const H = Math.round(width * aspect * dpr);
    if (canvas.width !== W || canvas.height !== H) {
      canvas.width = W;
      canvas.height = H;
    }
    const ctx = canvas.getContext("2d");
    if (!ctx) return;
    const [x0, x1, y0, y1] = extent;
    const px = (x: number) => ((x - x0) / (x1 - x0)) * W;
    const py = (y: number) => ((y1 - y) / (y1 - y0)) * H;

    ctx.fillStyle = palette.raised;
    ctx.fillRect(0, 0, W, H);

    if (shade) {
      const cols = resolution;
      const rows = Math.max(1, Math.round(resolution * aspect));
      const img = ctx.createImageData(cols, rows);
      for (let r = 0; r < rows; r++) {
        for (let c = 0; c < cols; c++) {
          const x = x0 + ((c + 0.5) / cols) * (x1 - x0);
          const y = y1 - ((r + 0.5) / rows) * (y1 - y0);
          const rgb = shade(x, y);
          const o = (r * cols + c) * 4;
          if (rgb) {
            img.data[o] = rgb[0];
            img.data[o + 1] = rgb[1];
            img.data[o + 2] = rgb[2];
            img.data[o + 3] = 255;
          }
        }
      }
      const off = document.createElement("canvas");
      off.width = cols;
      off.height = rows;
      off.getContext("2d")!.putImageData(img, 0, 0);
      ctx.imageSmoothingEnabled = true;
      ctx.drawImage(off, 0, 0, W, H);
    }

    // axes through the origin
    ctx.strokeStyle = palette.rule;
    ctx.lineWidth = dpr;
    ctx.setLineDash([]);
    ctx.beginPath();
    if (x0 < 0 && x1 > 0) {
      ctx.moveTo(px(0), 0);
      ctx.lineTo(px(0), H);
    }
    if (y0 < 0 && y1 > 0) {
      ctx.moveTo(0, py(0));
      ctx.lineTo(W, py(0));
    }
    ctx.stroke();

    // contours (marching squares)
    for (const contour of contours) {
      const n = contourResolution;
      const m = Math.max(1, Math.round(n * aspect));
      const gx = (i: number) => x0 + (i / n) * (x1 - x0);
      const gy = (j: number) => y1 - (j / m) * (y1 - y0);
      const v: number[][] = [];
      for (let j = 0; j <= m; j++) {
        const row: number[] = [];
        for (let i = 0; i <= n; i++) row.push(contour.f(gx(i), gy(j)) - contour.level);
        v.push(row);
      }
      ctx.strokeStyle = contour.color ?? palette.ink;
      ctx.lineWidth = (contour.width ?? 1.75) * dpr;
      ctx.setLineDash((contour.dash ?? []).map((d) => d * dpr));
      ctx.beginPath();
      for (let j = 0; j < m; j++) {
        for (let i = 0; i < n; i++) {
          const a = v[j][i], b = v[j][i + 1], c = v[j + 1][i + 1], d = v[j + 1][i];
          const hits: [number, number][] = [];
          const edge = (va: number, vb: number, ax: number, ay: number, bx: number, by: number) => {
            if ((va < 0) !== (vb < 0)) {
              const t = va / (va - vb);
              hits.push([ax + (bx - ax) * t, ay + (by - ay) * t]);
            }
          };
          edge(a, b, i, j, i + 1, j);
          edge(b, c, i + 1, j, i + 1, j + 1);
          edge(c, d, i + 1, j + 1, i, j + 1);
          edge(d, a, i, j + 1, i, j);
          for (let k = 0; k + 1 < hits.length; k += 2) {
            ctx.moveTo((hits[k][0] / n) * W, (hits[k][1] / m) * H);
            ctx.lineTo((hits[k + 1][0] / n) * W, (hits[k + 1][1] / m) * H);
          }
        }
      }
      ctx.stroke();
    }
    ctx.setLineDash([]);

    // points
    for (const p of points) {
      const r = (p.r ?? 3.6) * dpr;
      ctx.beginPath();
      ctx.arc(px(p.x), py(p.y), r, 0, 2 * Math.PI);
      if (p.hollow) {
        ctx.lineWidth = 1.5 * dpr;
        ctx.strokeStyle = p.color;
        ctx.stroke();
      } else {
        ctx.fillStyle = p.color;
        ctx.fill();
        ctx.lineWidth = 1.25 * dpr;
        ctx.strokeStyle = palette.raised;
        ctx.stroke();
      }
      if (p.ring) {
        ctx.beginPath();
        ctx.arc(px(p.x), py(p.y), r + 3 * dpr, 0, 2 * Math.PI);
        ctx.lineWidth = 1.5 * dpr;
        ctx.strokeStyle = palette.ink;
        ctx.stroke();
      }
    }
  }, [width, extent, shade, resolution, points, contours, contourResolution, aspect, palette]);

  const [x0, x1, y0, y1] = extent;
  return (
    <div
      className={`relative w-full overflow-hidden rounded-[4px] border border-rule ${onPick ? "cursor-crosshair" : ""}`}
      style={{ aspectRatio: `${1 / aspect}` }}
      onPointerDown={
        onPick
          ? (e) => {
              const rect = e.currentTarget.getBoundingClientRect();
              onPick(x0 + ((e.clientX - rect.left) / rect.width) * (x1 - x0), y1 - ((e.clientY - rect.top) / rect.height) * (y1 - y0));
            }
          : undefined
      }
    >
      <canvas ref={canvasRef} role="img" aria-label={label} className="block h-full w-full" />
      {overlay && hydrated && (
        <svg
          className="pointer-events-none absolute inset-0 h-full w-full"
          viewBox={`${x0} ${-y1} ${x1 - x0} ${y1 - y0}`}
          preserveAspectRatio="none"
          aria-hidden="true"
        >
          <g transform="scale(1,-1)">{overlay}</g>
        </svg>
      )}
    </div>
  );
}
