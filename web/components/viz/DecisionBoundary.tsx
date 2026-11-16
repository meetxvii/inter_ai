"use client";

import { useEffect, useRef } from "react";
import type { LabeledPoint } from "@/lib/datasets/classification2d";
import { hexToRgb, usePalette } from "@/lib/viz/palette";

interface Props {
  /** Probability of class 1 at (x, y). */
  predict: (x: number, y: number) => number;
  points: LabeledPoint[];
  /** Plot covers [-domain, domain]². */
  domain?: number;
  /** Grid cells per side for the heatmap. */
  resolution?: number;
  label: string;
}

/**
 * Shared classification-2d view: background = model confidence (orange → class 0,
 * blue → class 1, paper = unsure), dots = data coloured by true label.
 */
export function DecisionBoundary({ predict, points, domain = 1.5, resolution = 60, label }: Props) {
  const canvasRef = useRef<HTMLCanvasElement>(null);
  const palette = usePalette();

  useEffect(() => {
    const canvas = canvasRef.current;
    if (!canvas) return;
    const cssSize = canvas.clientWidth;
    const dpr = window.devicePixelRatio || 1;
    const px = Math.round(cssSize * dpr);
    if (canvas.width !== px) {
      canvas.width = px;
      canvas.height = px;
    }
    const ctx = canvas.getContext("2d");
    if (!ctx) return;

    const toPx = (v: number) => ((v + domain) / (2 * domain)) * px;
    const paper = hexToRgb(palette.raised);
    const fwd = hexToRgb(palette.fwd);
    const bwd = hexToRgb(palette.bwd);

    // heatmap
    const img = ctx.createImageData(resolution, resolution);
    for (let r = 0; r < resolution; r++) {
      for (let c = 0; c < resolution; c++) {
        const x = -domain + ((c + 0.5) / resolution) * 2 * domain;
        const y = domain - ((r + 0.5) / resolution) * 2 * domain;
        const p = predict(x, y);
        const target = p >= 0.5 ? fwd : bwd;
        const t = Math.min(1, Math.abs(p - 0.5) * 2) * 0.5;
        const o = (r * resolution + c) * 4;
        img.data[o] = paper[0] + (target[0] - paper[0]) * t;
        img.data[o + 1] = paper[1] + (target[1] - paper[1]) * t;
        img.data[o + 2] = paper[2] + (target[2] - paper[2]) * t;
        img.data[o + 3] = 255;
      }
    }
    const off = document.createElement("canvas");
    off.width = resolution;
    off.height = resolution;
    off.getContext("2d")!.putImageData(img, 0, 0);
    ctx.imageSmoothingEnabled = true;
    ctx.drawImage(off, 0, 0, px, px);

    // axes through the origin
    ctx.strokeStyle = palette.rule;
    ctx.lineWidth = dpr;
    ctx.beginPath();
    ctx.moveTo(toPx(0), 0);
    ctx.lineTo(toPx(0), px);
    ctx.moveTo(0, toPx(0));
    ctx.lineTo(px, toPx(0));
    ctx.stroke();

    // data
    const radius = 3.6 * dpr;
    ctx.lineWidth = 1.5 * dpr;
    ctx.strokeStyle = palette.raised;
    for (const p of points) {
      ctx.beginPath();
      ctx.arc(toPx(p.x), px - toPx(p.y), radius, 0, 2 * Math.PI);
      ctx.fillStyle = p.label === 1 ? palette.fwd : palette.bwd;
      ctx.fill();
      ctx.stroke();
    }
  }, [predict, points, domain, resolution, palette]);

  return (
    <canvas
      ref={canvasRef}
      role="img"
      aria-label={label}
      className="block aspect-square w-full rounded-[4px] border border-rule"
    />
  );
}
