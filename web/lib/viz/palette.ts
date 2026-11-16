"use client";

import { useSyncExternalStore } from "react";

/**
 * Canvas/SVG code can't read CSS variables cheaply per pixel, so the palette is
 * mirrored here. Keep in sync with app/globals.css and python/inter_ai/style.py.
 */
export interface Palette {
  paper: string;
  raised: string;
  ink: string;
  inkSoft: string;
  inkFaint: string;
  rule: string;
  /** class 1 · forward · positive */
  fwd: string;
  /** class 0 · gradient · negative */
  bwd: string;
}

export const LIGHT: Palette = {
  paper: "#f5f7fa",
  raised: "#ffffff",
  ink: "#18202c",
  inkSoft: "#4a5466",
  inkFaint: "#737d8f",
  rule: "#dce1e8",
  fwd: "#2563c9",
  bwd: "#d4541a",
};

export const DARK: Palette = {
  paper: "#11151b",
  raised: "#171c24",
  ink: "#e4e8ee",
  inkSoft: "#a9b2c1",
  inkFaint: "#7c8596",
  rule: "#2a313c",
  fwd: "#6fa6ff",
  bwd: "#ff8f57",
};

const QUERY = "(prefers-color-scheme: dark)";
const subscribe = (cb: () => void) => {
  const m = window.matchMedia(QUERY);
  m.addEventListener("change", cb);
  return () => m.removeEventListener("change", cb);
};

export function usePalette(): Palette {
  const dark = useSyncExternalStore(
    subscribe,
    () => window.matchMedia(QUERY).matches,
    () => false,
  );
  return dark ? DARK : LIGHT;
}

export function hexToRgb(hex: string): [number, number, number] {
  const n = parseInt(hex.slice(1), 16);
  return [(n >> 16) & 255, (n >> 8) & 255, n & 255];
}
