"use client";

import { useSyncExternalStore } from "react";

const subscribe = () => () => {};

/**
 * false during SSR and hydration, true afterwards.
 *
 * Plots computed from data must not be server-rendered as SVG attributes:
 * Node's and the browser's V8 can differ in the last bits of Math.sin/log/exp,
 * which breaks hydration. Render data-dependent SVG only when this is true
 * (canvas content is browser-only anyway).
 */
export function useHydrated(): boolean {
  return useSyncExternalStore(subscribe, () => true, () => false);
}
