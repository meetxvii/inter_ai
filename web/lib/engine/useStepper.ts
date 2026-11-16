"use client";

import { useEffect, useReducer } from "react";
import type { StepAlgorithm } from "./types";

/**
 * Drives a StepAlgorithm: play/pause, single step, step back, speed, and a
 * bounded history for scrubbing. `step` is pure, so history is just an array of
 * states and stepping back moves a cursor.
 *
 * `params` must be JSON-serialisable: when its JSON changes, the run resets.
 */

export const SPEEDS = [1, 4, 15, 60, 240, 1000] as const;

interface RunState<S> {
  key: string;
  history: S[];
  /** Index into history of the state being shown. */
  cursor: number;
  /** Number of states dropped from the front of history (for absolute step numbers). */
  dropped: number;
  playing: boolean;
  speed: number;
}

type Action<P, S> =
  | { type: "reset"; key: string; initial: S }
  | { type: "forward"; n: number; algo: StepAlgorithm<P, S>; maxHistory: number }
  | { type: "back" }
  | { type: "seek"; index: number }
  | { type: "play" }
  | { type: "pause" }
  | { type: "speed"; speed: number };

function reducer<P, S>(st: RunState<S>, action: Action<P, S>): RunState<S> {
  switch (action.type) {
    case "reset":
      return { ...st, key: action.key, history: [action.initial], cursor: 0, dropped: 0, playing: false };
    case "forward": {
      const { algo, maxHistory } = action;
      let { history, cursor, dropped } = st;
      let playing = st.playing;
      let remaining = action.n;
      // Replay already-computed states first (after scrubbing back).
      const replay = Math.min(remaining, history.length - 1 - cursor);
      cursor += replay;
      remaining -= replay;
      if (remaining > 0) {
        const fresh: S[] = [];
        let current = history[cursor];
        for (let i = 0; i < remaining; i++) {
          if (algo.isDone?.(current)) {
            playing = false;
            break;
          }
          current = algo.step(current);
          fresh.push(current);
        }
        if (fresh.length) {
          history = history.concat(fresh);
          cursor = history.length - 1;
          const overflow = history.length - maxHistory;
          if (overflow > 0) {
            history = history.slice(overflow);
            cursor -= overflow;
            dropped += overflow;
          }
        }
      }
      if (algo.isDone?.(history[cursor]) && cursor === history.length - 1) playing = false;
      return { ...st, history, cursor, dropped, playing };
    }
    case "back":
      return { ...st, cursor: Math.max(0, st.cursor - 1), playing: false };
    case "seek":
      return { ...st, cursor: Math.min(Math.max(0, action.index), st.history.length - 1), playing: false };
    case "play":
      return { ...st, playing: true };
    case "pause":
      return { ...st, playing: false };
    case "speed":
      return { ...st, speed: action.speed };
  }
}

export interface Stepper<S> {
  state: S;
  /** Absolute step number of the shown state (0 = initial). */
  step: number;
  /** Cursor within the scrubbable history window. */
  cursor: number;
  historyLength: number;
  playing: boolean;
  done: boolean;
  speed: number;
  play(): void;
  pause(): void;
  toggle(): void;
  forward(n?: number): void;
  back(): void;
  seek(index: number): void;
  reset(): void;
  setSpeed(stepsPerSecond: number): void;
}

export function useStepper<P, S>(
  algo: StepAlgorithm<P, S>,
  params: P,
  { maxHistory = 3000, initialSpeed = 15 }: { maxHistory?: number; initialSpeed?: number } = {},
): Stepper<S> {
  const key = JSON.stringify(params);
  const [st, dispatch] = useReducer(
    reducer<P, S>,
    undefined,
    (): RunState<S> => ({
      key,
      history: [algo.init(params)],
      cursor: 0,
      dropped: 0,
      playing: false,
      speed: initialSpeed,
    }),
  );

  // Params changed → restart (React's "adjust state during render" pattern).
  if (st.key !== key) {
    dispatch({ type: "reset", key, initial: algo.init(params) });
  }

  useEffect(() => {
    if (!st.playing) return;
    let raf = 0;
    let last = performance.now();
    let carry = 0;
    const tick = (now: number) => {
      carry += ((now - last) / 1000) * st.speed;
      last = now;
      const n = Math.min(Math.floor(carry), 500);
      if (n > 0) {
        carry -= n;
        dispatch({ type: "forward", n, algo, maxHistory });
      }
      raf = requestAnimationFrame(tick);
    };
    raf = requestAnimationFrame(tick);
    return () => cancelAnimationFrame(raf);
  }, [st.playing, st.speed, algo, maxHistory]);

  const state = st.history[st.cursor];
  const done = Boolean(algo.isDone?.(state)) && st.cursor === st.history.length - 1;

  return {
    state,
    step: st.dropped + st.cursor,
    cursor: st.cursor,
    historyLength: st.history.length,
    playing: st.playing,
    done,
    speed: st.speed,
    play: () => dispatch({ type: "play" }),
    pause: () => dispatch({ type: "pause" }),
    toggle: () => dispatch({ type: st.playing ? "pause" : "play" }),
    forward: (n = 1) => dispatch({ type: "forward", n, algo, maxHistory }),
    back: () => dispatch({ type: "back" }),
    seek: (index) => dispatch({ type: "seek", index }),
    reset: () => dispatch({ type: "reset", key, initial: algo.init(params) }),
    setSpeed: (speed) => dispatch({ type: "speed", speed }),
  };
}
