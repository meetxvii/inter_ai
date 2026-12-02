"use client";

import { useSyncExternalStore, type ReactNode } from "react";

type Mode = "simple" | "practitioner";

/** The chosen reading mode is remembered across pages (localStorage) and tabs (storage event). */
const KEY = "inter_ai.readingMode";
const listeners = new Set<() => void>();
const subscribe = (cb: () => void) => {
  listeners.add(cb);
  window.addEventListener("storage", cb);
  return () => {
    listeners.delete(cb);
    window.removeEventListener("storage", cb);
  };
};
const read = (): Mode => (window.localStorage.getItem(KEY) === "practitioner" ? "practitioner" : "simple");
const write = (m: Mode) => {
  window.localStorage.setItem(KEY, m);
  listeners.forEach((cb) => cb());
};

const LABELS: Record<Mode, { label: string; hint: string }> = {
  simple: { label: "Explained simply", hint: "Plain words, real-world examples and small interactive pictures." },
  practitioner: { label: "Practitioner notes", hint: "The short version for people who already know the basics." },
};

/**
 * Two server-rendered versions of the intuition section. Both stay in the DOM
 * (so widgets keep their state when you switch back); only one is visible.
 */
export function ReadingModes({ simple, practitioner }: { simple: ReactNode; practitioner: ReactNode }) {
  const mode = useSyncExternalStore(subscribe, read, () => "simple" as Mode);
  return (
    <div>
      <div className="flex flex-wrap items-center gap-x-4 gap-y-2">
        <div className="segmented" role="group" aria-label="Reading mode">
          {(Object.keys(LABELS) as Mode[]).map((m) => (
            <button key={m} type="button" aria-pressed={mode === m} onClick={() => write(m)}>
              {LABELS[m].label}
            </button>
          ))}
        </div>
        <p className="text-sm text-ink-faint">{LABELS[mode].hint}</p>
      </div>
      <div className="mt-6" hidden={mode !== "simple"}>
        {simple}
      </div>
      <div className="mt-6" hidden={mode !== "practitioner"}>
        {practitioner}
      </div>
    </div>
  );
}
