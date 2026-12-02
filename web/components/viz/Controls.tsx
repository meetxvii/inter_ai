"use client";

import type { ReactNode } from "react";

/** Shared playground controls. Labels sit above inputs; values use tabular figures only where they change. */

export function Select<T extends string | number>({
  label,
  value,
  options,
  onChange,
  format = String,
}: {
  label: string;
  value: T;
  options: readonly T[];
  onChange: (v: T) => void;
  format?: (v: T) => string;
}) {
  return (
    <label className="flex flex-col gap-1">
      <span className="field-label">{label}</span>
      <select
        className="select"
        value={String(value)}
        onChange={(e) => onChange(options.find((o) => String(o) === e.target.value) as T)}
      >
        {options.map((o) => (
          <option key={String(o)} value={String(o)}>
            {format(o)}
          </option>
        ))}
      </select>
    </label>
  );
}

export function Slider({
  label,
  value,
  min,
  max,
  step,
  onChange,
  format = (v: number) => String(v),
}: {
  label: string;
  value: number;
  min: number;
  max: number;
  step: number;
  onChange: (v: number) => void;
  format?: (v: number) => string;
}) {
  return (
    <label className="flex flex-col gap-1">
      <span className="field-label">
        {label} {format(value)}
      </span>
      <input type="range" min={min} max={max} step={step} value={value} onChange={(e) => onChange(Number(e.target.value))} className="h-9" />
    </label>
  );
}

export function Toggle({ label, checked, onChange }: { label: string; checked: boolean; onChange: (v: boolean) => void }) {
  return (
    <label className="flex min-h-9 items-center gap-2 text-sm font-semibold text-ink-soft">
      <input type="checkbox" checked={checked} onChange={(e) => onChange(e.target.checked)} className="size-4 accent-[var(--ink)]" />
      {label}
    </label>
  );
}

export function Stat({ label, value }: { label: string; value: string }) {
  return (
    <div>
      <dt className="text-xs text-ink-faint">{label}</dt>
      <dd className="text-lg font-semibold">{value}</dd>
    </div>
  );
}

export function Stats({ children }: { children: ReactNode }) {
  return <dl className="grid grid-cols-3 gap-3">{children}</dl>;
}

export function Note({ children, tone = "soft" }: { children: ReactNode; tone?: "soft" | "warn" }) {
  return (
    <p role={tone === "warn" ? "status" : undefined} className={`text-xs leading-snug ${tone === "warn" ? "font-semibold text-bwd" : "text-ink-soft"}`}>
      {children}
    </p>
  );
}

/**
 * Standard playground grid: settings | main plot | side panel, transport underneath.
 * On narrow screens the transport moves directly under the settings so Play and the plot share a screen.
 */
export function PlaygroundLayout({
  settings,
  main,
  side,
  transport,
}: {
  settings: ReactNode;
  main: ReactNode;
  side?: ReactNode;
  transport?: ReactNode;
}) {
  return (
    <div className="grid grid-cols-[minmax(0,1fr)] gap-6 lg:grid-cols-[13rem_minmax(0,1fr)_minmax(0,1fr)] lg:gap-8">
      <fieldset className="grid grid-cols-2 content-start gap-x-4 gap-y-3 lg:grid-cols-1">
        <legend className="sr-only">Settings</legend>
        {settings}
      </fieldset>
      <div className="order-2 min-w-0 lg:order-none">{main}</div>
      {side && <div className="order-3 flex min-w-0 flex-col gap-5 lg:order-none">{side}</div>}
      {transport && <div className="order-1 lg:order-none lg:col-span-3">{transport}</div>}
    </div>
  );
}

/** Single-instrument wrapper for playgrounds that have no tabs. */
export function PlaygroundFrame({ children }: { children: ReactNode }) {
  return <div className="instrument p-4 sm:p-6">{children}</div>;
}
