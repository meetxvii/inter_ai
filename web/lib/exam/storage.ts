"use client";

/**
 * Exam results, kept in this browser's localStorage only (no accounts, no server).
 * Every access is wrapped in try/catch: private windows and blocked storage just
 * mean nothing is remembered. React reads it through useExamStore(), whose server
 * snapshot is empty, so saved scores appear only after hydration.
 */
import { useSyncExternalStore } from "react";
import { refKey, type ExamItem, type Grade, percent } from "./build";

const KEY = "inter_ai.exam.v1";
const CHANGE = "inter_ai:exam-store";
const HISTORY = 30;

export interface ModuleRecord {
  /** Percent correct. */
  best: number;
  last: number;
  attempts: number;
  lastAt: number;
}

export interface AttemptRecord {
  at: number;
  slugs: string[];
  mode: ExamMode;
  correct: number;
  total: number;
}

export type ExamMode = "practice" | "exam";

export interface ExamStore {
  /** Single-module attempts only: a module's score from a few questions in a mixed exam would be noise. */
  modules: Record<string, ModuleRecord>;
  /** "slug/id" → answered correctly last time it was asked. */
  questions: Record<string, boolean>;
  /** Most recent first. */
  history: AttemptRecord[];
}

const EMPTY: ExamStore = { modules: {}, questions: {}, history: [] };

let cachedRaw: string | null = null;
let cached: ExamStore = EMPTY;

function read(): ExamStore {
  let raw: string | null = null;
  try {
    raw = window.localStorage.getItem(KEY);
  } catch {
    return EMPTY;
  }
  if (raw === cachedRaw) return cached;
  cachedRaw = raw;
  try {
    const parsed = raw ? (JSON.parse(raw) as Partial<ExamStore>) : {};
    cached = { modules: parsed.modules ?? {}, questions: parsed.questions ?? {}, history: parsed.history ?? [] };
  } catch {
    cached = EMPTY;
  }
  return cached;
}

function write(store: ExamStore) {
  try {
    window.localStorage.setItem(KEY, JSON.stringify(store));
  } catch {
    // Storage full or blocked: results just aren't remembered.
  }
  window.dispatchEvent(new Event(CHANGE));
}

function subscribe(onChange: () => void) {
  const onStorage = (e: StorageEvent) => {
    if (e.key === KEY) onChange();
  };
  window.addEventListener("storage", onStorage);
  window.addEventListener(CHANGE, onChange);
  return () => {
    window.removeEventListener("storage", onStorage);
    window.removeEventListener(CHANGE, onChange);
  };
}

export function useExamStore(): ExamStore {
  return useSyncExternalStore(subscribe, read, () => EMPTY);
}

/** Question keys ("slug/id") answered wrong the last time they were asked. */
export function missedKeys(store: ExamStore, slugs: readonly string[]): Set<string> {
  const prefixes = new Set(slugs);
  return new Set(
    Object.entries(store.questions)
      .filter(([key, ok]) => !ok && prefixes.has(key.slice(0, key.indexOf("/"))))
      .map(([key]) => key),
  );
}

export function recordAttempt(items: readonly ExamItem[], g: Grade, mode: ExamMode, at = Date.now()) {
  if (items.length === 0) return;
  const prev = read();
  const missed = new Set(g.missed.map(refKey));
  const questions = { ...prev.questions };
  for (const item of items) questions[refKey(item)] = !missed.has(refKey(item));

  const slugs = Object.keys(g.bySlug);
  const modules = { ...prev.modules };
  if (slugs.length === 1) {
    const pct = percent(g.total);
    const old = modules[slugs[0]];
    modules[slugs[0]] = {
      best: Math.max(old?.best ?? 0, pct),
      last: pct,
      attempts: (old?.attempts ?? 0) + 1,
      lastAt: at,
    };
  }

  const history = [{ at, slugs, mode, correct: g.total.correct, total: g.total.total }, ...prev.history].slice(0, HISTORY);
  write({ modules, questions, history });
}

export function clearResults() {
  write(EMPTY);
}
