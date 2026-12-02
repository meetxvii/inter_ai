/**
 * Persistent (structurally shared) history list: O(1) append keeps step() pure
 * while charts can still read the whole run.
 */
export interface Trail<T> {
  value: T;
  prev: Trail<T> | null;
}

export const pushTrail = <T>(prev: Trail<T> | null, value: T): Trail<T> => ({ value, prev });

export function trailToArray<T>(trail: Trail<T> | null): T[] {
  const out: T[] = [];
  for (let t = trail; t; t = t.prev) out.push(t.value);
  return out.reverse();
}

/** Record every step early on, then progressively sparser, so trails stay small on long runs. */
export const shouldRecord = (step: number) => step < 1000 || step % Math.ceil(step / 1000) === 0;
