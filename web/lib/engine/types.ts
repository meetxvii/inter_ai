/**
 * One interface for every interactive algorithm, whether it runs live in TS or
 * replays an offline-trained trace. Because `step` is pure, the runner keeps a
 * history of states and stepping back is just moving a cursor.
 */
export interface StepAlgorithm<P, S> {
  /** Build the initial state. Generate data with createRng(params.seed), never Math.random(). */
  init(params: P): S;
  /** PURE: return a new state; never mutate `state`. */
  step(state: S): S;
  /** Optional: stop auto-play when true (e.g. converged). */
  isDone?(state: S): boolean;
}
