"use client";

import { SPEEDS, type Stepper } from "@/lib/engine/useStepper";

/** Standard transport for every playground: reset, step back, play/pause, step, speed, scrubber. */
export function PlayerControls<S>({ run, stepLabel = "Step" }: { run: Stepper<S>; stepLabel?: string }) {
  const finished = run.done && !run.playing;
  return (
    <div className="flex flex-wrap items-center gap-x-4 gap-y-3">
      <div className="flex items-center gap-1.5" role="group" aria-label="Playback">
        <button className="btn" onClick={run.reset} aria-label="Reset to start" title="Reset">
          <svg width="14" height="14" viewBox="0 0 14 14" aria-hidden="true">
            <path d="M2 2v10M12 2 5 7l7 5z" fill="currentColor" stroke="currentColor" strokeWidth="1.5" strokeLinejoin="round" />
          </svg>
        </button>
        <button className="btn" onClick={run.back} disabled={run.cursor === 0} aria-label="Step back" title="Step back">
          <svg width="14" height="14" viewBox="0 0 14 14" aria-hidden="true">
            <path d="M10 2 4 7l6 5z" fill="currentColor" />
          </svg>
        </button>
        {/* A finished run offers Replay instead of going dead (a greyed-out Play looked broken). */}
        <button
          className="btn btn-primary"
          onClick={
            finished
              ? () => {
                  run.reset();
                  run.play();
                }
              : run.toggle
          }
        >
          {run.playing ? "Pause" : finished ? "Replay" : "Play"}
        </button>
        <button className="btn" onClick={() => run.forward(1)} disabled={run.done} aria-label="Step forward" title="Step forward">
          <svg width="14" height="14" viewBox="0 0 14 14" aria-hidden="true">
            <path d="M4 2l6 5-6 5z" fill="currentColor" />
          </svg>
        </button>
      </div>

      <label className="flex items-center gap-2">
        <span className="field-label">Speed</span>
        <select className="select" value={run.speed} onChange={(e) => run.setSpeed(Number(e.target.value))}>
          {SPEEDS.map((s) => (
            <option key={s} value={s}>
              {s}/s
            </option>
          ))}
        </select>
      </label>

      <label className="flex min-w-[12rem] flex-1 items-center gap-3">
        <span className="field-label num whitespace-nowrap">
          {stepLabel} {run.step.toLocaleString("en-US")}
        </span>
        <input
          type="range"
          className="w-full"
          min={0}
          max={Math.max(0, run.historyLength - 1)}
          value={run.cursor}
          onChange={(e) => run.seek(Number(e.target.value))}
          aria-label="Scrub through history"
        />
      </label>
      {finished && (
        <p role="status" className="w-full text-sm text-ink-soft">
          Finished after {run.step.toLocaleString("en-US")} {stepLabel.toLowerCase()}s. Press <span className="font-semibold text-ink">Replay</span> to run it again, or change a setting.
        </p>
      )}
    </div>
  );
}
