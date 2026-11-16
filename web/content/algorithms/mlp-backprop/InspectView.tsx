"use client";

import { useState } from "react";
import { InlineMd } from "@/components/InlineMd";
import { PlayerControls } from "@/components/viz/PlayerControls";
import { useStepper } from "@/lib/engine/useStepper";
import { PHASES, type InspectState, type Phase, inspectAlgo } from "./algo";

const PHASE_LABEL: Record<(typeof PHASES)[number], string> = {
  "forward-hidden": "Forward: hidden",
  "forward-output": "Forward: output",
  loss: "Loss",
  "backward-output": "Backward: output",
  "backward-hidden": "Backward: hidden",
  update: "Update",
};

const f = (v: number) => (v < 0 ? "−" : "") + Math.abs(v).toFixed(3);
/** For KaTeX strings. */
const k = (v: number) => (v < 0 ? "-" : "") + Math.abs(v).toFixed(3);

const reached = (phase: Phase, target: Phase) =>
  phase !== "ready" && PHASES.indexOf(phase as (typeof PHASES)[number]) >= PHASES.indexOf(target as (typeof PHASES)[number]);

function explain(s: InspectState): { title: string; body: string; math: string[] } {
  const { calc, net } = s;
  const p = s.samples[s.sampleIndex];
  const [x1, x2] = [p.x, p.y];
  const h = net.layers[0];
  const o = net.layers[1];
  const [z1, z2] = calc.zs[0];
  const [a1, a2] = calc.as[1];
  const yhat = calc.as[2][0];
  const dOut = calc.deltas[1][0];
  const [dh1, dh2] = calc.deltas[0];
  switch (s.phase) {
    case "ready":
      return {
        title: "Ready",
        body: `The network will see the input $(${x1}, ${x2})$, whose true label is $y = ${p.label}$. Step through to watch one full learning update.`,
        math: [],
      };
    case "forward-hidden":
      return {
        title: "Each hidden unit sums its inputs, then squashes",
        body: "A weighted sum of the inputs plus a bias gives $z$. The sigmoid turns it into an activation $a$ between 0 and 1.",
        math: [
          `$z_1 = ${k(h.W[0])}\\cdot${x1} + ${k(h.W[1])}\\cdot${x2} + ${k(h.b[0])} = ${k(z1)}$, $a_1 = \\sigma(z_1) = ${k(a1)}$`,
          `$z_2 = ${k(h.W[2])}\\cdot${x1} + ${k(h.W[3])}\\cdot${x2} + ${k(h.b[1])} = ${k(z2)}$, $a_2 = \\sigma(z_2) = ${k(a2)}$`,
        ],
      };
    case "forward-output":
      return {
        title: "The output unit does the same with the hidden activations",
        body: "Its sigmoid output $\\hat y$ is the network’s probability that the label is 1.",
        math: [`$\\hat y = \\sigma(${k(o.W[0])}\\cdot${k(a1)} + ${k(o.W[1])}\\cdot${k(a2)} + ${k(o.b[0])}) = ${k(yhat)}$`],
      };
    case "loss":
      return {
        title: "The loss measures how wrong that was",
        body: "Cross-entropy is small when the network gave the true label a high probability and grows fast when it was confidently wrong.",
        math: [
          p.label === 1
            ? `$L = -\\log \\hat y = -\\log ${k(yhat)} = ${k(calc.loss)}$`
            : `$L = -\\log(1 - \\hat y) = -\\log ${k(1 - yhat)} = ${k(calc.loss)}$`,
        ],
      };
    case "backward-output":
      return {
        title: "Blame starts at the output",
        body: "With a sigmoid output and cross-entropy, the error signal is simply prediction minus target. Each incoming weight’s gradient is that error times the activation that fed it.",
        math: [
          `$\\delta_{out} = \\hat y - y = ${k(yhat)} - ${p.label} = ${k(dOut)}$`,
          `$\\partial L/\\partial w_{h_1} = \\delta_{out}\\cdot a_1 = ${k(calc.dW[1][0])}$, $\\partial L/\\partial w_{h_2} = ${k(calc.dW[1][1])}$`,
        ],
      };
    case "backward-hidden":
      return {
        title: "The error flows back through the same weights",
        body: "Each hidden unit gets the output error scaled by the weight connecting them, times how sensitive the unit was, $\\sigma'(z) = a(1-a)$. This reuse of the forward values is the chain rule, and it’s why backprop is cheap.",
        math: [
          `$\\delta_1 = ${k(o.W[0])}\\cdot${k(dOut)}\\cdot${k(a1)}(1-${k(a1)}) = ${k(dh1)}$`,
          `$\\delta_2 = ${k(o.W[1])}\\cdot${k(dOut)}\\cdot${k(a2)}(1-${k(a2)}) = ${k(dh2)}$`,
        ],
      };
    case "update": {
      const after = s.updated!;
      return {
        title: "Every weight takes a small step downhill",
        body: `Each weight moves against its gradient, scaled by the learning rate $\\eta = ${s.lr}$. The loss on this sample drops from ${f(calc.loss)} to ${f(after.lossAfter)}. Next step moves on to the next XOR corner.`,
        math: [`$w \\leftarrow w - \\eta\\,\\partial L/\\partial w$`],
      };
    }
  }
}

function MicroNet({ s }: { s: InspectState }) {
  const { calc, net, phase } = s;
  const isUpdate = phase === "update";
  const shown = s.updated && isUpdate ? s.updated.net : net;
  const p = s.samples[s.sampleIndex];
  // Inputs and hidden units share rows, so the two straight edges are horizontal and the
  // crossing edges get labels near the hidden end (t ≈ 0.75), away from the crossing point.
  const pos = { i: [[60, 70], [60, 240]], h: [[300, 70], [300, 240]], o: [[510, 155]] } as const;
  const fwdHidden = reached(phase, "forward-hidden");
  const fwdOut = reached(phase, "forward-output");
  const bOut = reached(phase, "backward-output");
  const bHid = reached(phase, "backward-hidden");
  const R = 30;

  const label = (x: number, y: number, text: string, color: string, weight = 400) => (
    <text x={x} y={y} textAnchor="middle" fontSize="12.5" fontWeight={weight} fill={color} stroke="var(--paper-raised)" strokeWidth="4" paintOrder="stroke">
      {text}
    </text>
  );

  const edge = (from: readonly number[], to: readonly number[], w: number, grad: number | null, active: "fwd" | "bwd" | null, key: string, t: number) => {
    const lx = from[0] + (to[0] - from[0]) * t;
    const ly = from[1] + (to[1] - from[1]) * t;
    return (
      <g key={key}>
        <line
          x1={from[0]}
          y1={from[1]}
          x2={to[0]}
          y2={to[1]}
          stroke={active === "fwd" ? "var(--fwd)" : active === "bwd" ? "var(--bwd)" : "var(--rule)"}
          strokeWidth={active ? 2.5 : 1.5}
        />
        {label(lx, ly - 7, `w ${f(w)}`, "var(--ink-soft)")}
        {grad !== null && label(lx, ly + 16, `∂ ${f(grad)}`, "var(--bwd)", 600)}
      </g>
    );
  };

  const node = (at: readonly number[], name: string, value: string | null, delta: number | null, key: string, deltaAbove = false) => (
    <g key={key}>
      <circle cx={at[0]} cy={at[1]} r={R} fill="var(--paper-raised)" stroke="var(--ink)" strokeWidth={1.5} />
      <text x={at[0]} y={value ? at[1] - 4 : at[1] + 4} textAnchor="middle" fontSize="11.5" fill="var(--ink-faint)">
        {name}
      </text>
      {value && (
        <text x={at[0]} y={at[1] + 13} textAnchor="middle" fontSize="13" fontWeight="600" fill="var(--ink)">
          {value}
        </text>
      )}
      {delta !== null && label(at[0], deltaAbove ? at[1] - R - 9 : at[1] + R + 18, `δ ${f(delta)}`, "var(--bwd)", 600)}
    </g>
  );

  const h = shown.layers[0];
  const o = shown.layers[1];
  return (
    <figure className="min-w-0">
      {/* Keep labels legible on phones: the diagram scrolls sideways instead of shrinking. */}
      <div className="overflow-x-auto">
        <svg viewBox="0 10 580 300" className="block w-full min-w-[32rem]" role="img" aria-label={`Two-two-one network, phase ${phase}`}>
          {[0, 1].map((j) =>
            [0, 1].map((i) =>
              edge(
                pos.i[i],
                pos.h[j],
                h.W[j * 2 + i],
                bHid && !isUpdate ? calc.dW[0][j * 2 + i] : null,
                phase === "forward-hidden" ? "fwd" : phase === "backward-hidden" ? "bwd" : null,
                `ih${i}${j}`,
                i === j ? 0.5 : 0.76,
              ),
            ),
          )}
          {[0, 1].map((j) =>
            edge(pos.h[j], pos.o[0], o.W[j], bOut && !isUpdate ? calc.dW[1][j] : null, phase === "forward-output" ? "fwd" : phase === "backward-output" ? "bwd" : null, `ho${j}`, 0.5),
          )}
          {node(pos.i[0], "x₁", String(p.x), null, "i0")}
          {node(pos.i[1], "x₂", String(p.y), null, "i1")}
          {[0, 1].map((j) => node(pos.h[j], `a${j === 0 ? "₁" : "₂"}`, fwdHidden ? f(calc.as[1][j]) : null, bHid ? calc.deltas[0][j] : null, `h${j}`, j === 0))}
          {node(pos.o[0], "ŷ", fwdOut ? f(calc.as[2][0]) : null, bOut ? calc.deltas[1][0] : null, "o")}
          {label(510, 105, `target y = ${p.label}`, "var(--ink-soft)")}
        </svg>
      </div>
      <figcaption className="mt-1 text-xs text-ink-soft">
        <span className="font-semibold">w</span> weight, <span className="font-semibold text-bwd">∂</span> its gradient ∂L/∂w,{" "}
        <span className="font-semibold text-bwd">δ</span> the unit’s error signal ∂L/∂z.
      </figcaption>
    </figure>
  );
}

export function InspectView({ active = true }: { active?: boolean }) {
  const [lr, setLr] = useState(0.5);
  const run = useStepper(inspectAlgo, { seed: 3, lr }, { initialSpeed: 1 });
  // A hidden tab shouldn't keep training in the background.
  if (!active && run.playing) run.pause();
  const s = run.state;
  const text = explain(s);
  const p = s.samples[s.sampleIndex];

  return (
    <div className="grid grid-cols-[minmax(0,1fr)] gap-6">
      <ol className="flex flex-wrap gap-x-1 gap-y-2 text-sm" aria-label="Phases of one training step">
        {PHASES.map((ph) => {
          const current = s.phase === ph;
          const backward = ph.startsWith("backward") || ph === "update";
          return (
            <li
              key={ph}
              aria-current={current ? "step" : undefined}
              className={`rounded px-2.5 py-1 font-semibold ${current ? (backward ? "bg-bwd text-white" : "bg-fwd text-white") : "text-ink-faint"}`}
            >
              {PHASE_LABEL[ph]}
            </li>
          );
        })}
      </ol>

      <div className="grid grid-cols-[minmax(0,1fr)] gap-6 lg:grid-cols-[minmax(0,1.15fr)_minmax(0,1fr)] lg:gap-10">
        <MicroNet s={s} />
        <div aria-live="polite">
          <h3 className="text-lg font-bold leading-snug">{text.title}</h3>
          <p className="mt-2 font-serif text-[1.0625rem] leading-relaxed text-ink-soft">
            <InlineMd text={text.body} />
          </p>
          {text.math.length > 0 && (
            <ul className="mt-4 space-y-2 overflow-x-auto overflow-y-hidden py-1">
              {text.math.map((m) => (
                <li key={m}>
                  <InlineMd text={m} />
                </li>
              ))}
            </ul>
          )}
        </div>
      </div>

      <div className="flex flex-wrap items-end justify-between gap-4">
        <PlayerControls run={run} />
        <div className="flex items-center gap-5 text-sm text-ink-soft">
          <span>
            Sample ({p.x}, {p.y}) → label {p.label}. Updates so far: {s.updates}
          </span>
          <label className="flex items-center gap-2">
            <span className="field-label">Learning rate</span>
            <select className="select" value={lr} onChange={(e) => setLr(Number(e.target.value))}>
              {[0.1, 0.5, 1, 2].map((v) => (
                <option key={v} value={v}>
                  {v}
                </option>
              ))}
            </select>
          </label>
        </div>
      </div>
    </div>
  );
}
