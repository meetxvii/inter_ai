"use client";

/**
 * Mini-interactives for explain.mdx: a neuron as a weighted vote, the
 * perceptron learning rule one mistake at a time, and the XOR wall.
 * Blue = class 1 / positive weight, orange = class 0 / negative weight.
 */
import { useState } from "react";
import { ExplainFigure } from "@/components/explain/ExplainFigure";
import { Choice, DataPlot, Range, Readout, Side, Split, Story, type Scales } from "@/components/explain/widgets";
import { createRng } from "@/lib/engine/random";

/* ------------------------------------------------------------------ 1 */

const INPUTS = [
  { name: "It’s sunny", w0: 3 },
  { name: "A friend is coming", w0: 2 },
  { name: "Work tomorrow morning", w0: -4 },
];

/** Three yes/no inputs, a weight on each, a threshold: one artificial neuron. */
export function BeachNeuron() {
  const [on, setOn] = useState([true, false, true]);
  const [w, setW] = useState(INPUTS.map((i) => i.w0));
  const [threshold, setThreshold] = useState(1);
  const total = on.reduce((s, v, i) => s + (v ? w[i] : 0), 0);
  const go = total >= threshold;
  return (
    <ExplainFigure title="Should I go to the beach?" tryThis="Switch inputs on and off. Then change a weight or the threshold so that a friend coming is enough on its own.">
      <Split ratio="1.2fr_1fr">
        <div className="flex min-w-0 flex-col gap-3">
          {INPUTS.map((inp, i) => (
            <div key={inp.name} className="grid grid-cols-[minmax(0,1fr)_minmax(0,1.2fr)] items-center gap-3">
              <label className="flex items-center gap-2 text-sm font-semibold">
                <input type="checkbox" checked={on[i]} onChange={(e) => setOn(on.map((v, j) => (j === i ? e.target.checked : v)))} className="size-4 accent-[var(--ink)]" />
                {inp.name}
              </label>
              <Range label="weight" value={w[i]} min={-5} max={5} step={1} onChange={(v) => setW(w.map((x, j) => (j === i ? v : x)))} format={(v) => (v > 0 ? `+${v}` : String(v))} />
            </div>
          ))}
          <Range label="Threshold (how keen I need to be):" value={threshold} min={-3} max={6} step={1} onChange={setThreshold} />
        </div>
        <Side>
          <div className="rounded-[4px] border border-rule p-3 text-sm">
            <p className="num">
              {on.map((v, i) => (v ? `${w[i] >= 0 && i > 0 ? "+ " : ""}${w[i]}` : null)).filter(Boolean).join(" ") || "0"} = <b>{total}</b>
            </p>
            <p className="mt-1 text-ink-soft">
              {total} {go ? "≥" : "<"} threshold {threshold}
            </p>
            <p className="mt-2 text-lg font-bold">{go ? "Go to the beach" : "Stay home"}</p>
          </div>
          <Story>
            Each input is a yes (1) or no (0). The neuron multiplies each by its weight, adds them up, and fires if the total reaches the threshold. A negative weight is a reason against. Change the weights and you change the personality.
          </Story>
        </Side>
      </Split>
    </ExplainFigure>
  );
}

/* ------------------------------------------------------------------ 2 */

interface P {
  x: number;
  y: number;
  label: 1 | -1;
}

const PTS: P[] = (() => {
  const rng = createRng(14);
  return Array.from({ length: 18 }, (_, i) => {
    const label = (i % 2 ? 1 : -1) as 1 | -1;
    return { x: label * 0.45 + rng.normal() * 0.25 + 0.1, y: label * 0.35 + rng.normal() * 0.25, label };
  });
})();
const W0: [number, number, number] = [-0.3, 0.6, 0.2];
const LR = 0.3;

function LineAndShade({ s, w, dashed }: { s: Scales; w: [number, number, number]; dashed?: boolean }) {
  // w0·x + w1·y + b = 0
  const [a, b, c] = w;
  const [x0, x1] = [s.extent[0], s.extent[1]];
  if (Math.abs(b) < 1e-9) {
    const x = -c / a;
    return <line x1={s.sx(x)} x2={s.sx(x)} y1={0} y2={s.H} stroke="var(--ink)" strokeWidth={dashed ? 1.5 : 2.5} strokeDasharray={dashed ? "5 4" : undefined} />;
  }
  const y = (x: number) => -(a * x + c) / b;
  return <line x1={s.sx(x0)} y1={s.sy(y(x0))} x2={s.sx(x1)} y2={s.sy(y(x1))} stroke="var(--ink)" strokeWidth={dashed ? 1.5 : 2.5} strokeDasharray={dashed ? "5 4" : undefined} />;
}

/** Visit points one by one; a wrongly classified point drags the line toward itself. */
export function LearnFromMistakes() {
  const [hist, setHist] = useState<{ w: [number, number, number]; i: number; updated: boolean; mistakes: number }[]>([{ w: W0, i: -1, updated: false, mistakes: 0 }]);
  const cur = hist[hist.length - 1];
  const prev = hist.length > 1 ? hist[hist.length - 2] : null;
  const score = (w: [number, number, number], p: P) => w[0] * p.x + w[1] * p.y + w[2];
  const wrongNow = PTS.filter((p) => Math.sign(score(cur.w, p) || -1) !== p.label).length;
  const next = () => {
    const i = (cur.i + 1) % PTS.length;
    const p = PTS[i];
    const pred = score(cur.w, p) >= 0 ? 1 : -1;
    if (pred === p.label) setHist([...hist, { w: cur.w, i, updated: false, mistakes: cur.mistakes }]);
    else setHist([...hist, { w: [cur.w[0] + LR * p.label * p.x, cur.w[1] + LR * p.label * p.y, cur.w[2] + LR * p.label], i, updated: true, mistakes: cur.mistakes + 1 }]);
  };
  const run = () => {
    let h = hist;
    for (let k = 0; k < PTS.length; k++) {
      const c = h[h.length - 1];
      const i = (c.i + 1) % PTS.length;
      const p = PTS[i];
      const pred = score(c.w, p) >= 0 ? 1 : -1;
      h = [...h, pred === p.label ? { w: c.w, i, updated: false, mistakes: c.mistakes } : { w: [c.w[0] + LR * p.label * p.x, c.w[1] + LR * p.label * p.y, c.w[2] + LR * p.label], i, updated: true, mistakes: c.mistakes + 1 }];
    }
    setHist(h);
  };
  const visited = cur.i >= 0 ? PTS[cur.i] : null;
  return (
    <ExplainFigure title="Learning by fixing one mistake at a time" tryThis="Press Next point repeatedly. Only the wrong ones move the line. Then run whole passes until nothing is wrong.">
      <Split ratio="1.2fr_1fr">
        <DataPlot
          extent={[-1.3, 1.3, -1.1, 1.1]}
          aspect={0.85}
          label="Points of two classes and the perceptron's line; the visited point is ringed"
          render={(s) => (
            <>
              {prev && cur.updated && <LineAndShade s={s} w={prev.w} dashed />}
              <LineAndShade s={s} w={cur.w} />
              {PTS.map((p, i) => {
                const wrong = Math.sign(score(cur.w, p) || -1) !== p.label;
                return (
                  <g key={i}>
                    <circle cx={s.sx(p.x)} cy={s.sy(p.y)} r={5} fill={p.label === 1 ? "var(--fwd)" : "var(--bwd)"} stroke="var(--paper-raised)" strokeWidth={1.25} />
                    {wrong && <text x={s.sx(p.x) + 7} y={s.sy(p.y) - 6} fontSize={11} fill="var(--ink)">✗</text>}
                  </g>
                );
              })}
              {visited && <circle cx={s.sx(visited.x)} cy={s.sy(visited.y)} r={10} fill="none" stroke="var(--ink)" strokeWidth={2} />}
            </>
          )}
        />
        <Side>
          <div className="flex flex-wrap gap-2">
            <button type="button" className="btn btn-primary" onClick={next}>
              Next point
            </button>
            <button type="button" className="btn" onClick={run}>
              One full pass
            </button>
            <button type="button" className="btn" onClick={() => setHist([{ w: W0, i: -1, updated: false, mistakes: 0 }])} disabled={hist.length < 2}>
              Start over
            </button>
          </div>
          <Readout items={[{ label: "Currently wrong (✗)", value: String(wrongNow) }, { label: "Corrections so far", value: String(cur.mistakes) }]} />
          <Story minLines={6}>
            {!visited
              ? "The line starts in a random place. The perceptron will look at one point at a time."
              : cur.updated
                ? "This point was on the wrong side, so the weights moved toward it: add the point’s inputs (times the learning rate) if it should be blue, subtract them if orange. The dashed line is where the line was."
                : wrongNow === 0
                  ? "Every point is on its correct side. A full pass with no mistakes means training is finished."
                  : "This point was already on the right side, so nothing changes. The perceptron only learns from mistakes."}
          </Story>
        </Side>
      </Split>
    </ExplainFigure>
  );
}

/* ------------------------------------------------------------------ 3 */

type Gate = "AND" | "OR" | "XOR";
const CORNERS = [
  [0, 0],
  [0, 1],
  [1, 0],
  [1, 1],
] as const;
const TRUTH: Record<Gate, (a: number, b: number) => number> = {
  AND: (a, b) => a & b,
  OR: (a, b) => a | b,
  XOR: (a, b) => a ^ b,
};

/** Hand-set two weights and a bias; AND and OR are easy, XOR is impossible. */
export function XorWall() {
  const [gate, setGate] = useState<Gate>("XOR");
  const [w1, setW1] = useState(1);
  const [w2, setW2] = useState(1);
  const [b, setB] = useState(-0.5);
  const out = (a: number, c: number) => (w1 * a + w2 * c + b >= 0 ? 1 : 0);
  const right = CORNERS.filter(([a, c]) => out(a, c) === TRUTH[gate](a, c)).length;
  return (
    <ExplainFigure title="The problem that stalled the field" tryThis="Get 4 of 4 for AND and for OR. Then try XOR (one or the other, but not both). What is the best you can do?">
      <div className="mb-3">
        <Choice label="Rule to learn" options={["AND", "OR", "XOR"] as const} value={gate} onChange={setGate} />
      </div>
      <Split ratio="1fr_1fr">
        <DataPlot
          extent={[-0.5, 1.5, -0.5, 1.5]}
          aspect={0.85}
          axes={false}
          label="Four corners coloured by the rule, and the neuron's straight dividing line"
          render={(s) => {
            const shadeAt = (x: number, y: number) => (w1 * x + w2 * y + b >= 0 ? 1 : 0);
            const cells = [];
            for (let i = 0; i < 20; i++)
              for (let j = 0; j < 17; j++) {
                const x = -0.5 + (i + 0.5) * 0.1;
                const y = -0.5 + (j + 0.5) * (2 / 17);
                cells.push(<rect key={`${i}-${j}`} x={s.sx(x - 0.05)} y={s.sy(y + 1 / 17)} width={s.sx(0.1) - s.sx(0)} height={s.sy(0) - s.sy(2 / 17)} fill={shadeAt(x, y) ? "var(--fwd-wash)" : "var(--bwd-wash)"} />);
              }
            return (
              <>
                {cells}
                <LineAndShade s={s} w={[w1, w2, b]} />
                {CORNERS.map(([a, c]) => {
                  const t = TRUTH[gate](a, c);
                  const ok = out(a, c) === t;
                  return (
                    <g key={`${a}${c}`}>
                      <circle cx={s.sx(a)} cy={s.sy(c)} r={11} fill={t ? "var(--fwd)" : "var(--bwd)"} stroke="var(--paper-raised)" strokeWidth={2} />
                      <text x={s.sx(a) + 15} y={s.sy(c) + 4} fontSize={13} fill="var(--ink)">{ok ? "✓" : "✗"}</text>
                      <text x={s.sx(a)} y={s.sy(c) + 28} fontSize={11} textAnchor="middle" fill="var(--ink-faint)">({a},{c})</text>
                    </g>
                  );
                })}
              </>
            );
          }}
        />
        <Side>
          <Range label="Weight on input 1:" value={w1} min={-2} max={2} step={0.1} onChange={setW1} format={(v) => v.toFixed(1)} />
          <Range label="Weight on input 2:" value={w2} min={-2} max={2} step={0.1} onChange={setW2} format={(v) => v.toFixed(1)} />
          <Range label="Bias:" value={b} min={-2.5} max={2.5} step={0.1} onChange={setB} format={(v) => v.toFixed(1)} />
          <Readout items={[{ label: "Corners right", value: `${right} of 4` }]} />
          <Story>
            {gate === "XOR"
              ? "XOR needs the two blue corners on one side and the two orange corners on the other, but they sit diagonally. One straight line can get at most 3 of 4. A single perceptron simply can’t represent XOR."
              : `${gate} can be done: one straight line puts the blue corner${gate === "AND" ? "" : "s"} on one side and the orange on the other.`}
          </Story>
        </Side>
      </Split>
    </ExplainFigure>
  );
}
