"use client";

/**
 * Mini-interactives for explain.mdx: squeezing 2-D points through one number
 * (straight vs curved code), and a trained autoencoder vs VAE showing where
 * the codes land and what each code decodes to.
 */
import { useMemo, useState } from "react";
import { ExplainFigure } from "@/components/explain/ExplainFigure";
import { Choice, DataPlot, Range, Readout, Side, Split, Story } from "@/components/explain/widgets";
import { createRng } from "@/lib/engine/random";
import { DEFAULTS, type State, algo, decode, encode } from "./algo";

/* ------------------------------------------------------------------ 1 */

const RING = (() => {
  const rng = createRng(4);
  return Array.from({ length: 40 }, () => {
    const a = rng.next() * 2 * Math.PI;
    const r = 1 + rng.normal() * 0.05;
    return { x: r * Math.cos(a), y: r * Math.sin(a) };
  });
})();

/** Describe each point with one number, then rebuild it. */
export function OneNumberPerPoint() {
  const [code, setCode] = useState<"line" | "angle">("line");
  const [z, setZ] = useState(0.5);
  const enc = (p: { x: number; y: number }) => (code === "line" ? p.x : Math.atan2(p.y, p.x));
  const dec = (v: number) => (code === "line" ? { x: v, y: 0 } : { x: Math.cos(v), y: Math.sin(v) });
  const rebuilt = RING.map((p) => dec(enc(p)));
  const err = RING.reduce((s, p, i) => s + (p.x - rebuilt[i].x) ** 2 + (p.y - rebuilt[i].y) ** 2, 0) / RING.length;
  const zRange = code === "line" ? [-1.1, 1.1] : [-Math.PI, Math.PI];
  const zz = Math.max(zRange[0], Math.min(zRange[1], code === "line" ? z : z * Math.PI));
  const out = dec(zz);
  return (
    <ExplainFigure title="Describe each point with a single number" tryThis="Compare the two codes. Then slide the code and watch where the decoder puts the point.">
      <div className="mb-3">
        <Choice label="Code" options={["line", "angle"] as const} value={code} onChange={setCode} format={(c) => (c === "line" ? "Position along a straight line" : "Angle around the ring")} />
      </div>
      <Split ratio="1.2fr_1fr">
        <DataPlot
          extent={[-1.5, 1.5, -1.3, 1.3]}
          aspect={0.86}
          axes={false}
          label="Points on a ring, their reconstructions from one number, and lines joining each pair"
          render={(s) => (
            <>
              {RING.map((p, i) => (
                <line key={`l${i}`} x1={s.sx(p.x)} y1={s.sy(p.y)} x2={s.sx(rebuilt[i].x)} y2={s.sy(rebuilt[i].y)} stroke="var(--bwd)" strokeOpacity={0.6} />
              ))}
              {RING.map((p, i) => (
                <circle key={i} cx={s.sx(p.x)} cy={s.sy(p.y)} r={4} fill="var(--ink)" />
              ))}
              {rebuilt.map((p, i) => (
                <circle key={`r${i}`} cx={s.sx(p.x)} cy={s.sy(p.y)} r={3} fill="none" stroke="var(--ink-soft)" />
              ))}
              <circle cx={s.sx(out.x)} cy={s.sy(out.y)} r={8} fill="none" stroke="var(--ink)" strokeWidth={2.5} />
            </>
          )}
        />
        <Side>
          <Range label="Decode this code:" value={z} min={-1} max={1} step={0.02} onChange={setZ} format={() => (code === "line" ? zz.toFixed(2) : `${((zz * 180) / Math.PI).toFixed(0)}°`)} />
          <Readout items={[{ label: "Average rebuild error", value: (err * 100).toFixed(1) }]} />
          <Story minLines={7}>
            {code === "line"
              ? "A straight code (what PCA would choose) keeps only how far left or right each point is. Points at the top and bottom of the ring get flattened onto the middle line: the orange lines show how far off they end up."
              : "The angle is a curved code: one number, yet it pins down every point on the ring almost exactly. An autoencoder’s neural networks can learn curved codes like this; that’s their advantage over PCA."}
          </Story>
        </Side>
      </Split>
    </ExplainFigure>
  );
}

/* ------------------------------------------------------------------ 2 */

const TRAINED = new Map<string, State>();
function trained(mode: "ae" | "vae"): State {
  const hit = TRAINED.get(mode);
  if (hit) return hit;
  let s = algo.init({ ...DEFAULTS, shape: "spiral", mode, beta: 0.05 });
  for (let i = 0; i < 800; i++) s = algo.step(s);
  TRAINED.set(mode, s);
  return s;
}

const Z_MIN = -4.5;
const Z_MAX = 3;

/** Where the codes land, and what every code decodes to, for an autoencoder and a VAE. */
export function CodeSpace() {
  const [started, setStarted] = useState(false);
  if (!started)
    return (
      <ExplainFigure title="Autoencoder vs VAE: what does the code space look like?">
        <div className="flex flex-col items-start gap-3">
          <p className="text-sm text-ink-soft">Train a plain autoencoder and a VAE on points along a spiral, each squeezing every point into one number.</p>
          <button type="button" className="btn btn-primary" onClick={() => setStarted(true)}>
            Train both
          </button>
        </div>
      </ExplainFigure>
    );
  return <CodeSpaceTrained />;
}

function CodeSpaceTrained() {
  const [mode, setMode] = useState<"ae" | "vae">("ae");
  const [z, setZ] = useState(0);
  const s = useMemo(() => trained(mode), [mode]);
  const codes = useMemo(() => s.data.map((p) => encode(s.enc, p)[0]).sort((a, b) => a - b), [s]);
  let gap = 0;
  let gapAt = 0;
  for (let i = 1; i < codes.length; i++)
    if (codes[i] - codes[i - 1] > gap) {
      gap = codes[i] - codes[i - 1];
      gapAt = (codes[i] + codes[i - 1]) / 2;
    }
  const mean = codes.reduce((a, b) => a + b, 0) / codes.length;
  const sd = Math.sqrt(codes.reduce((a, b) => a + (b - mean) ** 2, 0) / codes.length);
  const curve = Array.from({ length: 121 }, (_, i) => {
    const zz = Z_MIN + ((Z_MAX - Z_MIN) * i) / 120;
    const [x, y] = decode(s.dec, zz);
    return { zz, x, y, inside: zz >= codes[0] && zz <= codes[codes.length - 1] };
  });
  const [ox, oy] = decode(s.dec, z);
  const bell = (v: number) => Math.exp(-0.5 * v * v);
  return (
    <ExplainFigure title="Autoencoder vs VAE: what does the code space look like?" tryThis="For each model, slide the code from end to end and watch the decoded point. Where do the codes of real points sit on the number line?">
      <div className="mb-3">
        <Choice label="Model" options={["ae", "vae"] as const} value={mode} onChange={setMode} format={(m) => (m === "ae" ? "Plain autoencoder" : "VAE")} />
      </div>
      <Split ratio="1.2fr_1fr">
        <div className="flex min-w-0 flex-col gap-2">
          <DataPlot
            extent={[-1.3, 1.3, -1.2, 1.2]}
            aspect={0.8}
            axes={false}
            label="Training points and the path traced by decoding every code from low to high"
            render={(sc) => (
              <>
                {s.data.map((p, i) => (
                  <circle key={i} cx={sc.sx(p.x)} cy={sc.sy(p.y)} r={2.6} fill="var(--ink-faint)" fillOpacity={0.6} />
                ))}
                <path d={curve.map((c, i) => `${i === 0 ? "M" : "L"}${sc.sx(Math.max(-1.3, Math.min(1.3, c.x))).toFixed(1)},${sc.sy(Math.max(-1.2, Math.min(1.2, c.y))).toFixed(1)}`).join("")} fill="none" stroke="var(--ink)" strokeWidth={2} />
                <circle cx={sc.sx(ox)} cy={sc.sy(oy)} r={7} fill="var(--ink)" />
              </>
            )}
          />
          <DataPlot
            extent={[Z_MIN, Z_MAX, 0, 1.15]}
            aspect={0.16}
            axes={false}
            label="The number line of codes: ticks where real points landed, and a standard bell curve"
            render={(sc) => (
              <>
                {mode === "vae" && <path d={Array.from({ length: 101 }, (_, i) => { const v = Z_MIN + ((Z_MAX - Z_MIN) * i) / 100; return `${i === 0 ? "M" : "L"}${sc.sx(v).toFixed(1)},${sc.sy(bell(v)).toFixed(1)}`; }).join("")} fill="none" stroke="var(--ink-faint)" strokeDasharray="4 3" />}
                <line x1={sc.sx(0)} x2={sc.sx(0)} y1={0} y2={sc.H} stroke="var(--rule)" />
                {codes.map((c, i) => (
                  <line key={i} x1={sc.sx(c)} x2={sc.sx(c)} y1={sc.sy(0)} y2={sc.sy(0.45)} stroke="var(--ink)" strokeOpacity={0.5} />
                ))}
                <rect x={sc.sx(gapAt - gap / 2)} y={sc.sy(0.55)} width={sc.sx(gap) - sc.sx(0)} height={sc.sy(0) - sc.sy(0.55)} fill="var(--rule)" fillOpacity={0.6} />
                <circle cx={sc.sx(z)} cy={sc.sy(0.22)} r={5} fill="var(--ink)" />
              </>
            )}
          />
          <p className="text-xs text-ink-faint">Number line of codes ({Z_MIN} to {Z_MAX}): a tick per training point{mode === "vae" ? ", dashed: the standard bell curve the VAE is pushed toward" : ""}. Grey box: the widest gap.</p>
        </div>
        <Side>
          <Range label="Code to decode:" value={z} min={Z_MIN} max={Z_MAX} step={0.05} onChange={setZ} format={(v) => v.toFixed(2)} />
          <Readout
            items={[
              { label: "Codes span", value: `${codes[0].toFixed(1)} to ${codes[codes.length - 1].toFixed(1)}` },
              { label: "Centre / spread", value: `${mean.toFixed(2)} / ${sd.toFixed(2)}` },
              { label: "Widest gap", value: gap.toFixed(2) },
              { label: "Rebuild error", value: (s.recon * 100).toFixed(1) },
            ]}
          />
          <Story minLines={7}>
            {mode === "ae"
              ? "The plain autoencoder rebuilds points very accurately, but puts the codes wherever it likes: off-centre, with gaps. If you wanted to invent a new point, which numbers should you try? Outside the ticks, the decoder was never trained and its output drifts off."
              : "The VAE is penalised unless its codes look like a standard bell curve: centred on 0, spread about 1. Rebuilding is a little blurrier, but now you know where to sample: draw a number from the bell curve and decode it. That’s what makes it a generator."}
          </Story>
        </Side>
      </Split>
    </ExplainFigure>
  );
}

