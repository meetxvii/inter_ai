"use client";

/**
 * Mini-interactives for explain.mdx: slide a 3×3 filter by hand, draw your own
 * picture and see what edge filters respond to, and why sharing one filter
 * across the image saves millions of weights. Signed responses: blue positive,
 * orange negative (the palette's sign convention); pixels are ink.
 */
import { useState } from "react";
import { ExplainFigure } from "@/components/explain/ExplainFigure";
import { Choice, Range, Readout, Side, Split, Story } from "@/components/explain/widgets";
import { IMAGES, KERNELS, type Image, N, conv2d, convAt, maxPool, relu } from "./algo";

/** A grid of cells. `signed`: blue for positive, orange for negative; otherwise ink intensity. */
function CellGrid({
  m,
  signed = false,
  max,
  highlight,
  onCell,
  label,
  showValues = false,
}: {
  m: number[][];
  signed?: boolean;
  max?: number;
  highlight?: { r: number; c: number; size: number };
  onCell?: (r: number, c: number, kind: "down" | "enter") => void;
  label: string;
  showValues?: boolean;
}) {
  const n = m.length;
  const cell = 20;
  const mx = max ?? Math.max(1e-9, ...m.flat().map(Math.abs));
  return (
    <svg viewBox={`0 0 ${n * cell} ${n * cell}`} className={`block h-auto w-full rounded-[3px] border border-rule ${onCell ? "cursor-pointer touch-none select-none" : ""}`} role="img" aria-label={label}>
      {m.map((row, r) =>
        row.map((v, c) => {
          const t = Math.min(1, Math.abs(v) / mx);
          const fill = signed ? (v >= 0 ? "var(--fwd)" : "var(--bwd)") : "var(--ink)";
          return (
            <g key={`${r}-${c}`}>
              <rect x={c * cell} y={r * cell} width={cell} height={cell} fill="var(--paper-raised)" />
              <rect
                x={c * cell}
                y={r * cell}
                width={cell}
                height={cell}
                fill={fill}
                fillOpacity={t.toFixed(2)}
                stroke="var(--rule)"
                strokeWidth={0.5}
                onPointerDown={onCell ? () => onCell(r, c, "down") : undefined}
                onPointerEnter={onCell ? (e) => e.buttons === 1 && onCell(r, c, "enter") : undefined}
              />
              {showValues && Math.abs(v) > 1e-9 && (
                <text x={c * cell + cell / 2} y={r * cell + cell / 2 + 3} fontSize={7} textAnchor="middle" fill={t > 0.55 ? "var(--paper)" : "var(--ink)"} pointerEvents="none">
                  {Number.isInteger(v) ? v : v.toFixed(1)}
                </text>
              )}
            </g>
          );
        }),
      )}
      {highlight && <rect x={highlight.c * cell} y={highlight.r * cell} width={highlight.size * cell} height={highlight.size * cell} fill="none" stroke="var(--ink)" strokeWidth={2.5} pointerEvents="none" />}
    </svg>
  );
}

/* ------------------------------------------------------------------ 1 */

const IMG_KEYS = ["seven", "square", "cross"] as const;
const K_KEYS = ["sobelX", "sobelY", "diag", "blur"] as const;

/** Move a 3×3 filter over the image and see the sum it produces at each spot. */
export function SlideTheStencil() {
  const [imgKey, setImgKey] = useState<(typeof IMG_KEYS)[number]>("seven");
  const [kKey, setKKey] = useState<(typeof K_KEYS)[number]>("sobelX");
  const [pos, setPos] = useState({ r: 2, c: 7 });
  const img = IMAGES[imgKey].make();
  const k = KERNELS[kKey].k;
  const out = conv2d(img, k, 1, 0);
  const here = convAt(img, k, pos.r, pos.c, 1, 0);
  const mOut = out.length;
  const outMax = Math.max(1e-9, ...out.flat().map(Math.abs));
  const step = () => setPos((p) => (p.c + 1 < mOut ? { r: p.r, c: p.c + 1 } : { r: (p.r + 1) % mOut, c: 0 }));
  return (
    <ExplainFigure title="Slide a 3×3 filter across a picture" tryThis="Click squares in the output to move the window. Where is the output strongly blue or orange? What is in the picture there?">
      <div className="mb-3 flex flex-wrap gap-3">
        <Choice label="Picture" options={IMG_KEYS} value={imgKey} onChange={setImgKey} format={(k) => IMAGES[k].name} />
        <Choice label="Filter" options={K_KEYS} value={kKey} onChange={setKKey} format={(k) => KERNELS[k].name.replace(/ \(.*\)/, "")} />
      </div>
      <div className="grid grid-cols-[minmax(0,1.2fr)_minmax(0,0.45fr)_minmax(0,1fr)] items-start gap-3">
        <div>
          <p className="mb-1 text-xs font-semibold">Picture ({N}×{N})</p>
          <CellGrid m={img} highlight={{ r: pos.r, c: pos.c, size: 3 }} label="Input picture with the filter window outlined" />
        </div>
        <div>
          <p className="mb-1 text-xs font-semibold">Filter</p>
          <CellGrid m={k} signed showValues label="The 3 by 3 filter weights" />
        </div>
        <div>
          <p className="mb-1 text-xs font-semibold">Output (feature map)</p>
          <CellGrid m={out} signed max={outMax} highlight={{ r: pos.r, c: pos.c, size: 1 }} onCell={(r, c) => setPos({ r, c })} label="Output feature map; click a cell to move the window" />
        </div>
      </div>
      <div className="mt-4 grid gap-4 sm:grid-cols-2">
        <Side>
          <p className="num text-sm text-ink-soft">
            {here.terms
              .filter((t) => t.x !== 0 && t.w !== 0)
              .map((t) => `${+t.x.toFixed(2)}×${+t.w.toFixed(2)}`)
              .join(" + ") || "every pixel under the window is 0 or meets a 0 weight"}{" "}
            = <b className="text-ink">{here.value.toFixed(2)}</b>
          </p>
          <button type="button" className="btn self-start" onClick={step}>
            Next position →
          </button>
        </Side>
        <Story minLines={4}>
          {kKey === "sobelX"
            ? "This filter compares the right column of the window with the left. Bright-on-the-right gives a big positive number (blue), bright-on-the-left a negative one (orange), flat areas give zero. It is a vertical-edge detector."
            : kKey === "sobelY"
              ? "This one compares the bottom row with the top row: a horizontal-edge detector."
              : kKey === "diag"
                ? "Positive weights on the diagonal, negative elsewhere: it lights up where a line runs top-left to bottom-right."
                : "All weights equal: each output is the average of the window. It blurs the picture."}
        </Story>
      </div>
    </ExplainFigure>
  );
}

/* ------------------------------------------------------------------ 2 */

const blank = (): Image => Array.from({ length: N }, () => new Array(N).fill(0));
const startDrawing = (): Image => IMAGES.seven.make();

/** Draw a picture; see three filters' responses, then ReLU and pooling. */
export function DrawAndDetect() {
  const [img, setImg] = useState<Image>(startDrawing);
  const [paint, setPaint] = useState(1);
  const edit = (r: number, c: number, kind: "down" | "enter") => {
    const value = kind === "down" ? (img[r][c] ? 0 : 1) : paint;
    if (kind === "down") setPaint(value);
    setImg(img.map((row, i) => row.map((v, j) => (i === r && j === c ? value : v))));
  };
  const maps = (["sobelX", "sobelY", "diag"] as const).map((k) => ({ k, m: conv2d(img, KERNELS[k].k, 1, 0) }));
  return (
    <ExplainFigure title="Draw something, see what each filter finds" tryThis="Clear the canvas and draw a single horizontal line, then a vertical one, then a diagonal. Which map lights up each time?">
      <Split ratio="1fr_1fr">
        <div>
          <p className="mb-1 text-xs font-semibold">Your picture (click or drag to draw)</p>
          <CellGrid m={img} max={1} onCell={edit} label="Drawable 12 by 12 canvas" />
          <div className="mt-2 flex gap-2">
            <button type="button" className="btn" onClick={() => setImg(blank())}>
              Clear
            </button>
            <button type="button" className="btn" onClick={() => setImg(startDrawing())}>
              Reset to a 7
            </button>
          </div>
        </div>
        <div className="grid grid-cols-2 gap-3">
          {maps.map(({ k, m }) => (
            <div key={k}>
              <p className="mb-1 text-xs font-semibold">{k === "sobelX" ? "Vertical edges" : k === "sobelY" ? "Horizontal edges" : "Diagonals"}</p>
              <CellGrid m={m} signed max={4} label={`Response of the ${KERNELS[k].name} filter`} />
            </div>
          ))}
          <div>
            <p className="mb-1 text-xs font-semibold">Diagonals → ReLU → 2×2 max pool</p>
            <CellGrid m={maxPool(relu(maps[2].m))} signed max={4} label="Diagonal responses after ReLU and max pooling" />
          </div>
        </div>
      </Split>
    </ExplainFigure>
  );
}

/* ------------------------------------------------------------------ 3 */

/** Parameter count of a dense layer vs a conv layer on an RGB photo. */
export function WeightsCount() {
  const [side, setSide] = useState(224);
  const neurons = 64;
  const dense = side * side * 3 * neurons;
  const conv = 3 * 3 * 3 * neurons;
  const fmt = (v: number) => (v >= 1e9 ? `${(v / 1e9).toFixed(1)} billion` : v >= 1e6 ? `${(v / 1e6).toFixed(1)} million` : v.toLocaleString("en-US"));
  return (
    <ExplainFigure title="Why share one small filter?" tryThis="Slide from a thumbnail to a phone photo.">
      <Split ratio="1fr_1fr">
        <Side>
          <Range label="Photo size:" value={side} min={28} max={2048} step={4} onChange={setSide} format={(v) => `${v} × ${v} pixels`} />
          <Readout
            items={[
              { label: `Fully connected: ${neurons} neurons, each wired to every pixel`, value: `${fmt(dense)} weights` },
              { label: `Convolution: ${neurons} filters of 3×3 over red, green, blue`, value: `${fmt(conv)} weights` },
            ]}
          />
        </Side>
        <Story minLines={7}>
          A fully connected layer gives every neuron its own weight for every pixel, so the count grows with the photo. A convolution reuses the same small filter at every position, so the count doesn’t depend on photo size at all. And because the same filter is used everywhere, a cat’s ear is detected whether it’s in the corner or the centre.
        </Story>
      </Split>
    </ExplainFigure>
  );
}
