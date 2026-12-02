"use client";

import { useMemo, useState } from "react";
import { Note, PlaygroundFrame, Select } from "@/components/viz/Controls";
import { Heatmap } from "@/components/viz/Heatmap";
import { PlayerControls } from "@/components/viz/PlayerControls";
import { useStepper } from "@/lib/engine/useStepper";
import { IMAGES, KERNELS, type Image, algo, conv2d, convAt, maxPool, outSize, relu } from "./algo";

const fmt = (v: number) => (Math.abs(v) < 1e-9 ? "0" : Number.isInteger(v) ? String(v) : v.toFixed(2));

export default function Playground() {
  const [imageKey, setImageKey] = useState("square");
  const [image, setImage] = useState<Image>(() => IMAGES.square.make());
  const [kernelKey, setKernelKey] = useState("sobelX");
  const [kernel, setKernel] = useState<number[][]>(KERNELS.sobelX.k);
  const [stride, setStride] = useState(1);
  const [pad, setPad] = useState(1);
  const params = useMemo(() => ({ image, kernel, stride, pad }), [image, kernel, stride, pad]);
  const run = useStepper(algo, params, { initialSpeed: 15 });
  const s = run.state;
  const m = outSize(image.length, 3, stride, pad);
  const full = useMemo(() => conv2d(image, kernel, stride, pad), [image, kernel, stride, pad]);
  const shown = full.map((row, i) => row.map((v, j) => (i * m + j < s.pos ? v : 0)));
  const cur = Math.max(0, s.pos - 1);
  const ci = Math.floor(cur / m);
  const cj = cur % m;
  const calc = convAt(image, kernel, ci, cj, stride, pad);
  const windowCells: [number, number][] = [];
  for (let u = 0; u < 3; u++) for (let v = 0; v < 3; v++) {
    const r = ci * stride + u - pad;
    const c = cj * stride + v - pad;
    if (r >= 0 && r < image.length && c >= 0 && c < image.length) windowCells.push([r, c]);
  }
  const done = s.pos >= s.total;

  return (
    <PlaygroundFrame>
      <div className="mb-5 grid grid-cols-2 gap-4 sm:grid-cols-4">
        <Select label="Image" value={imageKey} options={Object.keys(IMAGES)} onChange={(k) => { setImageKey(k); setImage(IMAGES[k].make()); }} format={(k) => IMAGES[k].name} />
        <Select label="Kernel" value={kernelKey} options={Object.keys(KERNELS)} onChange={(k) => { setKernelKey(k); setKernel(KERNELS[k].k); }} format={(k) => KERNELS[k].name} />
        <Select label="Stride" value={stride} options={[1, 2]} onChange={setStride} />
        <Select label="Padding" value={pad} options={[0, 1]} onChange={setPad} format={(p) => (p === 0 ? "Valid (none)" : "Same (1 px of zeros)")} />
      </div>
      <div className="grid grid-cols-[minmax(0,1fr)] gap-6 md:grid-cols-[minmax(0,1.2fr)_minmax(0,1fr)_minmax(0,1.2fr)]">
        <section aria-label="Input image">
          <h3 className="rail-heading">Input {image.length}×{image.length} (click to paint)</h3>
          <Heatmap values={image} mode="sequential" scale={1} cellSize={20} highlight={s.pos > 0 && !done ? windowCells : []} onCellClick={(r, c) => setImage((img) => img.map((row, i) => row.map((v, j) => (i === r && j === c ? (v > 0.5 ? 0 : 1) : v))))} label="Input image" />
        </section>
        <section aria-label="Kernel">
          <h3 className="rail-heading">Kernel (editable)</h3>
          <div className="grid grid-cols-3 gap-1">
            {kernel.map((row, u) => row.map((w, v) => (
              <input key={`${u}${v}`} className="input w-full text-center" type="number" step="0.5" value={Number(w.toFixed(3))} aria-label={`Kernel weight row ${u + 1} column ${v + 1}`}
                onChange={(e) => setKernel((k) => k.map((r, i) => r.map((x, j) => (i === u && j === v ? Number(e.target.value) || 0 : x))))} />
            )))}
          </div>
          <div className="mt-4 text-sm text-ink-soft" aria-live="polite">
            {s.pos > 0 && !done ? (
              <>
                <p className="font-semibold text-ink">Output cell ({ci + 1}, {cj + 1})</p>
                <p className="mt-1 break-words font-mono text-xs leading-relaxed">
                  {calc.terms.filter((t) => t.x !== 0 && t.w !== 0).map((t) => `${fmt(t.w)}×${fmt(t.x)}`).join(" + ") || "every product is 0"} = <span className="font-semibold text-ink">{fmt(calc.value)}</span>
                </p>
              </>
            ) : done ? "Done: every output cell computed." : "Press Play to slide the kernel across the image."}
          </div>
        </section>
        <section aria-label="Feature maps">
          <h3 className="rail-heading">Feature map {m}×{m}</h3>
          <Heatmap values={shown} cellSize={20} highlight={s.pos > 0 && !done ? [[ci, cj]] : []} label="Convolution output (blue positive, orange negative)" />
          {done && (
            <div className="mt-4 grid grid-cols-2 gap-3">
              <div><p className="mb-1 text-xs text-ink-faint">After ReLU</p><Heatmap values={relu(full)} mode="sequential" cellSize={10} label="Feature map after ReLU" /></div>
              <div><p className="mb-1 text-xs text-ink-faint">2×2 max-pool</p><Heatmap values={maxPool(relu(full))} mode="sequential" cellSize={20} label="After 2×2 max pooling" /></div>
            </div>
          )}
        </section>
      </div>
      <div className="mt-6"><PlayerControls run={run} stepLabel="Position" /></div>
      <div className="mt-3"><Note>Blue output cells are positive responses, orange negative. The outlined 3×3 window on the input is the patch being multiplied by the kernel.</Note></div>
    </PlaygroundFrame>
  );
}
