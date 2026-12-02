"use client";

import { useMemo, useState } from "react";
import { Note, PlaygroundFrame, PlaygroundLayout, Select, Slider, Stat, Stats } from "@/components/viz/Controls";
import { FunctionPlot } from "@/components/viz/FunctionPlot";
import { usePalette } from "@/lib/viz/palette";
import { CLASSIFICATION, REGRESSION, bestConstant, clsGrad, clsLoss, regGrad, regLoss, type ClsLoss, type RegLoss } from "./algo";

const BASE = [0.8, 1.0, 1.1, 0.9, 1.2, 1.0, 0.95];
const REG_KEYS = Object.keys(REGRESSION) as RegLoss[];
const CLS_KEYS = Object.keys(CLASSIFICATION) as ClsLoss[];

export default function Playground() {
  const [view, setView] = useState<"regression" | "classification">("regression");
  const [reg, setReg] = useState<RegLoss>("huber");
  const [cls, setCls] = useState<ClsLoss>("logistic");
  const [x, setX] = useState(1.5);
  const [outlier, setOutlier] = useState(4);
  const palette = usePalette();

  const regKeys = REG_KEYS;
  const clsKeys = CLS_KEYS;
  const data = useMemo(() => [...BASE, outlier], [outlier]);
  const estimates = useMemo(() => REG_KEYS.map((l) => ({ l, c: bestConstant(l, data) })), [data]);

  const isReg = view === "regression";
  const keys = isReg ? regKeys : clsKeys;
  const selected = isReg ? reg : cls;
  const lossOf = (k: string, v: number) => (isReg ? regLoss(k as RegLoss, v) : clsLoss(k as ClsLoss, v));
  const gradOf = (v: number) => (isReg ? regGrad(reg, v) : clsGrad(cls, v));
  const colorOf = (i: number, k: string) => (k === selected ? "var(--ink)" : palette.categorical[i % palette.categorical.length]);

  return (
    <PlaygroundFrame>
      <PlaygroundLayout
        settings={
          <>
            <Select label="View" value={view} options={["regression", "classification"] as const} onChange={setView} format={(v) => (v === "regression" ? "Regression (residual)" : "Classification (margin)")} />
            {isReg ? (
              <Select label="Highlight" value={reg} options={regKeys} onChange={setReg} format={(k) => REGRESSION[k]} />
            ) : (
              <Select label="Highlight" value={cls} options={clsKeys} onChange={setCls} format={(k) => CLASSIFICATION[k]} />
            )}
            <Slider label={isReg ? "Residual r =" : "Margin y·f(x) ="} value={x} min={-3} max={3} step={0.1} onChange={setX} format={(v) => v.toFixed(1)} />
            {isReg && <Slider label="Outlier at y =" value={outlier} min={1} max={12} step={0.5} onChange={setOutlier} format={(v) => v.toFixed(1)} />}
          </>
        }
        main={
          <>
            <FunctionPlot
              points={[{ x, y: lossOf(selected, x) }]}
              extent={[-3, 3, -1.5, 5]}
              curves={[
                ...keys.map((k, i) => ({ f: (v: number) => lossOf(k, v), color: colorOf(i, k), width: k === selected ? 3.5 : 1.75 })),
                { f: gradOf, color: "var(--ink)", width: 1.75, dash: "6 4" },
              ]}
              label={`${isReg ? "Regression" : "Classification"} losses; ${isReg ? REGRESSION[reg] : CLASSIFICATION[cls]} highlighted`}
            />
            <div className="mt-2 flex flex-wrap gap-x-4 gap-y-1 text-xs text-ink-soft">
              {keys.map((k, i) => (
                <span key={k} className="flex items-center gap-1.5">
                  <span className="inline-block h-[3px] w-4" style={{ background: colorOf(i, k) }} />
                  {isReg ? REGRESSION[k as RegLoss] : CLASSIFICATION[k as ClsLoss]}
                </span>
              ))}
              <span>dashed: gradient of the highlighted loss</span>
            </div>
          </>
        }
        side={
          <>
            <table className="w-full text-sm">
              <caption className="rail-heading text-left">At {isReg ? "residual" : "margin"} {x.toFixed(1)}</caption>
              <tbody>
                {keys.map((k) => (
                  <tr key={k} className={`border-t border-rule ${k === selected ? "font-semibold" : ""}`}>
                    <td className="py-1">{isReg ? REGRESSION[k as RegLoss] : CLASSIFICATION[k as ClsLoss]}</td>
                    <td className="text-right">{lossOf(k, x).toFixed(3)}</td>
                  </tr>
                ))}
              </tbody>
            </table>
            {isReg ? (
              <>
                <div>
                  <h3 className="rail-heading">Best single prediction for {data.length} points with an outlier</h3>
                  <Stats>
                    {estimates.slice(0, 3).map((e) => (
                      <Stat key={e.l} label={REGRESSION[e.l].split(" ")[0]} value={e.c.toFixed(2)} />
                    ))}
                  </Stats>
                </div>
                <Note>MSE lands on the mean and follows the outlier; MAE lands on the median and ignores it; Huber compromises.</Note>
              </>
            ) : (
              <Note>Margin below 0 means a wrong prediction. Past 1, hinge stops caring entirely; logistic keeps a small push; focal goes almost silent on easy examples.</Note>
            )}
          </>
        }
      />
    </PlaygroundFrame>
  );
}
