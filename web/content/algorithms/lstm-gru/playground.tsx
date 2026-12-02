"use client";

import { useMemo, useState } from "react";
import { Note, PlaygroundFrame, PlaygroundLayout, Slider, Stat, Stats } from "@/components/viz/Controls";
import { SeriesChart } from "@/components/viz/SeriesChart";
import { runGru, runLstm, runScalarRnn } from "@/lib/ml/recurrent";
import { usePalette } from "@/lib/viz/palette";

const READ_AT = 35;

export default function Playground() {
  const [forgetBias, setForgetBias] = useState(4);
  const [rnnW, setRnnW] = useState(0.9);
  const [value, setValue] = useState(0.8);
  const palette = usePalette();
  const lstm = useMemo(() => runLstm({ forgetBias, value }), [forgetBias, value]);
  const gru = useMemo(() => runGru({ keepBias: forgetBias, value }), [forgetBias, value]);
  const rnn = useMemo(() => runScalarRnn({ w: rnnW, value }), [rnnW, value]);
  const pts = (ys: number[]) => ys.map((y, t) => ({ x: t, y }));
  const kept = (ys: number[]) => (ys[4] === 0 ? 0 : ys[READ_AT] / ys[4]);

  return (
    <PlaygroundFrame>
      <PlaygroundLayout
        settings={
          <>
            <Slider label="Forget / keep bias" value={forgetBias} min={-2} max={8} step={0.5} onChange={setForgetBias} format={(v) => v.toFixed(1)} />
            <Slider label="Vanilla RNN weight" value={rnnW} min={0} max={1.2} step={0.05} onChange={setRnnW} format={(v) => v.toFixed(2)} />
            <Slider label="Stored value" value={value} min={-1} max={1} step={0.1} onChange={setValue} format={(v) => v.toFixed(1)} />
            <p className="col-span-2 text-xs leading-snug text-ink-faint lg:col-span-1">Write at step 3, read at step {READ_AT}. Forget gate = σ(bias) on every step except the write.</p>
          </>
        }
        main={
          <>
            <h3 className="rail-heading">LSTM gates and cell state</h3>
            <SeriesChart
              series={[
                { label: "forget gate", data: pts(lstm.forget), color: palette.categorical[2] },
                { label: "input gate", data: pts(lstm.input), color: palette.categorical[3] },
                { label: "output gate", data: pts(lstm.output), color: palette.categorical[4], dash: "4 3" },
                { label: "cell state c", data: pts(lstm.cell), color: "var(--ink)" },
              ]}
              yRange={[-1, 1.05]}
              markerX={READ_AT}
              height={170}
              xLabel="time step"
              label="LSTM gate values and cell state over time"
            />
            <Note>The input gate opens only at the write; after that a forget gate near 1 keeps the cell almost unchanged. Lower the bias and the cell leaks a fraction every step.</Note>
          </>
        }
        side={
          <>
            <h3 className="rail-heading">What each model still holds</h3>
            <SeriesChart
              series={[
                { label: "LSTM cell", data: pts(lstm.cell), color: palette.categorical[2] },
                { label: "GRU state", data: pts(gru.hidden), color: palette.categorical[3], dash: "6 3" },
                { label: "Vanilla RNN", data: pts(rnn), color: palette.categorical[5] },
              ]}
              yRange={[-1, 1]}
              markerX={READ_AT}
              height={150}
              xLabel="time step"
              label="Stored value over time for LSTM, GRU and RNN"
            />
            <Stats>
              <Stat label="LSTM keeps" value={`${(kept(lstm.cell) * 100).toFixed(0)}%`} />
              <Stat label="GRU keeps" value={`${(kept(gru.hidden) * 100).toFixed(0)}%`} />
              <Stat label="RNN keeps" value={`${(kept(rnn) * 100).toFixed(0)}%`} />
            </Stats>
            <Note>Share of the value written at step 3 that’s still there at step {READ_AT}. The vanilla RNN either forgets (weight &lt; 1) or drifts to a fixed point (weight ≥ 1) that no longer reflects the value.</Note>
          </>
        }
      />
    </PlaygroundFrame>
  );
}
