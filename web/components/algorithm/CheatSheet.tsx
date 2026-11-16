import { InlineMd } from "@/components/InlineMd";
import type { CheatSheet as CheatSheetData } from "@/lib/content/types";

function Block({ title, items }: { title: string; items: string[] }) {
  if (items.length === 0) return null;
  return (
    <div className="rail-block">
      <h3 className="rail-heading">{title}</h3>
      <ul className="rail-list">
        {items.map((item) => (
          <li key={item}>
            <InlineMd text={item} />
          </li>
        ))}
      </ul>
    </div>
  );
}

/** Margin-rail reference card: what you'd want on one index card before an interview. */
export function CheatSheet({ data }: { data: CheatSheetData }) {
  return (
    <aside aria-labelledby="cheatsheet-title">
      <h2 id="cheatsheet-title" className="section-title mb-4">
        Cheat sheet
      </h2>
      <div className="rail-block">
        <h3 className="rail-heading">Cost</h3>
        <dl className="rail-list grid grid-cols-[auto_1fr] gap-x-3 gap-y-1">
          <dt className="text-ink-faint">Train</dt>
          <dd>
            <InlineMd text={data.time.train} />
          </dd>
          <dt className="text-ink-faint">Predict</dt>
          <dd>
            <InlineMd text={data.time.predict} />
          </dd>
          <dt className="text-ink-faint">Memory</dt>
          <dd>
            <InlineMd text={data.space} />
          </dd>
        </dl>
      </div>
      {data.equations && data.equations.length > 0 && (
        <div className="rail-block">
          <h3 className="rail-heading">Key equations</h3>
          <ul className="space-y-2 overflow-x-auto text-[0.95rem]">
            {data.equations.map((eq) => (
              <li key={eq}>
                <InlineMd text={eq} />
              </li>
            ))}
          </ul>
        </div>
      )}
      {data.hyperparams.length > 0 && (
        <div className="rail-block">
          <h3 className="rail-heading">Knobs</h3>
          <dl className="rail-list space-y-1.5">
            {data.hyperparams.map((h) => (
              <div key={h.name}>
                <dt className="font-semibold text-ink">
                  <InlineMd text={h.name} />
                </dt>
                <dd>
                  <InlineMd text={h.effect} />
                </dd>
              </div>
            ))}
          </dl>
        </div>
      )}
      <Block title="Assumes" items={data.assumptions} />
      <Block title="Breaks when" items={data.failureModes} />
      <Block title="Reach for it when" items={data.useWhen} />
      <Block title="Avoid when" items={data.avoidWhen} />
    </aside>
  );
}
