import type { ComponentType } from "react";
import { InlineMd } from "@/components/InlineMd";
import type { LossEntry, LossGuide as LossGuideData } from "@/lib/content/types";

const KIND_LABEL = {
  objective: "Optimised during training",
  metric: "Used to evaluate and choose",
} as const;

function Entry({ e }: { e: LossEntry }) {
  return (
    <li className="loss-card instrument" id={`loss-${e.id}`}>
      <div className="flex flex-wrap items-baseline justify-between gap-x-3 gap-y-1">
        <h4 className="text-base font-bold">{e.name}</h4>
        {e.standard && <span className="loss-tag">standard choice</span>}
      </div>
      <div className="loss-formula">
        <InlineMd text={e.formula} />
      </div>
      <p className="text-[0.9375rem] leading-relaxed text-ink-soft">
        <InlineMd text={e.what} />
      </p>
      <div className="mt-3 grid gap-x-5 gap-y-3 sm:grid-cols-2">
        <div>
          <h5 className="loss-subhead">Pros</h5>
          <ul className="loss-list loss-pros">
            {e.pros.map((p) => (
              <li key={p}>
                <InlineMd text={p} />
              </li>
            ))}
          </ul>
        </div>
        <div>
          <h5 className="loss-subhead">Cons</h5>
          <ul className="loss-list loss-cons">
            {e.cons.map((c) => (
              <li key={c}>
                <InlineMd text={c} />
              </li>
            ))}
          </ul>
        </div>
      </div>
      {e.useWhen && (
        <p className="mt-3 border-t border-rule pt-2.5 text-sm leading-snug text-ink-soft">
          <span className="font-semibold text-ink">Use when: </span>
          <InlineMd text={e.useWhen} />
        </p>
      )}
    </li>
  );
}

/**
 * "Loss functions & metrics" section: intro, the module's interactive comparison lab
 * (losslab.tsx), then every loss/criterion/metric as a card with formula, pros and cons.
 */
export function LossGuide({ guide, Lab }: { guide: LossGuideData; Lab: ComponentType | null }) {
  return (
    <section aria-labelledby="losses-title" className="mt-20" data-tutor-section="Loss functions & metrics">
      <h2 id="losses-title" className="section-title">
        Loss functions &amp; metrics
      </h2>
      <p className="mt-3 max-w-[68ch] text-ink-soft">
        <InlineMd text={guide.intro} />
      </p>

      {Lab && (
        <div className="mt-6" data-tutor-region="Loss & metrics lab">
          <Lab />
          {guide.tryThis && (
            <p className="mt-3 text-sm leading-snug text-ink-soft">
              <span className="font-semibold text-ink">Try this: </span>
              <InlineMd text={guide.tryThis} />
            </p>
          )}
        </div>
      )}

      {guide.groups.map((g) => (
        <div key={g.title} className="mt-10">
          <div className="flex flex-wrap items-baseline gap-x-3 gap-y-1">
            <h3 className="text-lg font-bold">{g.title}</h3>
            <span className="text-sm text-ink-faint">{KIND_LABEL[g.kind]}</span>
          </div>
          {g.blurb && (
            <p className="mt-1 max-w-[68ch] text-[0.9375rem] text-ink-soft">
              <InlineMd text={g.blurb} />
            </p>
          )}
          <ul className="mt-4 grid gap-4 lg:grid-cols-2">
            {g.entries.map((e) => (
              <Entry key={e.id} e={e} />
            ))}
          </ul>
        </div>
      ))}
    </section>
  );
}
