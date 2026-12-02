# Optimizers: design brief

Proposed by Claude on 2026-11-23 under the "complete all ML algorithms" goal. **Awaiting the user's review.**

- **Playground**: five optimizers (SGD, Momentum, Nesterov, RMSProp, Adam) start from the same point on one 2-D loss surface and race: paths drawn over the contour map, loss curves side by side. Optimizers are categories, so they use the categorical palette.
- **Step granularity**: one update for every optimizer (up to 300).
- **Controls**: surface (ravine, Rosenbrock valley, saddle, round bowl), learning rate, gradient noise (stands in for mini-batch noise), which optimizers to show.
- **Video**: one scene. On a narrow ravine SGD zig-zags while momentum builds speed along the valley floor.
- **Interview focus**: momentum, Nesterov, adaptive per-parameter rates, Adam's bias correction, AdamW vs L2, schedules and warm-up, SGD vs Adam generalisation.

## Explained simply (2026-12-01)

Plain-language layer (`explain.mdx` + `explain.tsx`), built in the k-means format the user approved on 2026-12-01.

- **Figures**: ZigZag (Walking downhill in a narrow valley) · Race (Three ways to walk downhill).
- **Real-world examples**: Hiking analogies, made concrete, Training large language models, Online learning and recommendations.

## Loss functions & metrics (added 2026-12-01, awaiting the user's review)

`losses.ts` lists the losses/criteria and evaluation metrics with formula, pros and cons; `losslab.tsx` runs this algorithm under each one and scores every result on every metric. Built under a `/goal` without the pairing Q&A. The lab's "Try this" claim was checked against its actual numbers.
