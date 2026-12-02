# Regularization & Dropout: design brief

Proposed by Claude on 2026-11-23 under the "complete all ML algorithms" goal. **Awaiting the user's review.**

- **Playground**: a 2-32-32-1 network trained with Adam on only 40 noisy points, so it overfits fast. Toggle L2 weight decay, dropout and early stopping and compare the boundary and the train/test loss curves. Early stopping marks and freezes the best test step.
- **Step granularity**: one full-batch Adam update (up to 1500).
- **Controls**: dataset, noise, L2 strength, dropout rate, early stopping on/off.
- **Video**: one scene. A wiggly boundary that hugs every noisy point smooths out once regularised; train/test curves diverge, then don't.
- **Interview focus**: bias-variance, L1 vs L2, dropout as an ensemble and inverted-dropout scaling, early stopping as regularisation, data augmentation, double descent.

## Explained simply (2026-12-01)

Plain-language layer (`explain.mdx` + `explain.tsx`), built in the k-means format the user approved on 2026-12-01.

- **Figures**: Memorise (Ten practice questions, a hundred exam questions) · PenaltyOnSize (Keep the flexibility, charge for big weights) · RandomAbsences (Dropout: a different team every practice) · StopInTime (When to stop studying).
- **Real-world examples**: Image recognition, Medical models with little data, Large language models.

## Loss functions & metrics (added 2026-12-01, awaiting the user's review)

`losses.ts` lists the losses/criteria and evaluation metrics with formula, pros and cons; `losslab.tsx` runs this algorithm under each one and scores every result on every metric. Built under a `/goal` without the pairing Q&A. The lab's "Try this" claim was checked against its actual numbers.
