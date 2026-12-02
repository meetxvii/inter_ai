# Decision Tree: design brief

Proposed by Claude on 2026-11-20 while working through the "complete all ML algorithms" goal, without the usual Q&A round. **Awaiting the user's review**; adjust freely.

- **Playground**: a CART tree grows on a shared 2-D dataset, one split per step (breadth-first). The plane shows each leaf's class-1 share, with every split drawn as an ink line and the newest one highlighted. Beside it, the tree diagram grows in step: each node shows its rule, each leaf its size and class share.
- **Step granularity**: one split, or one "this node stays a leaf" decision.
- **Controls**: dataset and noise, max depth (1–10), minimum samples per leaf, criterion (Gini or entropy).
- **Explainer video**: one ~30 s scene. Axis-aligned cuts carve the plane while the matching tree grows beside it.
- **Math depth**: words first; impurity formulas in the cheat sheet.
- **Interview focus**: how a split is chosen, Gini vs entropy, overfitting and pruning, why trees don't need scaling, greedy vs optimal, categorical features, instability, feature importance.

## Explained simply (2026-12-01)

Plain-language layer (`explain.mdx` + `explain.tsx`), built in the k-means format the user approved on 2026-12-01.

- **Figures**: FirstQuestion (Choose the first question) · GrowTheTree (Growing the tree, one question at a time) · HowDeep (How many questions is too many?).
- **Real-world examples**: Explaining a decision, Medical triage, Customer service and troubleshooting, Finding the segments that matter.

## Loss functions & metrics (added 2026-12-01, awaiting the user's review)

`losses.ts` lists the losses/criteria and evaluation metrics with formula, pros and cons; `losslab.tsx` runs this algorithm under each one and scores every result on every metric. Built under a `/goal` without the pairing Q&A. The lab's "Try this" claim was checked against its actual numbers.
