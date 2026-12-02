# Gradient Boosting: design brief

Proposed by Claude on 2026-11-20 while working through the "complete all ML algorithms" goal, without the usual Q&A round. **Awaiting the user's review**; adjust freely.

- **Playground**: 1-D regression (sine wave by default), chosen because "each tree fits what's left" is clearest in 1-D. The main plot shows the data, the ensemble's prediction and its residuals. A second panel shows the residuals before the newest tree, with that tree's step function fitted to them.
- **Step granularity**: one tree (up to 200).
- **Controls**: dataset and noise, learning rate (shrinkage), tree depth (1 = stumps … 4), subsample (100% or 50%, i.e. stochastic boosting).
- **Side panel**: train vs test MSE as trees are added, so you can see overfitting at high learning rate and depth.
- **Explainer video**: one ~30 s scene. A flat start, residuals, a stump fitted to them and added at a small rate; repeated until the curve emerges.
- **Math depth**: words first; the update rule in the cheat sheet.
- **Interview focus**: boosting vs bagging, residuals as negative gradients, shrinkage and the number of trees, early stopping, XGBoost/LightGBM ideas, overfitting signs, classification with log-loss.

## Explained simply (2026-12-01)

Plain-language layer (`explain.mdx` + `explain.tsx`), built in the k-means format the user approved on 2026-12-01.

- **Figures**: FixTheLeftovers (Each tree fixes what the team still gets wrong) · StepSizeRace (Big steps or small steps?).
- **Real-world examples**: Kaggle and table data, Search ranking, Pricing, demand and risk, Particle physics.

## Loss functions & metrics (added 2026-12-01, awaiting the user's review)

`losses.ts` lists the losses/criteria and evaluation metrics with formula, pros and cons; `losslab.tsx` runs this algorithm under each one and scores every result on every metric. Built under a `/goal` without the pairing Q&A. The lab's "Try this" claim was checked against its actual numbers.
