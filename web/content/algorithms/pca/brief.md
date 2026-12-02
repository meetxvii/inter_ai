# Principal Component Analysis: design brief

Proposed by Claude on 2026-11-20 while working through the "complete all ML algorithms" goal, without the usual Q&A round. **Awaiting the user's review**; adjust freely.

- **Playground**: a correlated 2-D cloud. You rotate a projection direction (angle slider) through the mean. Each point drops onto it: the projected point is shown, and the perpendicular segment is drawn in orange as reconstruction error. PC1 and PC2 are drawn as ink arrows scaled by ±2 standard deviations. A "Snap to PC1" button jumps to the best direction.
- **No steps**: PCA is a closed-form eigen-decomposition, so everything updates live.
- **Controls**: tilt of the cloud, spread ratio (how flat it is), "x measured in other units" (stretch x by 3), standardise features.
- **Side panel**: variance captured vs angle (peak = PC1) with the current angle marked; explained-variance ratios; variance + reconstruction error = total.
- **Explainer video**: one ~25 s scene. A line rotates through the cloud while the projected spread is read out; it stops at the maximum (PC1), and PC2 appears perpendicular.
- **Math depth**: words first; covariance, eigen-decomposition and SVD in the cheat sheet.
- **Interview focus**: max variance = min reconstruction error, eigenvectors of the covariance / SVD, scaling, choosing the number of components, PCA vs feature selection, linearity limits (vs t-SNE/UMAP/autoencoders), whitening.

## Explained simply (2026-12-01)

Plain-language layer (`explain.mdx` + `explain.tsx`), built in the k-means format the user approved on 2026-12-01.

- **Figures**: BestDirection (One number to describe each person) · ScaleFirst (Metres against thousands) · HowManyComponents (Ten school subjects, how many numbers?).
- **Real-world examples**: Opinion polls and personality, Seeing high-dimensional data, Eigenfaces, Compressing and cleaning signals, Finance.

## Loss functions & metrics (added 2026-12-01, awaiting the user's review)

`losses.ts` lists the losses/criteria and evaluation metrics with formula, pros and cons; `losslab.tsx` runs this algorithm under each one and scores every result on every metric. Built under a `/goal` without the pairing Q&A. The lab's "Try this" claim was checked against its actual numbers.
