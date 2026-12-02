# Logistic Regression: design brief

Proposed by Claude on 2026-11-20 while working through the "complete all ML algorithms" goal, without the usual Q&A round. **Awaiting the user's review**; adjust freely.

- **Playground**: a shared 2-D dataset with the probability heatmap and the p = 0.5 boundary as an ink line, fitted by full-batch gradient descent. The side panel shows train/test loss, accuracy and the learned weights.
- **Step granularity**: one full-batch gradient step.
- **Controls**: dataset and noise, features (raw x, y vs quadratic x², y², xy), L2 penalty, learning rate.
- **Explainer video**: one ~25 s scene. A linear score is squashed by the sigmoid into a probability, and the 0.5 crossing becomes the decision boundary.
- **Math depth**: words first; the equations live in the cheat sheet.
- **Interview focus**: why not MSE, the log-odds interpretation, the convex loss, separable data with exploding weights, regularisation, multiclass softmax, calibration and thresholds.

## Explained simply (2026-12-01)

Plain-language layer (`explain.mdx` + `explain.tsx`), built in the k-means format the user approved on 2026-12-01.

- **Figures**: PassCurve (Hours studied and passing the exam) · SurpriseScore (The surprise score for one email) · SpamThreshold (How strict should the spam filter be?) · CurvedBoundary (When the groups aren’t side by side).
- **Real-world examples**: Credit scoring, Medicine, Ads and recommendations, Inside neural networks.

## Loss functions & metrics (added 2026-12-01, awaiting the user's review)

`losses.ts` lists the losses/criteria and evaluation metrics with formula, pros and cons; `losslab.tsx` runs this algorithm under each one and scores every result on every metric. Built under a `/goal` without the pairing Q&A. The lab's "Try this" claim was checked against its actual numbers.
