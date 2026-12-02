# Loss Functions: design brief

Proposed by Claude on 2026-11-23 under the "complete all ML algorithms" goal. **Awaiting the user's review.**

- **Playground, two views**: regression losses against the residual (MSE, MAE, Huber, log-cosh), or classification losses against the margin y·f(x) (0-1, hinge, logistic, exponential, focal). Solid lines are the losses, the dashed line is the selected loss's gradient. A slider marks one residual or margin and reads off every loss there.
- **Outlier experiment (regression)**: the best constant prediction under each loss, for data with a movable outlier. MSE gives the mean, MAE the median, Huber something in between.
- **Video**: one scene. MSE's penalty explodes for a far point while MAE grows steadily.
- **Interview focus**: MSE vs MAE vs Huber, cross-entropy vs MSE for classification, hinge vs logistic, focal loss for imbalance, matching the loss to the output activation, the link to MLE.

## Explained simply (2026-12-01)

Plain-language layer (`explain.mdx` + `explain.tsx`), built in the k-means format the user approved on 2026-12-01.

- **Figures**: OneNumberForEveryone (One salary guess for the whole company) · HowHardToPunish (How much does a miss cost?) · ConfidentlyRight (Scoring yes/no answers by confidence).
- **Real-world examples**: Delivery-time estimates, What the loss says about your goals.

## Loss functions & metrics (added 2026-12-01, awaiting the user's review)

`losses.ts` lists the losses/criteria and evaluation metrics with formula, pros and cons; `losslab.tsx` runs this algorithm under each one and scores every result on every metric. Built under a `/goal` without the pairing Q&A. The lab's "Try this" claim was checked against its actual numbers.
