# Linear Regression: design brief

Proposed by Claude on 2026-11-20 while working through the "complete all ML algorithms" goal, without the usual Q&A round. **Awaiting the user's review**; adjust freely.

- **Playground**: 1-D data, a model fitted by full-batch gradient descent. Residuals are drawn in orange (the error signal). The dashed line is the closed-form (normal equation) answer. A side panel shows the loss bowl over (w, b) with the descent path, plus the loss curve.
- **Step granularity**: one full-batch gradient step.
- **Controls**: dataset (linear, linear with outliers, curve), noise, features (line or quadratic), loss (MSE or Huber), learning rate (up to 1.2, where MSE diverges).
- **Explainer video**: one ~25 s scene. A poor line rotates and shifts into the least-squares fit while its squared residuals shrink.
- **Math depth**: words first; the equations live in the cheat sheet.
- **Interview focus**: OLS assumptions, normal equation vs gradient descent, feature scaling, outliers and Huber, multicollinearity, R², regularisation (ridge/lasso).

## Explained simply (2026-12-01)

Plain-language layer (`explain.mdx` + `explain.tsx`), built in the k-means format the user approved on 2026-12-01.

- **Figures**: FitByHand (One strange day) · DownTheBowl (One strange day) · OutlierTug (One strange day) · BendTheLine (When the pattern curves).
- **Real-world examples**: Taxi fares, Pricing a house, Forecasting demand, Measuring an effect, Calibrating instruments.

## Loss functions & metrics (added 2026-12-01, awaiting the user's review)

`losses.ts` lists the losses/criteria and evaluation metrics with formula, pros and cons; `losslab.tsx` runs this algorithm under each one and scores every result on every metric. Built under a `/goal` without the pairing Q&A. The lab's "Try this" claim was checked against its actual numbers.
