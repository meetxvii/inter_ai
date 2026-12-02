# Naive Bayes: design brief

Proposed by Claude on 2026-11-20 while working through the "complete all ML algorithms" goal, without the usual Q&A round. **Awaiting the user's review**; adjust freely.

- **Playground**: Gaussian Naive Bayes on a shared 2-D dataset. Each class's fitted Gaussian is drawn as axis-aligned 1σ and 2σ ellipses with its mean marked. They can never tilt, which is the "naive" independence assumption made visible. No training loop: fitting is counting, so settings apply instantly.
- **Side panel**: the fitted parameters (prior, means, standard deviations per class) and train/test accuracy.
- **Controls**: dataset and noise, variance (per class → curved boundary; shared → straight boundary), training points (10 / 40 / 200, since NB does well with little data), variance smoothing.
- **Explainer video**: one ~25 s scene. Two 1-D class bumps are scaled by their priors; at a query point the taller bump wins, and the share of the height is the posterior.
- **Math depth**: words first; the equations live in the cheat sheet.
- **Interview focus**: what "naive" means, why it still works, zero-frequency and Laplace smoothing, log-space arithmetic, Gaussian vs multinomial vs Bernoulli, generative vs discriminative, calibration.

## Explained simply (2026-12-01)

Plain-language layer (`explain.mdx` + `explain.tsx`), built in the k-means format the user approved on 2026-12-01.

- **Figures**: WordEvidence (Weighing the words in an email) · BaseRates (A positive test for a rare condition) · BellCurves (Bell curves for numbers).
- **Real-world examples**: Why spam filters need the base rate, Spam filters, Sorting text quickly, Medical reasoning.

## Loss functions & metrics (added 2026-12-01, awaiting the user's review)

`losses.ts` lists the losses/criteria and evaluation metrics with formula, pros and cons; `losslab.tsx` runs this algorithm under each one and scores every result on every metric. Built under a `/goal` without the pairing Q&A. The lab's "Try this" claim was checked against its actual numbers.
