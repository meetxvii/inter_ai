# Random Forest: design brief

Proposed by Claude on 2026-11-20 while working through the "complete all ML algorithms" goal, without the usual Q&A round. **Awaiting the user's review**; adjust freely.

- **Playground**: one step adds one tree, trained on a bootstrap sample with a random feature per split. The main plot is the forest's averaged vote. A thumbnail shows only the newest tree: individually jagged, collectively smooth.
- **Side panel**: test accuracy and the out-of-bag estimate as the forest grows, against a single fully-grown tree's test accuracy.
- **Step granularity**: one tree (up to 100).
- **Controls**: dataset and noise, max depth per tree, bootstrap on/off, features per split (random one vs both).
- **Explainer video**: one ~25 s scene. Three trees from three bootstrap samples disagree, and their vote is smoother than any of them.
- **Math depth**: words first; the variance formula in the cheat sheet.
- **Interview focus**: bagging and why it reduces variance, feature subsampling and decorrelation, OOB error, why more trees don't overfit, feature importance (impurity vs permutation), RF vs boosting.

## Explained simply (2026-12-01)

Plain-language layer (`explain.mdx` + `explain.tsx`), built in the k-means format the user approved on 2026-12-01.

- **Figures**: CrowdGuess (Guess the weight of the ox) · ForestVote (A forest votes) · BootstrapBag (Each tree gets its own bag of examples).
- **Real-world examples**: Which factors predict hospital readmission?, Fraud and credit risk, Science with tabular data, Body-part recognition in early Kinect.

## Loss functions & metrics (added 2026-12-01, awaiting the user's review)

`losses.ts` lists the losses/criteria and evaluation metrics with formula, pros and cons; `losslab.tsx` runs this algorithm under each one and scores every result on every metric. Built under a `/goal` without the pairing Q&A. The lab's "Try this" claim was checked against its actual numbers.
