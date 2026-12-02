# k-Nearest Neighbors: design brief

Proposed by Claude on 2026-11-20 while working through the "complete all ML algorithms" goal, without the usual Q&A round. **Awaiting the user's review**; adjust freely.

- **Playground**: no training loop, so there is no transport. Changing a setting recomputes the boundary instantly. Click or tap the plot to drop a query point: its k neighbours are ringed and joined to it, and the vote is spelled out.
- **Side panel**: train vs test accuracy for every k from 1 to 31, with the current k marked (the bias–variance picture).
- **Controls**: dataset and noise, k, weighting (uniform or by inverse distance), metric (Euclidean or Manhattan).
- **Explainer video**: one ~25 s scene. A query point's circle grows to take in 1, 3, then 5 neighbours, and the vote flips.
- **Math depth**: words first; the equations live in the cheat sheet.
- **Interview focus**: choosing k, scaling features, the curse of dimensionality, prediction cost and KD-trees/ANN, regression with kNN, ties.

## Explained simply (2026-12-01)

Plain-language layer (`explain.mdx` + `explain.tsx`), built in the k-means format the user approved on 2026-12-01.

- **Figures**: AskTheNeighbours (A new family moves in) · HowManyToAsk (Ask one neighbour, or the whole town?) · UnitsMatter (Age in years, income in money) · LostInSpace (Nearest and farthest in many dimensions).
- **Real-world examples**: “Customers who liked this also liked…”, Searching by meaning, Filling in missing values, Spotting the unusual.

## Loss functions & metrics (added 2026-12-01, awaiting the user's review)

`losses.ts` lists the losses/criteria and evaluation metrics with formula, pros and cons; `losslab.tsx` runs this algorithm under each one and scores every result on every metric. Built under a `/goal` without the pairing Q&A. The lab's "Try this" claim was checked against its actual numbers.
