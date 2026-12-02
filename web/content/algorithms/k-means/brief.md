# k-Means Clustering: design brief

Proposed by Claude on 2026-11-20 while working through the "complete all ML algorithms" goal, without the usual Q&A round. **Awaiting the user's review**; adjust freely.

- **Playground**: unlabelled 2-D data. Points are coloured by their current cluster, the plane is lightly tinted by nearest centroid (the Voronoi cells), and centroids are large ringed markers that leave a trail as they move. Cluster ids use the categorical palette, the one place more than two hues carry data.
- **Step granularity**: half an iteration. Steps alternate "assign every point to its nearest centroid" and "move every centroid to its cluster's mean", until assignments stop changing.
- **Controls**: dataset (3 blobs, 5 blobs, uneven sizes, elongated, rings), k (1–6), initialisation (random points or k-means++), seed.
- **Side panel**: inertia over iterations, and an elbow chart (final inertia for k = 1–8) with the current k marked.
- **Explainer video**: one ~25 s scene of Lloyd's algorithm. Random centroids, colour by nearest, move to the mean, repeat until nothing moves.
- **Math depth**: words first; the objective in the cheat sheet.
- **Interview focus**: the objective and why it converges, local minima and k-means++, choosing k (elbow, silhouette), scaling, cluster-shape assumptions, k-means vs GMM vs DBSCAN, complexity.

## Explained simply (2026-12-01, pilot)

Agreed with the user: a separate plain-language layer with inline mini-interactives, k-means first, then every module.

- **Running analogy**: a 3 km town; points are houses, centroids are pizza shops, inertia is "total effort" (squared walks).
- **Figures** (`explain.tsx`): ShopTerritories (drag shops, territories + average walk, reveal k-means' answer) · TwoMoves (step pick/move from a crowded start, narration, effort bars) · UnluckyStart (random vs k-means++ on 5 blobs, stuck tally) · HowManyGroups (k slider + effort bars, elbow) · WhatItMisses (rings / long streets / suburb+hamlets: truth vs k-means).
- **Real-world examples**: T-shirt sizes, customer segments, image colour palettes, depot/ambulance placement, vector-search indexes (IVF).

## Loss functions & metrics (added 2026-12-01, awaiting the user's review)

`losses.ts` lists the losses/criteria and evaluation metrics with formula, pros and cons; `losslab.tsx` runs this algorithm under each one and scores every result on every metric. Built under a `/goal` without the pairing Q&A. The lab's "Try this" claim was checked against its actual numbers.
