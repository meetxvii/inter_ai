import { defineLosses } from "@/lib/content/types";

export default defineLosses({
  intro:
    "k-means minimises **inertia**: the total squared distance from each point to its cluster's centre. That objective always improves as $k$ grows, so it can't choose $k$ by itself. Change the distance in the objective and you get a different algorithm (k-medians); judge the result with internal indices or, when labels exist, external ones.",
  tryThis:
    "On **3 blobs**, step k from 2 to 8: inertia keeps falling while silhouette, Davies–Bouldin and Calinski–Harabasz all pick k = 3. Add 8 outliers and all three switch to k = 4, giving the far-off group its own cluster. On **Uneven sizes**, Calinski–Harabasz runs off to k = 8 while the other two still pick 3, and at k = 3 k-medians gets the higher ARI.",
  groups: [
    {
      title: "Clustering objectives",
      kind: "objective",
      entries: [
        {
          id: "inertia",
          name: "Inertia (within-cluster sum of squares)",
          formula: "$\\sum_{i} \\lVert x_i - \\mu_{c(i)} \\rVert^2$",
          what: "Lloyd's algorithm alternates two steps that each lower it: assign points to the nearest centre, then move each centre to its cluster's **mean**. It converges to a local minimum.",
          pros: ["Fast: $O(nkd)$ per iteration", "Mean update is exact for squared distance"],
          cons: ["Decreases monotonically with $k$ (0 at $k = n$), so it can't pick $k$", "Squared distance makes outliers pull centres hard", "Assumes round, similar-sized clusters"],
          standard: true,
        },
        {
          id: "k-medians",
          name: "k-medians (L1 objective)",
          formula: "$\\sum_i \\lVert x_i - m_{c(i)} \\rVert_1$",
          what: "Same alternating scheme, but with Manhattan distance; the best centre per coordinate is the **median**.",
          pros: ["Robust to outliers", "Centres are less pulled by long tails"],
          cons: ["Coordinate-wise medians depend on the axes", "Slower centre update (sorting)"],
        },
        {
          id: "k-medoids",
          name: "k-medoids (PAM)",
          formula: "$\\sum_i d(x_i, m_{c(i)}),\\ m_c \\in \\{x_1, \\dots, x_n\\}$",
          what: "Centres must be actual data points, and any dissimilarity $d$ works (edit distance, correlation, …).",
          pros: ["Works with arbitrary distances and non-numeric data", "Robust; centres are interpretable examples"],
          cons: ["$O(n^2)$ per iteration or worse", "Still needs $k$"],
        },
        {
          id: "gmm-likelihood",
          name: "Gaussian mixture log-likelihood",
          formula: "$\\sum_i \\log \\sum_c \\pi_c\\,\\mathcal N(x_i \\mid \\mu_c, \\Sigma_c)$",
          what: "Soft, probabilistic version fitted by EM. k-means is the limit of a GMM with equal spherical covariances shrinking to zero.",
          pros: ["Elliptical, differently sized clusters", "Soft assignments; BIC/AIC can choose $k$"],
          cons: ["More parameters, so it overfits with few points", "Can collapse onto single points (singular covariances)"],
        },
      ],
    },
    {
      title: "Choosing k and judging clusters",
      kind: "metric",
      blurb: "Internal indices use only the data; external ones need ground-truth labels.",
      entries: [
        {
          id: "elbow",
          name: "Elbow method",
          formula: "$\\text{inertia}(k)$ for $k = 1, 2, \\dots$",
          what: "Plot inertia against $k$ and look for the bend where adding clusters stops paying off.",
          pros: ["Uses the objective you already computed", "Easy to explain"],
          cons: ["The elbow is often ambiguous", "Subjective: no formal rule"],
        },
        {
          id: "silhouette",
          name: "Silhouette coefficient",
          formula: "$s_i = \\dfrac{b_i - a_i}{\\max(a_i, b_i)}$",
          what: "$a_i$: mean distance to its own cluster; $b_i$: mean distance to the nearest other cluster. Averaged over points; 1 = tight and well separated, < 0 = probably in the wrong cluster.",
          pros: ["Bounded in $[-1, 1]$ and interpretable per point", "Picks $k$ by its maximum"],
          cons: ["$O(n^2)$", "Favours convex, round clusters (penalises rings and moons)"],
          standard: true,
        },
        {
          id: "davies-bouldin",
          name: "Davies–Bouldin index",
          formula: "$\\frac1k\\sum_c \\max_{c' \\ne c} \\dfrac{s_c + s_{c'}}{d(\\mu_c, \\mu_{c'})}$",
          what: "Average worst-case ratio of within-cluster scatter to between-centre distance. Lower is better.",
          pros: ["Cheap: only centroids and scatters", "No $O(n^2)$ step"],
          cons: ["Also biased toward spherical clusters", "Unbounded above"],
        },
        {
          id: "calinski-harabasz",
          name: "Calinski–Harabasz index",
          formula: "$\\dfrac{\\text{tr}(B)/(k-1)}{\\text{tr}(W)/(n-k)}$",
          what: "Between-cluster dispersion over within-cluster dispersion, each scaled by its degrees of freedom (a variance-ratio F statistic). Higher is better.",
          pros: ["Fast", "Peaks at a sensible $k$ for well-separated blobs"],
          cons: ["Favours convex clusters", "Values aren't comparable across datasets"],
        },
        {
          id: "ari",
          name: "Adjusted Rand index (external)",
          formula: "$\\dfrac{\\text{RI} - \\mathbb E[\\text{RI}]}{\\max \\text{RI} - \\mathbb E[\\text{RI}]}$",
          what: "Agreement between the clustering and true labels over all pairs of points, corrected for chance: 1 = identical, about 0 = random.",
          pros: ["Label-permutation invariant", "Chance-corrected, so it is comparable across $k$"],
          cons: ["Needs ground truth, which real clustering problems rarely have"],
        },
      ],
    },
  ],
});
