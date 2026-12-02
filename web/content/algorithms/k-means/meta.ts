import { defineAlgorithm } from "@/lib/content/types";

export default defineAlgorithm({
  slug: "k-means",
  title: "k-Means Clustering",
  family: "classic-ml",
  summary: "Group unlabelled points into k clusters by alternating two steps: assign each point to its nearest centre, then move each centre to its points’ mean.",
  tags: ["clustering", "unsupervised", "Lloyd's algorithm", "k-means++", "inertia", "elbow"],
  prereqs: [],
  related: ["pca", "knn", "naive-bayes"],
  task: "clustering-2d",
  compute: "live",
  status: "rough",
  scenes: [{ id: "LloydsAlgorithm", title: "Assign, update, repeat: Lloyd’s algorithm" }],
  cheatsheet: {
    time: { train: "$O(n k d)$ per iteration, usually a few dozen iterations", predict: "$O(kd)$ per point" },
    space: "$O(kd)$ centroids + $O(n)$ assignments",
    equations: [
      "Objective (inertia): $J = \\sum_i \\|x_i - \\mu_{c_i}\\|^2$",
      "Assign: $c_i = \\arg\\min_j \\|x_i - \\mu_j\\|^2$",
      "Update: $\\mu_j = \\frac{1}{|S_j|}\\sum_{i \\in S_j} x_i$",
      "k-means++: pick next centre with probability $\\propto D(x)^2$",
    ],
    hyperparams: [
      { name: "k", effect: "Must be chosen. Elbow of inertia vs k, silhouette score, or domain knowledge." },
      { name: "init", effect: "k-means++ spreads the starting centres out: faster and far fewer bad solutions than random." },
      { name: "n_init", effect: "Run several random starts and keep the lowest inertia." },
    ],
    assumptions: [
      "Clusters are roughly round (spherical) and similar in size",
      "Euclidean distance is meaningful, so features are scaled",
      "Every point belongs to exactly one cluster",
    ],
    failureModes: [
      "Converges to a local minimum that depends on the start",
      "Elongated, nested or very uneven clusters get cut wrongly",
      "Outliers drag centroids away",
      "Inertia always falls as k grows, so it can't pick k by itself",
    ],
    useWhen: ["Fast segmentation of large data", "Vector quantisation, colour palettes, codebooks", "A first look at structure"],
    avoidWhen: ["Clusters are non-convex (try DBSCAN or spectral)", "You need soft memberships or elliptical clusters (try a Gaussian mixture)"],
  },
  interview: [
    {
      level: "basic",
      q: "Describe the k-means algorithm.",
      a: "Pick k starting centres. Repeat: assign every point to its nearest centre, then move each centre to the mean of its points. Stop when assignments no longer change. This is Lloyd's algorithm.",
    },
    {
      level: "basic",
      q: "Is k-means guaranteed to converge? To the best answer?",
      a: "It converges, because each step can only lower (or keep) the inertia, and there are finitely many assignments. But only to a local minimum, which depends on the initial centres. That's why we use k-means++ and several restarts.",
    },
    {
      level: "intermediate",
      q: "How do you choose k?",
      a: "Plot inertia against k and look for the elbow where improvements flatten; compute the silhouette score for each k; use the gap statistic; or let the application decide (e.g. number of t-shirt sizes). Inertia alone always prefers more clusters.",
    },
    {
      level: "intermediate",
      q: "What does k-means++ do and why does it help?",
      a: "It picks the first centre at random, then each next one with probability proportional to its squared distance from the nearest centre already chosen. Centres start spread out, which gives an $O(\\log k)$-competitive expected solution and much less risk of two centres sharing one cluster.",
    },
    {
      level: "intermediate",
      q: "What cluster shapes does k-means handle badly, and why?",
      a: "Elongated, nested (rings) and very differently sized clusters. Its boundaries are always straight bisectors between centres (Voronoi cells), so it can only cut space into convex pieces and prefers equal-ish spreads.",
    },
    {
      level: "advanced",
      q: "k-means vs a Gaussian mixture model?",
      a: "A GMM fitted by EM gives soft (probabilistic) memberships and models each cluster's covariance, so it handles elliptical and differently sized clusters. k-means is the limit of a GMM with equal, spherical, vanishing variances and hard assignments: faster, simpler, more rigid.",
    },
  ],
});
