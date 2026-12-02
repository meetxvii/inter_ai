import { defineAlgorithm } from "@/lib/content/types";

export default defineAlgorithm({
  slug: "knn",
  title: "k-Nearest Neighbors",
  family: "classic-ml",
  summary: "No training at all: label a new point by a vote among the k training points closest to it.",
  tags: ["classification", "instance-based", "lazy learning", "distance", "bias-variance", "non-parametric"],
  prereqs: [],
  related: ["naive-bayes", "decision-tree", "svm", "k-means"],
  task: "classification-2d",
  compute: "live",
  status: "rough",
  scenes: [{ id: "NeighboursVote", title: "Neighbours vote: how k changes the answer for one query point" }],
  cheatsheet: {
    time: { train: "$O(1)$ (just store the data)", predict: "$O(nd)$ brute force; ~$O(d\\log n)$ with KD-trees in low dimensions" },
    space: "$O(nd)$: the whole training set",
    equations: [
      "$\\hat y(x) = \\text{majority}\\{y_i : x_i \\in N_k(x)\\}$",
      "Weighted: $p(y{=}1\\mid x) = \\frac{\\sum_{i\\in N_k} w_i [y_i{=}1]}{\\sum_{i\\in N_k} w_i}$, $w_i = 1/d(x, x_i)$",
      "Euclidean $\\sqrt{\\sum_j (x_j - x'_j)^2}$, Manhattan $\\sum_j |x_j - x'_j|$",
    ],
    hyperparams: [
      { name: "k", effect: "Small k: jagged boundary, low bias, high variance. Large k: smooth, eventually just the majority class." },
      { name: "Distance metric", effect: "Euclidean, Manhattan, cosine… must match what 'similar' means for your features." },
      { name: "Weighting", effect: "Inverse-distance weights let close neighbours count more and break ties." },
    ],
    assumptions: ["Nearby points share labels (smoothness)", "Distances are meaningful, so features are on comparable scales"],
    failureModes: [
      "Unscaled features: the largest-range feature dominates distance",
      "High dimensions: all points look equally far apart",
      "Slow, memory-hungry predictions on big datasets",
      "Irrelevant features add noise to every distance",
    ],
    useWhen: ["Low-dimensional data with an irregular boundary", "A quick non-parametric baseline", "Recommendation or retrieval by similarity"],
    avoidWhen: ["Many features or millions of rows without an ANN index", "You need a compact model or explanations"],
  },
  interview: [
    {
      level: "basic",
      q: "What happens as k goes from 1 to n?",
      a: "With k = 1 every training point is classified correctly (zero training error), and the boundary hugs noise: high variance. As k grows the boundary smooths out. At k = n every prediction is the majority class: maximum bias. Pick k by cross-validation.",
    },
    {
      level: "basic",
      q: "Why must you scale features for kNN?",
      a: "Distance adds up differences across features, so a feature measured in thousands swamps one measured in fractions. Standardise or min-max scale first, or use a metric that accounts for scale.",
    },
    {
      level: "intermediate",
      q: "What is the curse of dimensionality, and why does it hurt kNN in particular?",
      a: "In high dimensions, volume concentrates near the edges and the distances between random points become nearly equal, so 'nearest' carries little information. You'd need exponentially more data to keep neighbours genuinely close. Reduce dimensions (PCA, embeddings) or use a different model.",
    },
    {
      level: "intermediate",
      q: "kNN is called a lazy learner. What does that cost you?",
      a: "Training is free, but every prediction scans the training set: $O(nd)$ time and the whole dataset in memory. KD-trees and ball trees help in low dimensions; approximate nearest-neighbour indexes (HNSW, FAISS) are used at scale.",
    },
    {
      level: "intermediate",
      q: "How do you use kNN for regression?",
      a: "Predict the (optionally distance-weighted) mean of the neighbours' targets. The result is a piecewise-constant function that gets smoother as k grows.",
    },
    {
      level: "advanced",
      q: "How would you handle ties, and why is odd k recommended?",
      a: "With two classes an odd k can't tie. Otherwise break ties by distance weighting, by falling back to k−1, or by choosing the class of the single nearest neighbour.",
    },
  ],
});
