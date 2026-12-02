import { defineAlgorithm } from "@/lib/content/types";

export default defineAlgorithm({
  slug: "pca",
  title: "Principal Component Analysis",
  family: "classic-ml",
  summary: "Rotate the axes to line up with the directions of greatest spread, then keep only the first few.",
  tags: ["dimensionality reduction", "unsupervised", "eigenvectors", "SVD", "variance", "compression"],
  prereqs: [],
  related: ["k-means", "linear-regression", "autoencoder-vae"],
  task: "dim-reduction",
  compute: "live",
  status: "rough",
  scenes: [{ id: "MaxVariance", title: "Spin a line until the shadows spread out the most" }],
  cheatsheet: {
    time: { train: "Covariance $O(nd^2)$ + eigen $O(d^3)$; or SVD $O(\\min(nd^2, n^2d))$; randomised SVD for the top $k$", predict: "$O(dk)$ per sample" },
    space: "$O(dk)$ for $k$ components",
    equations: [
      "$\\Sigma = \\frac{1}{n-1} X_c^\\top X_c$ ($X_c$ = centred data)",
      "$\\Sigma v_j = \\lambda_j v_j$; PC$j$ = $v_j$, variance $\\lambda_j$",
      "SVD: $X_c = U S V^\\top$, $\\lambda_j = s_j^2/(n-1)$",
      "Explained ratio $= \\lambda_j / \\sum_i \\lambda_i$",
      "Project: $z = V_k^\\top (x - \\mu)$, reconstruct: $\\hat x = \\mu + V_k z$",
    ],
    hyperparams: [
      { name: "n_components", effect: "Keep enough for ~90–99% of variance, or pick by the elbow of the scree plot." },
      { name: "Standardise", effect: "Essential when features have different units; otherwise the biggest-range feature becomes PC1." },
      { name: "whiten", effect: "Rescale components to unit variance (useful before some models, amplifies noise)." },
    ],
    assumptions: ["Directions of large variance are the interesting ones", "Structure is linear", "Features are centred (and usually scaled)"],
    failureModes: [
      "Unscaled features: units, not structure, decide the components",
      "Non-linear manifolds (a swiss roll) aren't unrolled",
      "Low-variance directions can carry the signal you need",
      "Components mix all features, so they're hard to interpret",
    ],
    useWhen: ["Compressing correlated features", "Removing noise or collinearity before a linear model", "Visualising high-dimensional data in 2-D"],
    avoidWhen: ["You need the original features (use feature selection)", "The structure is strongly non-linear (try UMAP, t-SNE or an autoencoder)"],
  },
  interview: [
    {
      level: "basic",
      q: "What does PCA do, in one sentence?",
      a: "It finds orthogonal directions ordered by how much of the data's variance they capture, so you can describe the data with fewer numbers while losing as little spread as possible.",
    },
    {
      level: "basic",
      q: "Why must you standardise before PCA?",
      a: "PCA maximises variance, and variance depends on units. A feature in metres next to one in kilometres would dominate PC1 purely because of its scale. Standardising puts every feature on equal footing (PCA on the correlation matrix).",
    },
    {
      level: "intermediate",
      q: "Why are the principal components the eigenvectors of the covariance matrix?",
      a: "The variance of the data projected on a unit vector $v$ is $v^\\top \\Sigma v$. Maximising it subject to $\\|v\\| = 1$ with a Lagrange multiplier gives $\\Sigma v = \\lambda v$, and the maximum variance is the largest eigenvalue.",
    },
    {
      level: "intermediate",
      q: "Maximum variance vs minimum reconstruction error: which does PCA optimise?",
      a: "Both: they're the same problem. For each point, the squared distance to the mean splits into the projected part plus the perpendicular part (Pythagoras). The total is fixed, so maximising the first minimises the second. The playground shows the two numbers always summing to the total.",
    },
    {
      level: "intermediate",
      q: "How do you choose the number of components?",
      a: "Keep enough to explain a target fraction of variance (often 90–95%), look for the elbow in the scree plot, or tune the number as a hyperparameter by downstream validation performance.",
    },
    {
      level: "advanced",
      q: "How is PCA computed in practice, and why SVD rather than the covariance matrix?",
      a: "Take the SVD of the centred data matrix: $V$'s columns are the components and $s^2/(n-1)$ the variances. It avoids forming $X^\\top X$, which squares the condition number and loses precision. For huge data, randomised SVD or incremental PCA computes only the top components.",
    },
  ],
});
