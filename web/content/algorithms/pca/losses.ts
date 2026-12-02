import { defineLosses } from "@/lib/content/types";

export default defineLosses({
  intro:
    "PCA's first component is the line that minimises **squared orthogonal reconstruction error**, which is the same as maximising the variance of the projections. That is a loss choice. Measure error vertically and you get regression; use absolute instead of squared distance and you get a robust variant. Each line answers a different question about the same cloud.",
  tryThis:
    "Add 6 outliers: PCA's direction swings toward them while the L1 line holds the main axis (compare **Angle error**). Then shrink the **Spread across the axis** to 0.05 and watch OLS y|x and x|y converge on PCA; widen it and they diverge.",
  groups: [
    {
      title: "Line-fitting objectives",
      kind: "objective",
      blurb: "All fit one line $\\{c + t\\,v\\}$ to 2-D points; they differ in which distance they measure and how they penalise it.",
      entries: [
        {
          id: "pca-l2",
          name: "PCA: squared orthogonal error",
          formula: "$\\min_{v,\\,\\lVert v\\rVert = 1} \\sum_i \\lVert (x_i - \\bar x) - v v^\\top (x_i - \\bar x) \\rVert^2$",
          what: "Equivalent to $\\max_v v^\\top \\Sigma v$: the top eigenvector of the covariance. Treats both coordinates symmetrically (total least squares).",
          pros: ["Closed form (eigen-decomposition or SVD)", "Components are orthogonal and ordered by variance", "Optimal low-rank reconstruction (Eckart–Young)"],
          cons: ["Squared distances make outliers dominate", "Scale-dependent: standardise features first", "Only linear structure"],
          standard: true,
        },
        {
          id: "robust-pca",
          name: "Robust (L1) orthogonal error",
          formula: "$\\min_{c, v} \\sum_i \\lVert (x_i - c) - v v^\\top (x_i - c) \\rVert$",
          what: "Absolute instead of squared distances, centred at the median. Related to robust PCA methods (L1-PCA, PCP), which separate a low-rank part from sparse corruption.",
          pros: ["Resists outliers and corrupted entries"],
          cons: ["No closed form; iterative and slower", "Components no longer come from one eigen-decomposition"],
        },
        {
          id: "ols-vertical",
          name: "Regression y on x: squared vertical error",
          formula: "$\\min_{a,b} \\sum_i (y_i - a x_i - b)^2$",
          what: "Treats $x$ as exact and $y$ as noisy. Its slope is flatter than PCA's when there is noise, because errors are measured only in $y$ (regression dilution).",
          pros: ["Right when you want to predict $y$ from $x$"],
          cons: ["Asymmetric: regressing $x$ on $y$ gives a different line", "Wrong tool for finding the cloud's main axis"],
        },
        {
          id: "ols-horizontal",
          name: "Regression x on y: squared horizontal error",
          formula: "$\\min_{a,b} \\sum_i (x_i - a y_i - b)^2$",
          what: "The mirror image. The two regression lines bracket the PCA line and meet it only when the points lie exactly on a line.",
          pros: ["Shows how the choice of error direction changes the answer"],
          cons: ["Same asymmetry problem, the other way round"],
        },
        {
          id: "autoencoder-objective",
          name: "Linear autoencoder reconstruction",
          formula: "$\\min_{W_e, W_d} \\sum_i \\lVert x_i - W_d W_e x_i \\rVert^2$",
          what: "A linear autoencoder with a $k$-unit bottleneck trained on MSE spans the same subspace as the top-$k$ principal components (though not necessarily the same, orthogonal basis).",
          pros: ["Same objective, solved by gradient descent", "Nonlinear layers generalise PCA"],
          cons: ["Slower than an SVD for the linear case", "Basis isn't unique or ordered"],
        },
      ],
    },
    {
      title: "Evaluation metrics",
      kind: "metric",
      entries: [
        {
          id: "explained-variance",
          name: "Explained variance ratio",
          formula: "$\\dfrac{\\lambda_j}{\\sum_k \\lambda_k}$",
          what: "Share of total variance captured by each component. Its running total (the scree plot) picks how many components to keep, e.g. enough for 95%.",
          pros: ["Directly tied to the PCA objective", "Scale-free"],
          cons: ["High variance isn't the same as useful for a downstream task", "Inflated by unscaled high-variance features"],
          standard: true,
        },
        {
          id: "reconstruction-error",
          name: "Reconstruction error",
          formula: "$\\frac1n\\sum_i \\lVert x_i - \\hat x_i \\rVert^2 = \\sum_{j > k} \\lambda_j$",
          what: "Mean squared distance between points and their projections; equals the sum of the discarded eigenvalues. Also used for anomaly detection: points that reconstruct badly are unusual.",
          pros: ["Interpretable in data units", "Works as an anomaly score"],
          cons: ["Dominated by outliers (squared)"],
        },
        {
          id: "angle-error",
          name: "Subspace angle to the truth",
          formula: "$\\arccos |v^\\top v^\\ast|$",
          what: "When the true main axis is known (simulations), the angle between it and the estimate measures how much noise or outliers mislead each method.",
          pros: ["Isolates robustness from the other metrics"],
          cons: ["Needs ground truth"],
        },
        {
          id: "downstream",
          name: "Downstream task score",
          formula: "e.g. CV accuracy using the first $k$ components",
          what: "Often the real test: pick $k$ by the performance of the model that consumes the components.",
          pros: ["Measures what matters for the application"],
          cons: ["Needs a downstream model and labels", "PCA may drop low-variance but predictive directions"],
        },
      ],
    },
  ],
});
