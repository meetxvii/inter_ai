import { defineLosses } from "@/lib/content/types";

export default defineLosses({
  intro:
    "kNN has no training loss: it stores the data. Its modelling choice is the **distance**, the notion of \"similar\" that decides which neighbours vote. Different distances give different boundaries on the same data, and you compare them with held-out metrics. That makes $k$ and the metric hyperparameters picked by validation.",
  tryThis:
    "Pick **Circles** and set **Units of feature y** to 5: Euclidean, Manhattan and Chebyshev lose several points of test accuracy, while Mahalanobis gives exactly the same answer in any units. Cosine sits near chance on Circles, because the two rings differ in radius, not direction. Then try k = 1 and look at **Log loss**.",
  groups: [
    {
      title: "Distance metrics",
      kind: "objective",
      blurb: "Not optimised, but chosen: the metric plays the role a loss plays elsewhere. It decides which errors of resemblance matter.",
      entries: [
        {
          id: "euclidean",
          name: "Euclidean (L2)",
          formula: "$\\sqrt{\\sum_j (a_j - b_j)^2}$",
          what: "Straight-line distance. The default (`metric='minkowski', p=2`).",
          pros: ["Rotation-invariant", "Natural for continuous, comparable features"],
          cons: ["Sensitive to feature scale: always standardise first", "Large differences in one feature dominate"],
          standard: true,
        },
        {
          id: "manhattan",
          name: "Manhattan (L1)",
          formula: "$\\sum_j |a_j - b_j|$",
          what: "Sum of per-feature differences (city-block distance).",
          pros: ["Less dominated by one large coordinate difference", "Often better than L2 in high dimensions"],
          cons: ["Depends on the axes (not rotation-invariant)", "Still scale-sensitive"],
        },
        {
          id: "chebyshev",
          name: "Chebyshev (L∞)",
          formula: "$\\max_j |a_j - b_j|$",
          what: "Only the single largest coordinate difference counts.",
          pros: ["Right when any single large deviation means dissimilar (tolerances, games on grids)"],
          cons: ["Ignores all but one feature per comparison", "Very scale-sensitive"],
        },
        {
          id: "cosine",
          name: "Cosine distance",
          formula: "$1 - \\dfrac{a^\\top b}{\\lVert a\\rVert\\,\\lVert b\\rVert}$",
          what: "Compares directions and ignores length. Standard for text (TF-IDF) and embeddings.",
          pros: ["Insensitive to document length or vector norm", "The natural metric for embeddings"],
          cons: ["Meaningless for points near the origin", "Not a true metric (no triangle inequality)"],
        },
        {
          id: "mahalanobis",
          name: "Mahalanobis",
          formula: "$\\sqrt{(a-b)^\\top \\Sigma^{-1} (a-b)}$",
          what: "Euclidean distance after whitening by the data covariance $\\Sigma$, so feature scale and correlation are accounted for.",
          pros: ["Scale-invariant and handles correlated features", "Equivalent to standardising + decorrelating first"],
          cons: ["Needs a stable covariance estimate (ill-conditioned in high dimensions)", "One global $\\Sigma$ may not suit every region"],
        },
      ],
    },
    {
      title: "Evaluation metrics",
      kind: "metric",
      blurb: "Choose $k$ and the distance by cross-validating one of these.",
      entries: [
        {
          id: "cv-accuracy",
          name: "Cross-validated accuracy / F1",
          formula: "$\\frac1K\\sum_{f=1}^{K} \\text{acc}(\\text{fold}_f)$",
          what: "kNN's training accuracy at $k=1$ is always 100%, so only held-out or cross-validated scores mean anything.",
          pros: ["The standard way to pick $k$ and the metric", "Cheap for kNN: no retraining, just new neighbour lookups"],
          cons: ["Accuracy hides class imbalance (use F1 or balanced accuracy)"],
          standard: true,
        },
        {
          id: "log-loss-knn",
          name: "Log loss of vote fractions",
          formula: "$\\hat p = \\dfrac{\\#\\text{votes}_1 + 1}{k + 2}$",
          what: "The vote share is kNN's probability estimate (smoothed here so it is never exactly 0 or 1). Small $k$ gives coarse, overconfident probabilities.",
          pros: ["Shows the calibration cost of small $k$", "Needed when probabilities feed decisions"],
          cons: ["Raw vote fractions are 0/1 at $k = 1$: infinite loss without smoothing"],
        },
        {
          id: "auc-knn",
          name: "ROC AUC",
          formula: "$P(\\hat p(x^+) > \\hat p(x^-))$",
          what: "Ranks by vote share. With small $k$ there are only $k+1$ distinct scores, so the ROC curve is a coarse staircase.",
          pros: ["Threshold-free comparison of metrics and $k$"],
          cons: ["Many ties at small $k$"],
        },
      ],
    },
  ],
});
