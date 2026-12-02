import { defineLosses } from "@/lib/content/types";

export default defineLosses({
  intro:
    "A soft-margin SVM minimises $\\tfrac12\\lVert w\\rVert^2 + C\\sum_i \\max(0, 1 - y_i f(x_i))$: an L2 penalty plus the **hinge loss**. Swapping the hinge for a close relative changes sparsity, smoothness and whether you get probabilities. Kernels change the features, not the loss.",
  tryThis:
    "Switch **Model** to *Quadratic features* on **Circles**: every loss finds a ring. Then compare the **Support vectors** column: hinge keeps only the points on or inside the margin, while log loss uses every point. Raise λ and watch the count grow as the margin widens.",
  groups: [
    {
      title: "Training losses",
      kind: "objective",
      blurb: "Each is added to the $\\lVert w\\rVert^2$ penalty; $C$ (or $\\lambda = 1/(nC)$) trades margin width against violations.",
      entries: [
        {
          id: "hinge-svm",
          name: "Hinge (L1-SVM)",
          formula: "$\\max(0,\\ 1 - y f(x))$",
          what: "Zero for points beyond the margin, so the solution depends only on the **support vectors**: the points on or inside the margin.",
          pros: ["Sparse solution: prediction cost scales with the number of support vectors", "Maximum-margin boundary generalises well", "Linear growth keeps outliers from dominating"],
          cons: ["Not differentiable at $m = 1$ (solved as a QP or with subgradients)", "No probabilities; needs Platt scaling"],
          standard: true,
        },
        {
          id: "squared-hinge",
          name: "Squared hinge (L2-SVM)",
          formula: "$\\max(0,\\ 1 - y f(x))^2$",
          what: "Smooth version of the hinge; the default loss of scikit-learn's `LinearSVC`.",
          pros: ["Differentiable, so faster, more stable solvers", "Still zero beyond the margin"],
          cons: ["Quadratic growth makes it more sensitive to outliers", "Slightly less sparse"],
        },
        {
          id: "logistic-svm",
          name: "Log loss",
          formula: "$\\log(1 + e^{-y f(x)})$",
          what: "Replacing the hinge with log loss turns the SVM into regularised logistic regression (with a kernel: kernel logistic regression).",
          pros: ["Calibrated probabilities", "Smooth and convex"],
          cons: ["Every point influences the solution: no sparsity", "Kernel version needs all $n$ points at prediction time"],
        },
        {
          id: "modified-huber",
          name: "Modified Huber",
          formula: "$\\max(0, 1 - m)^2$ if $m \\ge -1$, else $-4m$",
          what: "Squared hinge near the margin, linear for badly wrong points. `SGDClassifier(loss='modified_huber')`.",
          pros: ["Smooth and robust to outliers", "Gives rough probability estimates"],
          cons: ["Less standard; fewer solvers support it", "Probabilities are crude"],
        },
        {
          id: "epsilon-insensitive",
          name: "ε-insensitive (SVR)",
          formula: "$\\max(0,\\ |y - f(x)| - \\varepsilon)$",
          what: "The regression counterpart: errors inside a tube of width $\\varepsilon$ are free, so only points on or outside the tube become support vectors.",
          pros: ["Sparse regression model", "Robust (linear) beyond the tube"],
          cons: ["$\\varepsilon$ must be tuned to the noise level", "Ignores small errors entirely"],
        },
      ],
    },
    {
      title: "Evaluation metrics",
      kind: "metric",
      entries: [
        {
          id: "accuracy-svm",
          name: "Accuracy / F1",
          formula: "$\\frac{TP+TN}{n}$ ,  $\\frac{2PR}{P+R}$",
          what: "SVMs output hard labels, so label metrics are the natural fit. Use F1 or balanced accuracy when classes are imbalanced.",
          pros: ["Directly match what the SVM predicts", "Simple"],
          cons: ["Threshold-dependent", "Accuracy hides minority-class failures"],
          standard: true,
        },
        {
          id: "support-vectors",
          name: "Number of support vectors",
          formula: "$\\#\\{i : y_i f(x_i) \\le 1\\}$",
          what: "Model size and prediction cost for kernel SVMs. The fraction of support vectors also upper-bounds the leave-one-out error.",
          pros: ["Predicts inference cost", "Many support vectors hint at heavy overlap or too small $C$"],
          cons: ["Not a quality metric by itself", "Depends on $C$ and the kernel width"],
        },
        {
          id: "margin-width",
          name: "Margin width",
          formula: "$2 / \\lVert w \\rVert$",
          what: "The width of the street between the two margin lines. Larger margins mean lower model capacity.",
          pros: ["Directly visualises the SVM's inductive bias", "Links to generalisation bounds"],
          cons: ["Only interpretable for a linear kernel in input space", "Bigger isn't automatically better if training errors rise"],
        },
        {
          id: "roc-auc-svm",
          name: "ROC AUC of the decision function",
          formula: "$P\\big(f(x^+) > f(x^-)\\big)$",
          what: "Ranks by the signed distance $f(x)$; no probabilities needed.",
          pros: ["Threshold-free", "Works with the raw decision function"],
          cons: ["Says nothing about calibration", "Optimistic under heavy imbalance"],
        },
      ],
    },
  ],
});
