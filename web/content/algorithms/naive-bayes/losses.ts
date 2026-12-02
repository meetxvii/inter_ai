import { defineLosses } from "@/lib/content/types";

export default defineLosses({
  intro:
    "Naive Bayes is fitted by **maximum likelihood of the joint** $p(x, y)$: count or average per class, no iterative optimisation. Logistic regression maximises the **conditional** likelihood $p(y \\mid x)$ instead. Both can give the same linear boundary, but because NB treats features as independent its probabilities are often overconfident. Ranking metrics forgive that; probability metrics don't.",
  tryThis:
    "Raise **Copies of feature x** to 4. Naive Bayes now counts the same evidence four times: its **log loss** and **ECE** climb and its calibration curve bends away from the diagonal, while logistic regression, trained on the same copies, barely changes. Platt scaling repairs most of the damage.",
  groups: [
    {
      title: "Training objectives",
      kind: "objective",
      entries: [
        {
          id: "joint-likelihood",
          name: "Joint log-likelihood (generative)",
          formula: "$\\sum_i \\big[\\log p(y_i) + \\sum_j \\log p(x_{ij} \\mid y_i)\\big]$",
          what: "What NB maximises. With the independence assumption it decouples into one tiny estimate per class and feature: class frequencies, per-class means and variances, or word counts.",
          pros: ["Closed form, one pass over the data", "Works with very little data and many features", "Handles missing features by just skipping their terms"],
          cons: ["Optimises the wrong thing for classification if the independence assumption is false", "Correlated features are double-counted, which inflates confidence"],
          standard: true,
        },
        {
          id: "conditional-likelihood",
          name: "Conditional log-likelihood (discriminative)",
          formula: "$\\sum_i \\log p(y_i \\mid x_i)$",
          what: "The log loss that logistic regression minimises. Gaussian NB with shared variances has exactly the logistic-regression form, just with weights set by counting instead of by optimisation.",
          pros: ["Directly targets the probabilities you predict with", "Robust to correlated features"],
          cons: ["Needs iterative optimisation", "Needs more data: NB reaches its (higher) asymptotic error faster (Ng & Jordan, 2002)"],
        },
        {
          id: "smoothing",
          name: "Smoothing (MAP instead of ML)",
          formula: "$\\hat\\theta_{jk} = \\dfrac{\\text{count}_{jk} + \\alpha}{\\text{count}_k + \\alpha V}$ ,  $\\sigma^2 + \\epsilon\\cdot\\max\\sigma^2$",
          what: "A prior added to the likelihood. Laplace/additive smoothing ($\\alpha$) for counts stops an unseen word from forcing a probability of 0; `var_smoothing` keeps Gaussian variances away from 0.",
          pros: ["Prevents zero probabilities that veto a class outright", "Acts as regularisation"],
          cons: ["$\\alpha$ needs tuning", "Too much smoothing washes out real evidence"],
        },
      ],
    },
    {
      title: "Evaluation metrics",
      kind: "metric",
      entries: [
        {
          id: "accuracy-nb",
          name: "Accuracy / F1",
          formula: "$\\frac{TP+TN}{n}$ ,  $\\frac{2PR}{P+R}$",
          what: "NB is often a strong classifier even when its probabilities are poor: the argmax survives distortions that wreck calibration.",
          pros: ["What NB is usually good at", "F1 suits typical NB uses like spam filtering with a rare class"],
          cons: ["Hide overconfidence entirely"],
          standard: true,
        },
        {
          id: "auc-nb",
          name: "ROC AUC",
          formula: "$P\\big(\\hat p(x^+) > \\hat p(x^-)\\big)$",
          what: "Judges only the ranking, so a monotone distortion of NB's probabilities leaves it unchanged.",
          pros: ["Threshold-free", "Fair comparison with discriminative models"],
          cons: ["Blind to calibration"],
        },
        {
          id: "log-loss-nb",
          name: "Log loss",
          formula: "$-\\frac1n\\sum_i \\log \\hat p(y_i \\mid x_i)$",
          what: "Punishes confident mistakes. NB's double-counted evidence drives posteriors toward 0 and 1, so this is where it looks worst.",
          pros: ["Reveals overconfidence that accuracy hides", "Right metric when probabilities feed a decision"],
          cons: ["Unbounded: a single near-zero probability dominates"],
        },
        {
          id: "calibration-nb",
          name: "Calibration (ECE, reliability diagram)",
          formula: "$\\sum_b \\frac{n_b}{n}\\,|\\bar p_b - \\bar y_b|$",
          what: "Compares stated confidence with observed frequency. Fix NB with Platt scaling (a 1-D logistic fit on its log-odds) or isotonic regression.",
          pros: ["Shows exactly how over- or under-confident the model is", "Tells you whether recalibration is needed"],
          cons: ["Needs enough data per bin", "Depends on the bin choice"],
        },
      ],
    },
  ],
});
