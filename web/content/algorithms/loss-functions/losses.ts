import { defineLosses } from "@/lib/content/types";

export default defineLosses({
  intro:
    "This page is about losses, so the lab compares them in three settings: regression residuals, binary margins and multiclass softmax outputs. In each one the same model is trained or scored under every loss, and every result is judged on every metric, because the loss you optimise and the metric you report are separate decisions.",
  tryThis:
    "In **Regression**, add 6 outliers. In **Classification**, plant outliers and switch to the MLP. In **Multiclass**, make a wrong class win with a large logit, then press **Fit T** in the eval-set panel and watch NLL drop while accuracy stays flat.",
  groups: [
    {
      title: "Regression losses",
      kind: "objective",
      entries: [
        {
          id: "mse-lf",
          name: "MSE",
          formula: "$(y - \\hat y)^2$",
          what: "Minimiser: the conditional mean. Gradient grows with the error.",
          pros: ["Smooth, convex, closed form for linear models", "Gaussian max-likelihood"],
          cons: ["Outliers dominate", "Squared units"],
          standard: true,
        },
        {
          id: "mae-lf",
          name: "MAE",
          formula: "$|y - \\hat y|$",
          what: "Minimiser: the conditional median. Gradient has constant size.",
          pros: ["Robust to outliers", "Interpretable units"],
          cons: ["Kink at 0; jitters near the optimum without a decaying learning rate"],
        },
        {
          id: "huber-lf",
          name: "Huber / smooth L1",
          formula: "$\\tfrac12 e^2$ if $|e| \\le \\delta$, else $\\delta(|e| - \\tfrac\\delta2)$",
          what: "Quadratic near zero, linear in the tails. Smooth L1 (object detection box regression) is Huber with $\\delta = 1$ divided by $\\delta$.",
          pros: ["Robust and smooth", "Standard for bounding-box regression and DQN targets"],
          cons: ["$\\delta$ depends on the target's scale"],
        },
        {
          id: "quantile-lf",
          name: "Quantile (pinball)",
          formula: "$\\max(\\tau e, (\\tau - 1)e)$",
          what: "Minimiser: the $\\tau$-quantile. The basis of prediction intervals and probabilistic forecasting.",
          pros: ["Intervals without distributional assumptions", "Asymmetric costs"],
          cons: ["One output per quantile; quantiles can cross"],
        },
      ],
    },
    {
      title: "Classification losses",
      kind: "objective",
      entries: [
        {
          id: "ce-lf",
          name: "Cross-entropy (log loss)",
          formula: "$-\\sum_k y_k \\log p_k$",
          what: "Negative log-likelihood of the labels. With sigmoid/softmax its gradient w.r.t. the logits is $p - y$.",
          pros: ["Proper scoring rule: calibrated probabilities", "Strong gradients when wrong"],
          cons: ["Unbounded: noisy labels cost a lot", "Encourages overconfidence"],
          standard: true,
        },
        {
          id: "hinge-lf",
          name: "Hinge",
          formula: "$\\max(0, 1 - y f)$",
          what: "Margin loss of SVMs: zero once a point is correct by margin 1.",
          pros: ["Sparse; robust (linear) for wrong points"],
          cons: ["No probabilities"],
        },
        {
          id: "focal-lf",
          name: "Focal",
          formula: "$-(1 - p_t)^\\gamma \\log p_t$",
          what: "Down-weights easy examples so the rare hard ones dominate training.",
          pros: ["Handles extreme imbalance (dense detection)"],
          cons: ["Under-confident probabilities", "Extra hyperparameter $\\gamma$"],
        },
        {
          id: "label-smoothing-lf",
          name: "Label-smoothed cross-entropy",
          formula: "$-\\sum_k \\big((1-\\varepsilon) y_k + \\tfrac{\\varepsilon}{K}\\big)\\log p_k$",
          what: "Cross-entropy against a softened target, so the optimum is no longer an infinite logit gap.",
          pros: ["Reduces overconfidence, often improves calibration and accuracy"],
          cons: ["Hurts knowledge distillation (erases information about wrong classes)", "Loss never reaches 0"],
        },
        {
          id: "kl-lf",
          name: "KL divergence",
          formula: "$\\sum_k q_k \\log \\frac{q_k}{p_k}$",
          what: "Distance from a target distribution $q$; equals cross-entropy minus the entropy of $q$. Used in distillation, VAEs and RL policy constraints.",
          pros: ["Matches whole distributions, not just the argmax"],
          cons: ["Asymmetric: forward and reverse KL behave very differently"],
        },
      ],
    },
    {
      title: "Evaluation metrics",
      kind: "metric",
      entries: [
        {
          id: "rmse-mae-lf",
          name: "RMSE and MAE",
          formula: "$\\sqrt{\\overline{e^2}}$ ,  $\\overline{|e|}$",
          what: "Regression error in target units; RMSE emphasises large misses.",
          pros: ["Interpretable units"],
          cons: ["Scale-dependent"],
          standard: true,
        },
        {
          id: "acc-f1-lf",
          name: "Accuracy, F1, ROC AUC",
          formula: "$\\frac{TP+TN}{n}$ , $\\frac{2PR}{P+R}$ , $P(f^+ > f^-)$",
          what: "Label and ranking metrics. None of them is differentiable, which is why we train on a surrogate loss.",
          pros: ["Match how the model is used"],
          cons: ["Threshold-dependent (accuracy, F1)", "Blind to calibration"],
        },
        {
          id: "nll-ece-lf",
          name: "NLL, perplexity, ECE",
          formula: "$\\overline{-\\log p_y}$ , $e^{\\text{NLL}}$ , $\\sum_b \\frac{n_b}{n}|\\text{conf}_b - \\text{acc}_b|$",
          what: "Probability metrics: is the model's confidence honest? Temperature scaling fixes ECE without changing accuracy.",
          pros: ["Catch overconfidence that accuracy hides"],
          cons: ["NLL is unbounded; ECE depends on binning"],
        },
      ],
    },
  ],
});
