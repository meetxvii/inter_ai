import { defineLosses } from "@/lib/content/types";

export default defineLosses({
  intro:
    "Gradient boosting is gradient descent in function space: each new tree is fitted to the **negative gradient of the loss** at the current predictions (the pseudo-residuals), then each leaf's value is set by a line search for that loss. Swap the loss and the same machinery does least squares, robust regression, quantile regression or classification.",
  tryThis:
    "With 3 outliers, the MSE ensemble grows a dip to chase them, while MAE and Huber stay on the sine. Then set τ = 0.9: the quantile ensemble lifts to an upper envelope, with about 10% of clean test points above it.",
  groups: [
    {
      title: "Training losses",
      kind: "objective",
      blurb: "Each row lists the pseudo-residual each tree fits, $r_i = -\\partial L / \\partial F(x_i)$.",
      entries: [
        {
          id: "squared-gb",
          name: "Squared error (L2Boost)",
          formula: "$\\tfrac12(y - F)^2 \\Rightarrow r_i = y_i - F(x_i)$",
          what: "Pseudo-residuals are the ordinary residuals, so each tree literally fits what is left over. Leaf value: the mean residual.",
          pros: ["Simplest and fastest; the classic way boosting is taught", "Smooth, so second-order (XGBoost-style) updates are exact"],
          cons: ["Every round chases outliers again", "Sensitive to heavy-tailed noise"],
          standard: true,
        },
        {
          id: "absolute-gb",
          name: "Absolute error (LAD)",
          formula: "$|y - F| \\Rightarrow r_i = \\operatorname{sign}(y_i - F(x_i))$",
          what: "Trees see only the sign of each residual, so an outlier counts no more than any other point. Leaf value: the median residual.",
          pros: ["Robust to outliers in $y$", "Predicts the conditional median"],
          cons: ["Sign-only pseudo-residuals carry little information per round, so it needs more trees", "No useful second derivative for Newton boosting"],
        },
        {
          id: "huber-gb",
          name: "Huber",
          formula: "$r_i = \\operatorname{clip}(y_i - F(x_i),\\ -\\delta,\\ \\delta)$",
          what: "Residuals are clipped at $\\delta$. Friedman's M-TreeBoost sets $\\delta$ as a quantile of the absolute residuals each round (`alpha=0.9` in scikit-learn).",
          pros: ["Robust and still informative for small residuals", "Adaptive $\\delta$ removes manual tuning"],
          cons: ["Extra hyperparameter (the clipping quantile)"],
        },
        {
          id: "quantile-gb",
          name: "Quantile",
          formula: "$r_i = \\tau$ if $y_i > F(x_i)$, else $\\tau - 1$",
          what: "Boosts toward the conditional $\\tau$-quantile. Two models ($\\tau = 0.05, 0.95$) give a 90% prediction interval.",
          pros: ["Prediction intervals from the standard library (`loss='quantile'`)", "Robust"],
          cons: ["Separate model per quantile; intervals can cross"],
        },
        {
          id: "log-loss-gb",
          name: "Log loss (binomial deviance)",
          formula: "$\\log(1 + e^{-yF}) \\Rightarrow r_i = y_i - p_i$",
          what: "Classification boosting: $F$ is the log-odds and trees fit the probability residuals. Default for `GradientBoostingClassifier`, XGBoost and LightGBM (`binary:logistic`).",
          pros: ["Calibrated probabilities", "Robust to label noise compared with exponential loss"],
          cons: ["Needs a Newton step per leaf for good updates"],
        },
        {
          id: "exponential-gb",
          name: "Exponential (AdaBoost)",
          formula: "$e^{-yF} \\Rightarrow$ sample weights $w_i \\propto e^{-y_i F(x_i)}$",
          what: "Gradient boosting with exponential loss recovers AdaBoost: misclassified points get exponentially larger weights.",
          pros: ["Historically important; simple re-weighting interpretation"],
          cons: ["Very sensitive to label noise and outliers"],
        },
      ],
    },
    {
      title: "Evaluation metrics",
      kind: "metric",
      entries: [
        {
          id: "validation-curve-gb",
          name: "Validation loss vs number of trees",
          formula: "$L_{\\text{val}}(M)$ for $M = 1, 2, \\dots$",
          what: "Unlike random forests, boosting does overfit as trees are added. Early stopping on a validation set picks the number of rounds.",
          pros: ["Chooses `n_estimators` (with `n_iter_no_change` / `early_stopping_rounds`)", "Shows the learning rate / rounds trade-off"],
          cons: ["Needs a validation split"],
          standard: true,
        },
        {
          id: "rmse-mae-gb",
          name: "RMSE / MAE",
          formula: "$\\sqrt{\\overline{e^2}}$ ,  $\\overline{|e|}$",
          what: "Report the metric the loss was built for: RMSE for L2 boosting, MAE for LAD boosting.",
          pros: ["Interpretable units"],
          cons: ["A model can win one and lose the other"],
        },
        {
          id: "coverage-gb",
          name: "Quantile coverage / pinball loss",
          formula: "$\\frac1n\\sum_i \\mathbb{1}[y_i \\le \\hat q_\\tau(x_i)] \\approx \\tau$",
          what: "For quantile models: does the predicted 90th percentile really sit above about 90% of outcomes?",
          pros: ["Checks interval calibration directly"],
          cons: ["Good coverage with very wide intervals is still useless: report width too"],
        },
        {
          id: "logloss-auc-gb",
          name: "Log loss and AUC (classification)",
          formula: "$-\\overline{\\log p_y}$ ,  $P(F^+ > F^-)$",
          what: "Log loss is the training objective; AUC judges the ranking. Track both on validation data for early stopping.",
          pros: ["Log loss catches overconfidence; AUC is threshold-free"],
          cons: ["AUC ignores calibration"],
        },
      ],
    },
  ],
});
