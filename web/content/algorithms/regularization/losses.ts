import { defineLosses } from "@/lib/content/types";

export default defineLosses({
  intro:
    "Regularisation changes the loss being minimised: data loss + $\\lambda\\cdot$ penalty. The penalty's shape decides what kind of solution wins: L2 shrinks every weight a little, L1 sets some exactly to zero, elastic net does both. Dropout and early stopping change the training process instead, but each has an approximate penalty interpretation. You choose $\\lambda$ by a validation metric, never by training loss, which always prefers $\\lambda = 0$.",
  tryThis:
    "Slide λ to its minimum: the degree-9 polynomial nearly threads every training point and its **Test MSE** is about six times the noise level. Raise λ: L1 drives coefficients to **exactly zero** (count them in the **Zeros** column) while L2 only shrinks them. The **validation curve** shows the U shape that picks λ.",
  groups: [
    {
      title: "Penalised objectives",
      kind: "objective",
      blurb: "Each adds a term to the data loss $L_{\\text{data}}(w)$; the bias is usually not penalised.",
      entries: [
        {
          id: "l2-ridge",
          name: "L2 (ridge, weight decay)",
          formula: "$L_{\\text{data}} + \\lambda \\lVert w \\rVert_2^2$",
          what: "Shrinks all weights toward 0 in proportion to their size, never exactly to 0. Equivalent to a Gaussian prior on $w$; for linear models, $w = (X^\\top X + \\lambda I)^{-1} X^\\top y$.",
          pros: ["Smooth, convex, closed form for linear models", "Stabilises ill-conditioned or collinear problems", "Spreads weight across correlated features"],
          cons: ["No feature selection", "With Adam, an L2 term is not the same as decoupled weight decay (use AdamW)"],
          standard: true,
        },
        {
          id: "l1-lasso",
          name: "L1 (lasso)",
          formula: "$L_{\\text{data}} + \\lambda \\lVert w \\rVert_1$",
          what: "Constant pull of size $\\lambda$ on every weight, so small ones hit exactly zero: built-in feature selection. Laplace prior.",
          pros: ["Sparse, interpretable models", "Automatic feature selection"],
          cons: ["Non-differentiable at 0 (needs coordinate descent or proximal steps)", "Picks one of a group of correlated features somewhat arbitrarily"],
        },
        {
          id: "elastic-net",
          name: "Elastic net",
          formula: "$L_{\\text{data}} + \\lambda\\big(\\alpha \\lVert w\\rVert_1 + (1-\\alpha)\\lVert w\\rVert_2^2\\big)$",
          what: "Mix of both: sparsity from L1, grouping and stability from L2.",
          pros: ["Keeps groups of correlated features together", "More stable selection than lasso"],
          cons: ["Two hyperparameters ($\\lambda$, $\\alpha$)"],
        },
        {
          id: "dropout",
          name: "Dropout",
          formula: "$\\mathbb E_{m}\\big[L_{\\text{data}}(w;\\ m \\odot h)\\big],\\ m_j \\sim \\text{Bernoulli}(1-p)$",
          what: "Optimises the expected loss over random sub-networks. For linear models it is approximately an adaptive L2 penalty scaled by feature variance.",
          pros: ["Strong regulariser for large nets", "Cheap; an implicit ensemble"],
          cons: ["Noisier, slower training", "Train/test behaviour differs (scaling)"],
        },
        {
          id: "early-stopping",
          name: "Early stopping",
          formula: "$w_{t^\\ast},\\ t^\\ast = \\arg\\min_t L_{\\text{val}}(w_t)$",
          what: "Stop when validation loss stops improving. For linear least squares with GD it behaves much like L2 with $\\lambda \\approx 1/(\\eta t)$.",
          pros: ["Free: you already monitor validation loss", "Saves compute"],
          cons: ["Uses validation data for a decision", "Couples regularisation to the learning rate and schedule"],
        },
      ],
    },
    {
      title: "Metrics for choosing λ",
      kind: "metric",
      entries: [
        {
          id: "validation-curve",
          name: "Validation / cross-validated loss vs λ",
          formula: "$\\lambda^\\ast = \\arg\\min_\\lambda \\text{CV}(\\lambda)$",
          what: "Training loss always prefers $\\lambda = 0$. The held-out loss traces a U: overfitting at small $\\lambda$, underfitting at large. `RidgeCV`, `LassoCV`.",
          pros: ["Directly targets generalisation"],
          cons: ["Costs one fit per $\\lambda$ and fold (warm starts and regularisation paths help)"],
          standard: true,
        },
        {
          id: "train-test-gap",
          name: "Train–test gap",
          formula: "$L_{\\text{test}} - L_{\\text{train}}$",
          what: "Overfitting shows as a large gap; regularisation should shrink it, ideally without raising test loss.",
          pros: ["Quick overfitting diagnostic"],
          cons: ["A small gap with a high loss is underfitting, not success"],
        },
        {
          id: "sparsity",
          name: "Sparsity (number of non-zero weights)",
          formula: "$\\lVert w \\rVert_0 = \\#\\{j : w_j \\ne 0\\}$",
          what: "Model size and interpretability. The \"one standard error rule\" picks the sparsest model within one SE of the best CV score.",
          pros: ["Fewer features to compute and explain"],
          cons: ["Not a quality metric by itself"],
        },
        {
          id: "weight-norm",
          name: "Weight norm",
          formula: "$\\lVert w \\rVert_2$ ,  $\\lVert w \\rVert_1$",
          what: "Huge coefficients are a classic sign of overfitting (and of collinearity). Norm-based bounds tie smaller norms to better generalisation.",
          pros: ["Cheap to monitor during training"],
          cons: ["Scale-dependent: standardise features first"],
        },
      ],
    },
  ],
});
