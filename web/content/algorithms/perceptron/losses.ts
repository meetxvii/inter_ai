import { defineLosses } from "@/lib/content/types";

export default defineLosses({
  intro:
    "Rosenblatt's update rule is stochastic gradient descent on the **perceptron criterion** $\\max(0, -m)$, where $m = y\\,f(x)$ is the margin. Change that one loss and the same single neuron becomes Adaline (squared error), a linear SVM (hinge) or logistic regression (log loss).",
  tryThis:
    "Pick **Moons** and plant 0 outliers: the perceptron boundary stops wherever it first separates the data, so its **min margin** is tiny. Hinge pushes the boundary to the middle. Then plant outliers and watch **Squared error** (Adaline) tilt.",
  groups: [
    {
      title: "Training losses for a single neuron",
      kind: "objective",
      blurb: "All are functions of the margin $m = y\\,(w^\\top x + b)$ with $y \\in \\{-1, +1\\}$.",
      entries: [
        {
          id: "perceptron-criterion",
          name: "Perceptron criterion",
          formula: "$\\max(0,\\ -m)$",
          what: "Zero for every correctly classified point, linear in how wrong a mistake is. Its subgradient gives the classic rule: on a mistake, $w \\leftarrow w + \\eta\\,y\\,x$.",
          pros: ["Simplest possible learning rule: update only on mistakes", "Converges in at most $(R/\\gamma)^2$ mistakes if the data are separable (Novikoff)"],
          cons: ["Any separating line has zero loss, so where it stops is arbitrary and often near the data", "Never converges on non-separable data; the weights cycle (use averaging or pocket)"],
          standard: true,
        },
        {
          id: "adaline",
          name: "Squared error (Adaline / LMS)",
          formula: "$(1 - m)^2 = (y - w^\\top x)^2$",
          what: "Widrow–Hoff's delta rule: regress the raw score onto $\\pm1$. Updates on every point, not just mistakes.",
          pros: ["Smooth, convex, closed-form solution", "Converges on non-separable data"],
          cons: ["Penalises points that are *too* correct ($m > 1$), so far-away correct points tilt the boundary", "Outliers drag it like least squares"],
        },
        {
          id: "hinge-margin",
          name: "Hinge (margin perceptron / linear SVM)",
          formula: "$\\max(0,\\ 1 - m)$",
          what: "The perceptron criterion shifted to demand a margin of 1. With an L2 penalty this is the linear SVM.",
          pros: ["Leaves a safety margin, so the boundary sits between the classes", "Still sparse: points beyond the margin stop mattering"],
          cons: ["Needs regularisation to make the margin meaningful", "Not probabilistic"],
        },
        {
          id: "logistic-neuron",
          name: "Log loss (sigmoid neuron)",
          formula: "$\\log(1 + e^{-m})$",
          what: "A smooth perceptron: replace the step activation by a sigmoid and maximise likelihood. This is logistic regression.",
          pros: ["Smooth, so plain gradient descent works", "Outputs probabilities", "Converges on non-separable data"],
          cons: ["Never exactly zero, so every point keeps a small pull", "Weights grow forever on separable data unless regularised"],
        },
      ],
    },
    {
      title: "Evaluation metrics",
      kind: "metric",
      entries: [
        {
          id: "mistakes",
          name: "Training mistakes / epochs to converge",
          formula: "$\\#\\{i : y_i f(x_i) \\le 0\\}$",
          what: "The perceptron's own progress measure: it stops once a full pass makes no mistakes.",
          pros: ["Tells you directly whether the data look linearly separable", "Ties into the mistake bound $(R/\\gamma)^2$"],
          cons: ["Zero training mistakes says nothing about the test set", "Never reaches zero on noisy data"],
        },
        {
          id: "geometric-margin",
          name: "Geometric margin",
          formula: "$\\gamma = \\min_i \\dfrac{y_i(w^\\top x_i + b)}{\\lVert w \\rVert}$",
          what: "Distance from the boundary to the closest training point. Larger margins generalise better, and the perceptron's mistake bound shrinks as $1/\\gamma^2$.",
          pros: ["Scale-free (divides by $\\lVert w\\rVert$)", "Explains why hinge/SVM boundaries generalise better than the first separator found"],
          cons: ["Defined by a single point, so one outlier sets it", "Negative (meaningless) if the data aren't separated"],
        },
        {
          id: "accuracy-perceptron",
          name: "Test accuracy",
          formula: "$\\frac1n\\sum_i \\mathbb{1}[\\operatorname{sign} f(x_i) = y_i]$",
          what: "Fraction of held-out points on the correct side of the line.",
          pros: ["The quantity you actually care about for a hard classifier", "No probabilities needed (the perceptron has none)"],
          cons: ["Misleading under class imbalance", "Coarse: ignores how close points are to the line"],
        },
      ],
    },
  ],
});
