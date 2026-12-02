import { defineLosses } from "@/lib/content/types";

export default defineLosses({
  intro:
    "Hidden-layer activations don't change the loss, but the **output** activation and the loss must be chosen as a pair. The gradient that reaches the logit $z$ is $\\partial L/\\partial \\hat y \\cdot f'(z)$. The right pairing cancels $f'(z)$ and leaves $\\hat y - y$; the wrong one multiplies by a saturated $f'(z) \\approx 0$, exactly when the prediction is most wrong.",
  tryThis:
    "Keep the start at z = −6 (confidently wrong) and compare the **training curves**: sigmoid + BCE recovers in a few dozen steps, while sigmoid + MSE and tanh + MSE crawl, because $\\sigma'(-6) \\approx 0.0025$. Then move the start to z = −1 and the gap mostly disappears.",
  groups: [
    {
      title: "Output activation + loss pairings",
      kind: "objective",
      blurb: "Gradient at the output pre-activation $z$ for a positive example ($y = 1$).",
      entries: [
        {
          id: "sigmoid-bce-pair",
          name: "Sigmoid + binary cross-entropy",
          formula: "$\\partial L/\\partial z = \\sigma(z) - 1$",
          what: "The log in BCE cancels the sigmoid's flat tails, so the gradient is about −1 when confidently wrong and fades only as the prediction becomes right.",
          pros: ["No vanishing gradient at the output", "Probabilistic, calibrated outputs"],
          cons: ["Must be fused (`BCEWithLogitsLoss`) to avoid log(0)"],
          standard: true,
        },
        {
          id: "softmax-ce-pair",
          name: "Softmax + categorical cross-entropy",
          formula: "$\\partial L/\\partial z_k = p_k - y_k$",
          what: "The multiclass analogue: the same clean error signal for every class.",
          pros: ["Clean gradients for any number of classes"],
          cons: ["Overconfidence without smoothing"],
        },
        {
          id: "sigmoid-mse-pair",
          name: "Sigmoid + MSE",
          formula: "$\\partial L/\\partial z = 2(\\sigma(z) - 1)\\,\\sigma(z)(1 - \\sigma(z))$",
          what: "The derivative $\\sigma(1-\\sigma)$ multiplies in. At $z = -6$ it is 0.0025, so a confidently wrong unit barely moves under plain gradient descent.",
          pros: ["Bounded loss: robust to label noise"],
          cons: ["Vanishing gradient when confidently wrong", "Non-convex even for logistic regression"],
        },
        {
          id: "tanh-mse-pair",
          name: "Tanh + MSE (targets ±1)",
          formula: "$\\partial L/\\partial z = 2(\\tanh z - 1)(1 - \\tanh^2 z)$",
          what: "The same saturation problem with a zero-centred output.",
          pros: ["Zero-centred outputs"],
          cons: ["Saturates in both tails"],
        },
        {
          id: "linear-mse-pair",
          name: "Linear output + MSE",
          formula: "$\\partial L/\\partial z = 2(z - y)$",
          what: "No squashing, so no saturation. Correct for regression; for classification it also penalises being *too* right ($z \\gg 1$).",
          pros: ["Never saturates", "Right default for regression targets"],
          cons: ["Penalises confident correct answers", "Unbounded outputs aren't probabilities"],
        },
      ],
    },
    {
      title: "Metrics that expose a bad pairing",
      kind: "metric",
      entries: [
        {
          id: "output-gradient",
          name: "Gradient magnitude at the output",
          formula: "$|\\partial L / \\partial z|$ on misclassified examples",
          what: "If the examples the model gets most wrong produce the smallest gradients, the pairing is wrong.",
          pros: ["Direct diagnosis, before any training"],
          cons: ["Needs per-example gradient logging"],
          standard: true,
        },
        {
          id: "steps-to-accuracy",
          name: "Steps to target accuracy",
          formula: "$\\min\\{t : \\text{acc}_t \\ge 95\\%\\}$",
          what: "From a bad (saturated) start, a well-paired loss recovers quickly; a saturating pairing takes orders of magnitude longer under plain SGD.",
          pros: ["Captures training speed in one number"],
          cons: ["Depends on learning rate and optimizer; Adam partly hides small gradients"],
        },
        {
          id: "saturation-fraction",
          name: "Saturation / dead-unit fraction",
          formula: "$\\frac{1}{N}\\#\\{|z| > 4\\}$ (sigmoid/tanh) ,  $\\frac{1}{N}\\#\\{z \\le 0 \\text{ always}\\}$ (ReLU)",
          what: "Share of units stuck in flat regions. Applies to hidden layers too: saturated tanh units and dead ReLUs pass no gradient.",
          pros: ["Explains stalled training layer by layer"],
          cons: ["Thresholds are arbitrary"],
        },
      ],
    },
  ],
});
