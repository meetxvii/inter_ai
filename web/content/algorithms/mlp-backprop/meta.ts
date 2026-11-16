import { defineAlgorithm } from "@/lib/content/types";

export default defineAlgorithm({
  slug: "mlp-backprop",
  title: "MLP & Backpropagation",
  family: "nn-fundamentals",
  summary:
    "Layers of weighted sums and nonlinearities, trained by sending the loss gradient backwards through the network with the chain rule.",
  tags: ["neural networks", "backprop", "gradient descent", "chain rule", "classification"],
  prereqs: ["perceptron", "logistic-regression", "loss-functions"],
  related: ["activation-functions", "optimizers", "weight-init", "regularization", "batch-norm"],
  task: "classification-2d",
  compute: "live",
  status: "rough",
  scenes: [
    { id: "ForwardPass", title: "1. Forward pass: signals flow from the inputs to a prediction" },
    { id: "ChainRule", title: "2. The chain rule along one path: multiply the local slopes" },
    { id: "BackwardPass", title: "3. Backward pass: blame flows back, then every weight steps downhill" },
  ],
  cheatsheet: {
    time: {
      train: "$O(E \\cdot N \\cdot P)$ for $E$ epochs, $N$ samples, $P$ weights; backward ≈ 2× forward",
      predict: "$O(P)$ per sample",
    },
    space: "$O(P)$ weights + cached activations for one batch",
    equations: [
      "$a^{(l)} = f(W^{(l)} a^{(l-1)} + b^{(l)})$",
      "$\\delta^{(L)} = \\hat y - y$ (sigmoid + cross-entropy)",
      "$\\delta^{(l)} = (W^{(l+1)})^\\top \\delta^{(l+1)} \\odot f'(z^{(l)})$",
      "$\\partial L / \\partial W^{(l)} = \\delta^{(l)} (a^{(l-1)})^\\top$",
      "$W \\leftarrow W - \\eta\\,(\\partial L/\\partial W + \\lambda W)$",
    ],
    hyperparams: [
      { name: "Learning rate $\\eta$", effect: "The most important knob. Too high diverges, too low crawls." },
      { name: "Width and depth", effect: "More capacity. Depth composes features but is harder to optimise." },
      { name: "Activation", effect: "ReLU trains fast but units can die; tanh and sigmoid saturate." },
      { name: "Batch size", effect: "Small batches are noisy and regularising; large ones are smooth and need a larger $\\eta$." },
      { name: "L2 penalty $\\lambda$", effect: "Shrinks weights for smoother boundaries and less overfitting." },
      { name: "Initialisation", effect: "He for ReLU, Xavier/Glorot for tanh. Never all zeros." },
    ],
    assumptions: [
      "Loss and activations are differentiable (almost everywhere)",
      "Enough data for the number of weights",
      "Inputs on similar scales, so standardise features",
    ],
    failureModes: [
      "Vanishing gradients in deep sigmoid/tanh stacks",
      "Divergence or NaNs when $\\eta$ is too high",
      "Dead ReLUs after a large update",
      "Overfitting: train loss falls while test loss rises",
      "All-zero init: hidden units stay identical forever",
    ],
    useWhen: [
      "The decision boundary is non-linear and you have thousands of samples or more",
      "As the head on top of learned features (CNN, Transformer)",
    ],
    avoidWhen: [
      "Small tabular datasets, where gradient boosting usually wins",
      "You need interpretability or calibrated uncertainty out of the box",
    ],
  },
  interview: [
    {
      level: "basic",
      q: "Why do neural networks need non-linear activation functions?",
      a: "Without them, stacked layers collapse into one linear map: $W_2(W_1x) = (W_2W_1)x$. However deep the network, it could only draw linear boundaries, no better than logistic regression.",
    },
    {
      level: "basic",
      q: "What does backpropagation compute, and why is it efficient?",
      a: "The gradient of the loss with respect to every weight. It applies the chain rule from the output back to the input and reuses each layer’s error signal $\\delta$ for the layer below, so one backward pass costs about as much as a forward pass instead of one pass per weight.",
    },
    {
      level: "intermediate",
      q: "Why not initialise all the weights to zero?",
      a: "Every hidden unit in a layer would compute the same output and receive the same gradient, so they would stay identical forever. Random initialisation breaks that symmetry, and its scale (He or Xavier) keeps activations and gradients from shrinking or exploding layer by layer.",
    },
    {
      level: "intermediate",
      q: "What is the vanishing gradient problem?",
      a: "Backprop multiplies one derivative per layer. The sigmoid’s derivative is at most 0.25, so in a deep stack the product shrinks exponentially and the early layers barely learn. Fixes: ReLU-family activations, careful initialisation, batch norm and residual connections.",
    },
    {
      level: "intermediate",
      q: "With a sigmoid output and cross-entropy loss, what is $\\partial L/\\partial z$ at the output?",
      a: "$\\hat y - y$. The sigmoid’s derivative cancels against the log in the loss. That is why this pairing is standard: the gradient stays large when the network is confidently wrong, instead of vanishing.",
    },
    {
      level: "intermediate",
      q: "What happens when the learning rate is too high or too low?",
      a: "Too high: updates overshoot, the loss oscillates or diverges to NaN. Too low: training is slow and can stall on plateaus. In practice, use a learning-rate range test, a schedule with warm-up, or an adaptive optimiser like Adam.",
    },
    {
      level: "intermediate",
      q: "How do batch size and learning rate interact?",
      a: "Larger batches give less noisy gradient estimates, so the learning rate can often be scaled up roughly in proportion (with warm-up). Small batches add noise that can help generalisation, but need smaller steps.",
    },
    {
      level: "advanced",
      q: "What is a dead ReLU, and how do you prevent it?",
      a: "A unit whose pre-activation is negative for every input outputs 0 and gets zero gradient, so it never recovers. Large updates, poor initialisation or a strongly negative bias cause it. Lower the learning rate, use He initialisation, or switch to Leaky ReLU or GELU.",
    },
    {
      level: "advanced",
      q: "Derive the hidden-layer gradient for a 2-layer network.",
      a: "Forward: $z_1 = W_1x + b_1$, $a_1 = f(z_1)$, $\\hat y = \\sigma(w_2^\\top a_1 + b_2)$. Output error: $\\delta_2 = \\hat y - y$. Chain rule: $\\delta_1 = w_2\\,\\delta_2 \\odot f'(z_1)$, so $\\partial L/\\partial W_1 = \\delta_1 x^\\top$ and $\\partial L/\\partial b_1 = \\delta_1$.",
    },
    {
      level: "advanced",
      q: "How do you check that a backprop implementation is correct?",
      a: "Gradient checking: compare each analytic gradient with the central difference $(L(w+h) - L(w-h))/2h$ on a tiny network in float64. A relative error around $10^{-7}$ is good. Keep inputs away from ReLU kinks and switch off dropout during the check.",
    },
  ],
});
