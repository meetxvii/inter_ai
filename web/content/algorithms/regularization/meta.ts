import { defineAlgorithm } from "@/lib/content/types";

export default defineAlgorithm({
  slug: "regularization",
  title: "Regularization & Dropout",
  family: "nn-fundamentals",
  summary: "Ways to stop a model memorising its training data: penalise big weights, randomly drop units, or stop training at the right moment.",
  tags: ["overfitting", "L2", "weight decay", "L1", "dropout", "early stopping", "bias-variance"],
  prereqs: ["mlp-backprop"],
  related: ["optimizers", "batch-norm", "linear-regression", "random-forest"],
  task: "classification-2d",
  compute: "live",
  status: "rough",
  scenes: [{ id: "TameTheWiggle", title: "Overfitting, and three ways to smooth it out" }],
  cheatsheet: {
    time: { train: "L2: free; dropout: one mask per sample per step", predict: "Unchanged (dropout is off at inference)" },
    space: "Unchanged",
    equations: [
      "L2: $L + \\tfrac\\lambda2\\|w\\|^2$ ⇒ $w \\leftarrow (1 - \\eta\\lambda) w - \\eta \\nabla L$",
      "L1: $L + \\lambda\\|w\\|_1$ (sparse weights)",
      "Inverted dropout: $h \\leftarrow h \\cdot m / (1-p)$, $m \\sim \\text{Bernoulli}(1-p)$",
      "Early stopping: keep the weights with the best validation loss",
    ],
    hyperparams: [
      { name: "λ (weight decay)", effect: "1e-5 to 1e-2 typical; too high underfits." },
      { name: "Dropout p", effect: "0.1–0.5 on dense layers; lower in convolutional layers; usually off in small models." },
      { name: "Patience", effect: "How many epochs without validation improvement before stopping." },
    ],
    assumptions: ["You have a held-out validation set to tune against"],
    failureModes: ["Too much regularisation underfits", "Tuning on the test set leaks it", "Dropout + batch norm interact badly if placed carelessly"],
    useWhen: ["Training loss ≪ validation loss", "Small datasets or very large models"],
    avoidWhen: ["The model already underfits (add capacity instead)"],
  },
  interview: [
    { level: "basic", q: "How do you recognise overfitting?", a: "Training loss keeps falling while validation loss stops falling and starts rising; the gap between them grows." },
    { level: "basic", q: "L1 vs L2 regularisation?", a: "L2 shrinks all weights smoothly toward zero (and has a closed form for linear models). L1's constant-size pull drives many weights exactly to zero, so it selects features." },
    { level: "intermediate", q: "How does dropout work, and what changes at test time?", a: "During training each unit is zeroed with probability p, so the network can't rely on any single unit; it approximates averaging many thinned networks. With inverted dropout, surviving activations are scaled by 1/(1−p) during training so nothing changes at inference, where dropout is simply off." },
    { level: "intermediate", q: "Why is early stopping a regulariser?", a: "Training starts from small weights and grows complexity over time. Stopping at the validation optimum limits how far the weights can travel, roughly like an L2 penalty whose strength shrinks with training time." },
    { level: "advanced", q: "What is double descent?", a: "As model size (or training time) grows past the point where it can just interpolate the training data, test error can fall again. It shows the classic U-shaped bias-variance curve isn't the whole story for heavily over-parameterised models." },
  ],
});
