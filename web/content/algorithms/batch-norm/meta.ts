import { defineAlgorithm } from "@/lib/content/types";

export default defineAlgorithm({
  slug: "batch-norm",
  title: "Batch Normalization",
  family: "nn-fundamentals",
  summary: "Re-centre and re-scale every layer's inputs using the current mini-batch's statistics, then let the network learn its own scale and shift.",
  tags: ["normalization", "BatchNorm", "LayerNorm", "training stability", "internal covariate shift"],
  prereqs: ["mlp-backprop", "weight-init"],
  related: ["weight-init", "regularization", "transformer", "resnet"],
  task: "concept",
  compute: "live",
  status: "rough",
  scenes: [{ id: "Renormalize", title: "Every layer's activations pulled back to mean 0, spread 1" }],
  cheatsheet: {
    time: { train: "$O(B \\cdot d)$ per layer", predict: "$O(d)$ (uses stored statistics)" },
    space: "$O(d)$: γ, β and running mean/variance",
    equations: [
      "$\\mu_B = \\frac1B\\sum_i x_i$, $\\sigma_B^2 = \\frac1B\\sum_i (x_i - \\mu_B)^2$",
      "$\\hat x = (x - \\mu_B)/\\sqrt{\\sigma_B^2 + \\epsilon}$, $y = \\gamma \\hat x + \\beta$",
      "Inference: $\\mu, \\sigma^2$ from running averages",
      "LayerNorm: same, but over features of one sample",
    ],
    hyperparams: [
      { name: "Batch size", effect: "Small batches give noisy statistics; below ~16 consider GroupNorm or LayerNorm." },
      { name: "Momentum", effect: "How fast the running mean/variance used at inference track the batch statistics." },
      { name: "Placement", effect: "Usually after the linear/conv layer, before the activation." },
    ],
    assumptions: ["Mini-batches are reasonably large and i.i.d."],
    failureModes: ["Train/eval mismatch if you forget model.eval() or running stats are stale", "Tiny or correlated batches give poor statistics", "Awkward for RNNs and variable-length sequences (use LayerNorm)"],
    useWhen: ["Deep CNNs with decent batch sizes", "To allow higher learning rates and reduce sensitivity to init"],
    avoidWhen: ["Transformers and RNNs (LayerNorm)", "Batch size 1–4 (GroupNorm)"],
  },
  interview: [
    { level: "basic", q: "What does batch norm compute?", a: "For each feature, subtract the mini-batch mean and divide by the mini-batch standard deviation, then apply a learned scale γ and shift β so the network can undo the normalisation if useful." },
    { level: "basic", q: "How does batch norm behave at inference time?", a: "It uses running averages of mean and variance collected during training instead of batch statistics, so a single example gives a deterministic output. Forgetting to switch to eval mode is a classic bug." },
    { level: "intermediate", q: "Why does batch norm help training?", a: "It keeps each layer's input distribution stable, which smooths the loss landscape, tolerates higher learning rates and makes training much less sensitive to initialisation. The original 'internal covariate shift' explanation is debated; the smoothing effect is better supported." },
    { level: "intermediate", q: "Why does batch norm regularise a little?", a: "Each example is normalised with statistics from whichever other examples share its batch, which adds noise to activations during training, somewhat like dropout." },
    { level: "advanced", q: "BatchNorm vs LayerNorm?", a: "BatchNorm normalises each feature across the batch; LayerNorm normalises across features within each example. LayerNorm doesn't depend on batch size or sequence length and behaves the same in training and inference, which is why Transformers use it." },
  ],
});
