import { defineAlgorithm } from "@/lib/content/types";

export default defineAlgorithm({
  slug: "resnet",
  title: "Residual Networks",
  family: "deep-architectures",
  summary: "Add each block's input back to its output, so a block only has to learn a correction, and signals and gradients get a straight path through very deep stacks.",
  tags: ["skip connections", "residual", "ResNet", "vanishing gradients", "deep networks", "identity mapping"],
  prereqs: ["cnn", "activation-functions"],
  related: ["batch-norm", "transformer", "weight-init"],
  task: "concept",
  compute: "live",
  status: "rough",
  scenes: [{ id: "Shortcut", title: "The gradient takes the shortcut" }],
  cheatsheet: {
    time: { train: "Same as the plain network (the addition is free)", predict: "same" },
    space: "Same, plus a projection when shapes change",
    equations: [
      "$x_{l+1} = x_l + F(x_l; W_l)$",
      "$\\frac{\\partial L}{\\partial x_l} = \\frac{\\partial L}{\\partial x_L}\\Big(I + \\frac{\\partial}{\\partial x_l}\\sum_{k=l}^{L-1} F(x_k)\\Big)$",
      "Projection shortcut when dims change: $x_{l+1} = W_s x_l + F(x_l)$",
    ],
    hyperparams: [
      { name: "Block design", effect: "Basic (two 3×3 convs) or bottleneck (1×1, 3×3, 1×1) for deep variants." },
      { name: "Pre-activation", effect: "BN → ReLU → conv inside the branch keeps the shortcut a pure identity (trains deeper)." },
      { name: "Zero-init the last BN γ", effect: "Each block starts as the identity; helps very deep training." },
    ],
    assumptions: ["Block input and output shapes match (or use a projection)"],
    failureModes: ["Shape mismatches need projections or padding", "Very deep residual stacks can still grow activations without normalisation"],
    useWhen: ["Any deep network: CNNs, Transformers, MLP-Mixers all use residuals"],
    avoidWhen: ["Very shallow models, where they add little"],
  },
  interview: [
    { level: "basic", q: "What problem did ResNets solve?", a: "Degradation: beyond ~20 layers, plain deeper networks got *higher training error* than shallower ones, even with batch norm. Optimisation, not overfitting, was the problem. Residual connections let 152-layer networks train better than 34-layer ones." },
    { level: "basic", q: "What is a residual block?", a: "Output = input + F(input), where F is a small stack of layers. The block learns a correction to the identity rather than a whole new mapping, so 'do nothing' is easy to represent." },
    { level: "intermediate", q: "Why do skip connections help gradients?", a: "The derivative of x + F(x) is I + F'(x): the identity term carries the gradient straight back through every block, so it can't vanish through the product of many small Jacobians." },
    { level: "intermediate", q: "What happens when the shapes don't match?", a: "Use a projection shortcut (a 1×1 convolution with stride) to match channels and resolution, or pad with zeros." },
    { level: "advanced", q: "Where else do residual connections appear?", a: "Everywhere deep: every Transformer sub-layer is wrapped in a residual connection, as are U-Nets (long skips), DenseNets (concatenation instead of addition) and diffusion model backbones." },
  ],
});
