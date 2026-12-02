import { defineLosses } from "@/lib/content/types";

export default defineLosses({
  intro:
    "Batch norm doesn't add a loss term; it changes the loss **landscape** and how the loss is **computed**. During training each example's output depends on the other examples in its mini-batch (batch statistics); at evaluation it uses running averages. So a BN network has two losses, train-mode and eval-mode, and their gap is a metric worth watching. Its main practical effect shows in the learning-rate range where the loss still goes down.",
  tryThis:
    "Pick batch 16 and learning rate 3: the plain network's loss sticks at about 0.69 (chance) while the BN network still trains. Then switch to batch 4: BN's **train-mode** loss sits well above its **eval-mode** loss, because statistics from 4 examples are noisy.",
  groups: [
    {
      title: "How BN changes the training objective",
      kind: "objective",
      entries: [
        {
          id: "train-mode-loss",
          name: "Train-mode loss (batch statistics)",
          formula: "$\\frac1B\\sum_{i \\in \\mathcal B} L\\big(f(x_i;\\ \\mu_{\\mathcal B}, \\sigma_{\\mathcal B}),\\ y_i\\big)$",
          what: "Each pre-activation is normalised with the current mini-batch's mean and variance, and gradients flow through those statistics too. The loss you minimise is therefore a noisy, batch-dependent version of the true loss.",
          pros: ["Batch noise acts as a regulariser", "Gradients through $\\mu, \\sigma$ stop updates from simply rescaling activations"],
          cons: ["An example's prediction depends on its batch-mates", "Breaks down with tiny or non-i.i.d. batches"],
          standard: true,
        },
        {
          id: "eval-mode-loss",
          name: "Eval-mode loss (running statistics)",
          formula: "$\\hat\\mu \\leftarrow (1-m)\\hat\\mu + m\\,\\mu_{\\mathcal B}$ ,  $L(f(x;\\ \\hat\\mu, \\hat\\sigma), y)$",
          what: "At test time BN uses exponential moving averages of the batch statistics, so each output depends only on its own input. This is the model you actually ship.",
          pros: ["Deterministic, batch-independent predictions"],
          cons: ["Can disagree with train mode (small batches, distribution shift, forgetting `model.eval()`)"],
        },
        {
          id: "smoother-landscape",
          name: "Smoother loss landscape",
          formula: "smaller $\\lVert \\nabla L \\rVert$ and gradient Lipschitz constant $\\beta$",
          what: "Santurkar et al. (2018) argue BN helps mainly by making the loss and its gradients more Lipschitz, not by reducing \"internal covariate shift\". Larger stable learning rates follow.",
          pros: ["Higher learning rates, faster training", "Less sensitive to initialisation scale"],
          cons: ["The mechanism is still debated"],
        },
        {
          id: "scale-invariance",
          name: "Scale invariance of the weights",
          formula: "$L(\\alpha W) = L(W)$ for weights feeding a BN layer",
          what: "Scaling the weights before BN changes nothing in the forward pass, so weight decay on them acts as an effective learning-rate schedule rather than a classic penalty.",
          pros: ["Explains why weight decay and BN interact"],
          cons: ["Makes \"the weight norm\" meaningless as a capacity measure"],
        },
      ],
    },
    {
      title: "Metrics to watch",
      kind: "metric",
      entries: [
        {
          id: "train-eval-gap",
          name: "Train-mode vs eval-mode loss gap",
          formula: "$L_{\\text{train mode}} - L_{\\text{eval mode}}$ on the same data",
          what: "A large gap points to noisy batch statistics (batch too small), stale running averages (momentum), or a train/test distribution shift.",
          pros: ["Diagnoses BN-specific bugs", "Tells you when to use GroupNorm/LayerNorm instead"],
          cons: ["Needs both modes evaluated on the same data"],
          standard: true,
        },
        {
          id: "max-stable-lr",
          name: "Largest stable learning rate",
          formula: "$\\max\\{\\eta : L \\text{ still decreases}\\}$",
          what: "A learning-rate sweep shows BN's main practical benefit: the range of rates that train at all is wider.",
          pros: ["One sweep shows it clearly"],
          cons: ["Costs one run per rate"],
        },
        {
          id: "loss-curve-bn",
          name: "Loss vs epochs",
          formula: "$L(t)$",
          what: "BN networks typically reach a given loss in fewer epochs, especially deep ones.",
          pros: ["The basic speed comparison"],
          cons: ["Compare at each setup's best learning rate"],
        },
        {
          id: "test-accuracy-bn",
          name: "Test accuracy (eval mode)",
          formula: "$\\text{acc}$ with running statistics",
          what: "What deployment sees. Evaluate in eval mode, or predictions will depend on the test batch.",
          pros: ["The number that matters"],
          cons: ["Hides whether gains came from speed or from regularisation"],
        },
      ],
    },
  ],
});
