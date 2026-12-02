import { defineLosses } from "@/lib/content/types";

export default defineLosses({
  intro:
    "A CNN image classifier ends in a softmax over $K$ classes and is trained with **cross-entropy** on the logits. Variants of that loss reshape the gradient: label smoothing stops the network chasing infinite confidence, focal loss shifts attention to hard examples. Evaluation then splits into accuracy-style metrics (top-1, top-5, per-class recall) and probability metrics (NLL, calibration).",
  tryThis:
    "Make *cat* the true class and push its logit to 6: cross-entropy and its gradient fall toward 0, label smoothing levels off above 0, and focal goes silent much sooner. Then in the eval-set panel set T = 0.5 (overconfident) and press **Fit T**: NLL and ECE drop, accuracy doesn't move.",
  groups: [
    {
      title: "Training losses",
      kind: "objective",
      blurb: "All act on the logits $z$ through $p = \\operatorname{softmax}(z)$; $y$ is the true class.",
      entries: [
        {
          id: "cross-entropy",
          name: "Softmax cross-entropy",
          formula: "$-\\log p_y,\\ \\ \\partial L/\\partial z_k = p_k - \\mathbb 1[k = y]$",
          what: "Negative log-likelihood of the true class. Its gradient is prediction minus one-hot target: large when confidently wrong, small when right.",
          pros: ["The standard choice; matches maximum likelihood", "Well-behaved gradients through softmax", "Probabilities are calibrated at the optimum (in theory)"],
          cons: ["Modern deep nets end up overconfident in practice", "Noisy labels cost a lot"],
          standard: true,
        },
        {
          id: "label-smoothing",
          name: "Label smoothing",
          formula: "$-\\sum_k \\big((1-\\varepsilon)\\mathbb 1[k=y] + \\tfrac{\\varepsilon}{K}\\big)\\log p_k$",
          what: "Cross-entropy against a target that keeps $\\varepsilon$ of the mass spread over all classes. Used in Inception-v3 and most ImageNet recipes ($\\varepsilon = 0.1$).",
          pros: ["Limits the logit gap, so less overconfidence and often better accuracy", "One line in PyTorch (`label_smoothing=0.1`)"],
          cons: ["Erases similarity information, which hurts knowledge distillation from the model", "The loss can't reach 0, which confuses \"is it still learning?\" checks"],
        },
        {
          id: "focal-cnn",
          name: "Focal loss",
          formula: "$-(1 - p_y)^\\gamma \\log p_y$",
          what: "Cross-entropy scaled down for well-classified examples. Introduced for dense detection (RetinaNet), where thousands of easy background boxes swamp the few objects.",
          pros: ["Handles extreme foreground/background imbalance", "Improves calibration in some studies"],
          cons: ["Extra hyperparameter $\\gamma$", "Rarely helps ordinary balanced classification"],
        },
        {
          id: "class-weighted-ce",
          name: "Class-weighted cross-entropy",
          formula: "$-w_y \\log p_y$",
          what: "Re-weights rare classes (e.g. inverse frequency) so they contribute more gradient.",
          pros: ["Simple fix for long-tailed datasets", "Raises minority-class recall"],
          cons: ["Biases probabilities away from true frequencies", "Large weights make training noisy"],
        },
        {
          id: "multiclass-hinge",
          name: "Multiclass hinge (Crammer–Singer)",
          formula: "$\\max\\big(0,\\ 1 + \\max_{k \\ne y} z_k - z_y\\big)$",
          what: "The SVM loss: the true class must beat the best wrong class by a margin of 1; after that, zero gradient.",
          pros: ["Stops pushing once the margin is met", "Robust to outliers"],
          cons: ["No probabilities", "Usually slightly worse than cross-entropy for deep nets"],
        },
      ],
    },
    {
      title: "Evaluation metrics",
      kind: "metric",
      entries: [
        {
          id: "top1",
          name: "Top-1 / top-5 accuracy",
          formula: "$\\frac1n\\sum_i \\mathbb 1[y_i \\in \\text{top-}k(p_i)]$",
          what: "Fraction of images whose true class is the highest (or among the 5 highest) predictions. ImageNet reports both because many classes are near-duplicates.",
          pros: ["Easy to read and compare across papers", "Top-5 forgives ambiguous labels"],
          cons: ["Blind to confidence", "Hides poor performance on rare classes"],
          standard: true,
        },
        {
          id: "per-class-recall",
          name: "Per-class recall / macro F1 / confusion matrix",
          formula: "$\\text{recall}_c = \\frac{TP_c}{TP_c + FN_c}$, macro = mean over $c$",
          what: "Accuracy per class and which classes get confused with which. Macro-averaging weighs every class equally, unlike overall accuracy.",
          pros: ["Reveals failing minority classes", "The confusion matrix points to the data to fix"],
          cons: ["Noisy for classes with few examples"],
        },
        {
          id: "nll-cnn",
          name: "Test NLL (cross-entropy)",
          formula: "$-\\frac1n\\sum_i \\log p_{i, y_i}$",
          what: "The training loss evaluated on held-out data. It rises when the model becomes overconfident even if accuracy holds, a common late-training pattern.",
          pros: ["Sensitive to confidence and calibration", "The quantity temperature scaling minimises"],
          cons: ["Unbounded; a few confident mistakes dominate"],
        },
        {
          id: "ece-cnn",
          name: "Expected calibration error",
          formula: "$\\sum_b \\frac{n_b}{n}\\big|\\text{acc}(b) - \\text{conf}(b)\\big|$",
          what: "Bins predictions by top confidence and compares with accuracy. Guo et al. (2017) showed modern CNNs are overconfident and fixed most of it with a single temperature.",
          pros: ["Directly measures over- or under-confidence", "Pairs with the reliability diagram"],
          cons: ["Depends on the binning; only looks at the top class"],
        },
      ],
    },
  ],
});
