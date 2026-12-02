import { defineLosses } from "@/lib/content/types";

export default defineLosses({
  intro:
    "ResNets are trained with ordinary softmax cross-entropy; what residual connections change is how well that loss can be **optimised**. The degradation problem was a *training*-loss problem: plain 56-layer nets had higher training error than 20-layer ones. Modern ImageNet recipes add label smoothing and report top-1 and top-5 error.",
  tryThis:
    "Set the eval-set temperature to 0.4 to mimic an overconfident deep net: top-1 and top-5 don't move, but NLL and ECE get much worse. **Fit T** recovers them. In the logit panel, compare how label smoothing (ε = 0.1) keeps a gradient on the true class even once it clearly wins.",
  groups: [
    {
      title: "Training losses",
      kind: "objective",
      entries: [
        {
          id: "ce-resnet",
          name: "Softmax cross-entropy",
          formula: "$-\\log p_y$",
          what: "The original ResNet objective (with weight decay). Residual blocks make its gradient reach early layers, so very deep stacks keep improving training loss.",
          pros: ["Standard, stable, calibrated in principle"],
          cons: ["Deep ResNets become overconfident"],
          standard: true,
        },
        {
          id: "ls-resnet",
          name: "Label-smoothed cross-entropy",
          formula: "$(1-\\varepsilon)(-\\log p_y) + \\varepsilon \\cdot \\tfrac1K\\sum_k (-\\log p_k)$",
          what: "Part of the \"bag of tricks\" ResNet recipes (He et al., 2019) that gain about 0.5 to 1 points of top-1 accuracy. Keeps logits from growing without bound.",
          pros: ["Better accuracy and calibration in many recipes", "Free regulariser"],
          cons: ["Worse teacher for distillation", "Makes the penultimate features cluster tightly"],
        },
        {
          id: "mixup-loss",
          name: "Mixup / CutMix loss",
          formula: "$\\lambda\\,\\text{CE}(p, y_a) + (1-\\lambda)\\,\\text{CE}(p, y_b)$",
          what: "Train on blended images (mixup) or pasted patches (CutMix) against blended labels. A data-side change to the loss target used in modern ResNet training.",
          pros: ["Strong regularisation", "Better robustness and calibration"],
          cons: ["Needs longer training", "Training accuracy is no longer directly interpretable"],
        },
        {
          id: "deep-supervision",
          name: "Auxiliary / deep-supervision losses",
          formula: "$L = L_{\\text{final}} + \\sum_j \\alpha_j L_{\\text{aux}, j}$",
          what: "Extra classifier heads on intermediate layers (GoogLeNet) inject gradient into early layers. Residual connections made this largely unnecessary.",
          pros: ["Helps gradients reach early layers in plain deep nets"],
          cons: ["Extra heads and weights $\\alpha_j$ to tune", "Mostly obsolete with skip connections"],
        },
      ],
    },
    {
      title: "Evaluation metrics",
      kind: "metric",
      entries: [
        {
          id: "train-error-depth",
          name: "Training error vs depth",
          formula: "$\\text{err}_{\\text{train}}(L)$ for depth $L$",
          what: "The diagnostic that motivated ResNets: if a deeper plain net has *higher training* error, the problem is optimisation, not overfitting.",
          pros: ["Separates optimisation failure from overfitting"],
          cons: ["Needs several trained depths"],
          standard: true,
        },
        {
          id: "top5-error",
          name: "Top-1 / top-5 error",
          formula: "$1 - \\text{top-}k\\ \\text{accuracy}$",
          what: "ImageNet's headline numbers. ResNet-152 reached 3.57% top-5 error (ensemble) in ILSVRC 2015.",
          pros: ["Comparable across the literature"],
          cons: ["Ignores calibration and robustness"],
        },
        {
          id: "nll-ece-resnet",
          name: "NLL and calibration",
          formula: "$-\\overline{\\log p_y}$ ,  ECE",
          what: "Guo et al. (2017) found ResNets far more overconfident than older, shallower nets. Temperature scaling on a validation set fixes most of it.",
          pros: ["Catch overconfidence that error rates hide"],
          cons: ["ECE depends on binning"],
        },
        {
          id: "robust-accuracy",
          name: "Accuracy under shift (ImageNet-C, -R, …)",
          formula: "$\\text{acc}$ on corrupted or shifted test sets",
          what: "Accuracy on blurred, noisy or stylised images. Clean accuracy gains don't always carry over.",
          pros: ["Measures what deployment sees"],
          cons: ["Many benchmarks, no single number"],
        },
      ],
    },
  ],
});
