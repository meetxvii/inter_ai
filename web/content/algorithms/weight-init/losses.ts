import { defineLosses } from "@/lib/content/types";

export default defineLosses({
  intro:
    "Initialisation doesn't change which loss you train on, but it decides **where on that loss you start**. A good init gives near-uniform predictions, so a $K$-class cross-entropy starts at about $\\log K$, with activations and gradients that keep their scale through depth. Bad inits start far above $\\log K$ (confident nonsense), or exactly at it but with every unit identical (zero init).",
  tryThis:
    "Use ReLU: *too large* starts with a cross-entropy of about 35 at depth 1 and millions by depth 10, against $\\log 10 \\approx 2.30$ for a uniform guess, while Xavier and He stay close to it. Then look at *all zeros*: its loss is exactly $\\log K$, a perfect-looking start, but the **Distinct units** column shows every hidden unit is a copy, and training can never separate them.",
  groups: [
    {
      title: "Initialisation schemes (and the loss they start you at)",
      kind: "objective",
      blurb: "Weights $W_{ij} \\sim \\mathcal N(0, \\sigma^2)$ with fan-in $n$; biases 0.",
      entries: [
        {
          id: "xavier",
          name: "Xavier / Glorot",
          formula: "$\\sigma^2 = \\frac{1}{n}$  (or $\\frac{2}{n_{\\text{in}} + n_{\\text{out}}}$)",
          what: "Keeps the variance of activations and gradients roughly constant through linear or tanh layers.",
          pros: ["Stable signal for tanh / sigmoid nets", "Initial loss close to $\\log K$"],
          cons: ["Too small for ReLU: activations shrink by about half per layer"],
          standard: true,
        },
        {
          id: "he",
          name: "He / Kaiming",
          formula: "$\\sigma^2 = \\frac{2}{n}$",
          what: "Doubles Xavier's variance to make up for ReLU zeroing half its inputs.",
          pros: ["The default for ReLU-family networks", "Trains very deep nets from scratch"],
          cons: ["Too large for tanh: pushes units into saturation"],
        },
        {
          id: "too-large",
          name: "Too large (e.g. σ = 1)",
          formula: "$\\sigma^2 \\gg 1/n$",
          what: "Activations grow layer by layer (ReLU) or saturate (tanh). Output logits are huge, so softmax is confidently wrong on most examples and the initial loss is far above $\\log K$.",
          pros: ["None in practice; a useful failure to recognise"],
          cons: ["Exploding activations and gradients, NaNs", "Saturated tanh units pass no gradient"],
        },
        {
          id: "too-small",
          name: "Too small (e.g. σ = 0.01)",
          formula: "$\\sigma^2 \\ll 1/n$",
          what: "Signals shrink toward zero with depth. The initial loss looks fine ($\\approx \\log K$) because the logits are tiny, but the gradients vanish.",
          pros: ["Initial loss looks healthy"],
          cons: ["Vanishing gradients: deep layers barely learn"],
        },
        {
          id: "zeros",
          name: "All zeros (or any constant)",
          formula: "$W = 0$",
          what: "Every unit in a layer computes the same thing and receives the same gradient, so they stay identical forever: symmetry is never broken.",
          pros: ["Fine for biases, and for the last layer in some designs"],
          cons: ["A whole layer collapses to one effective unit"],
        },
      ],
    },
    {
      title: "Sanity metrics at initialisation",
      kind: "metric",
      entries: [
        {
          id: "initial-loss-logk",
          name: "Initial loss vs log K",
          formula: "$L_0 \\approx \\log K$",
          what: "With balanced classes and near-uniform predictions, cross-entropy should start near $\\log K$ (2.30 for 10 classes). Much higher means overconfident logits from a bad scale or a missing normalisation.",
          pros: ["Free check before step 1 (Karpathy's \"verify loss @ init\")", "Catches scale and double-softmax bugs"],
          cons: ["Passes for too-small and zero inits, which are still broken"],
          standard: true,
        },
        {
          id: "activation-std",
          name: "Activation std per layer",
          formula: "$\\operatorname{std}(h^{(l)})$ for $l = 1 \\dots L$",
          what: "Should stay roughly constant through depth. Shrinking means vanishing, growing means exploding.",
          pros: ["Shows exactly where the signal dies"],
          cons: ["Needs a forward hook per layer"],
        },
        {
          id: "gradient-ratio",
          name: "Gradient norm ratio, first / last layer",
          formula: "$\\lVert \\nabla_{W^{(1)}} L \\rVert / \\lVert \\nabla_{W^{(L)}} L \\rVert$",
          what: "Close to 1 means every layer learns at a similar rate; orders of magnitude below 1 means early layers are frozen.",
          pros: ["Directly predicts trainability"],
          cons: ["Changes once training starts"],
        },
        {
          id: "symmetry",
          name: "Distinct units",
          formula: "$\\#\\{\\text{units whose activations differ}\\}$",
          what: "Counts how many hidden units actually compute something different. Zero or constant init gives 1.",
          pros: ["The one check the initial loss misses for zero init"],
          cons: ["Rarely logged in practice"],
        },
      ],
    },
  ],
});
