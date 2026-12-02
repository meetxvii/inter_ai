import { defineAlgorithm } from "@/lib/content/types";

export default defineAlgorithm({
  slug: "weight-init",
  title: "Weight Initialization",
  family: "nn-fundamentals",
  summary: "Choose the starting weights' scale so signals neither vanish nor explode as they pass through many layers.",
  tags: ["Xavier", "Glorot", "He", "Kaiming", "symmetry breaking", "vanishing gradients"],
  prereqs: ["mlp-backprop", "activation-functions"],
  related: ["batch-norm", "activation-functions", "resnet"],
  task: "concept",
  compute: "live",
  status: "rough",
  scenes: [{ id: "SignalScale", title: "Too small, too big, just right: the signal through twelve layers" }],
  cheatsheet: {
    time: { train: "$O(P)$ once", predict: "n/a" },
    space: "n/a",
    equations: [
      "$\\operatorname{Var}(z_l) = n_{l-1}\\operatorname{Var}(W)\\operatorname{Var}(h_{l-1})$",
      "Xavier: $\\operatorname{Var}(W) = 1/n_{in}$ (or $2/(n_{in}+n_{out})$)",
      "He: $\\operatorname{Var}(W) = 2/n_{in}$ (ReLU zeroes half the signal)",
    ],
    hyperparams: [
      { name: "Scheme", effect: "He for ReLU-family, Xavier for tanh/sigmoid/linear." },
      { name: "Mode", effect: "fan_in preserves the forward signal, fan_out the backward gradient." },
      { name: "Residual branches", effect: "Scale down (or zero) the last layer of each block so deep residual nets start near identity." },
    ],
    assumptions: ["Inputs are standardised", "Activations roughly centred (or the gain accounts for it)"],
    failureModes: ["All-zero weights: every unit learns the same thing", "Too large: activations saturate or explode", "Too small: signals and gradients vanish"],
    useWhen: ["Always: the frameworks' defaults are already Kaiming/Xavier variants"],
    avoidWhen: ["Copying an init scheme across activations without the matching gain"],
  },
  interview: [
    { level: "basic", q: "Why not initialise all weights to zero?", a: "Every hidden unit then computes the same output and gets the same gradient, so they stay identical forever (symmetry). Random init breaks the symmetry; zeros are fine for biases." },
    { level: "basic", q: "What goes wrong with weights that are too large or too small?", a: "Each layer multiplies the signal's scale by roughly $n \\cdot \\operatorname{Var}(W)$. Above 1 it explodes (or saturates tanh/sigmoid), below 1 it shrinks toward zero; over many layers either effect compounds exponentially, and gradients do the same on the way back." },
    { level: "intermediate", q: "Where does Xavier's 1/n come from?", a: "For a linear layer, $\\operatorname{Var}(z) = n\\,\\operatorname{Var}(W)\\operatorname{Var}(h)$. Keeping the variance constant layer to layer requires $\\operatorname{Var}(W) = 1/n$. Glorot averaged fan-in and fan-out to balance forward and backward." },
    { level: "intermediate", q: "Why does He init use 2/n?", a: "ReLU zeroes the negative half of its inputs, halving the variance passed on. Doubling the weight variance compensates." },
    { level: "advanced", q: "Does batch normalisation make initialisation irrelevant?", a: "Mostly for the forward scale: BN re-standardises every layer. But init still matters for symmetry breaking, for unnormalised parts (embeddings, final layers), and for residual nets, where starting each block near identity helps very deep training." },
  ],
});
