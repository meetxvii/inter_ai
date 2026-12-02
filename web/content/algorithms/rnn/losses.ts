import { defineLosses } from "@/lib/content/types";

export default defineLosses({
  intro:
    "An RNN emits a prediction at every time step, so its loss is a **sum of per-step losses** through time: usually cross-entropy on the next token, trained with teacher forcing and backpropagation through time. How you reduce those per-step losses (sum or mean, masked or not) changes the gradient scale and what the reported number means. Perplexity and bits per character are the same loss, rescaled.",
  tryThis:
    "Step **Context** from 0 to 4 characters: the per-character bars shrink wherever the next letter is predictable from what came before (\"t-h-**e**\"), and perplexity falls. Then turn on padding: the unmasked mean drops even though the model got no better.",
  groups: [
    {
      title: "Sequence losses",
      kind: "objective",
      blurb: "$\\ell_t = -\\log p_\\theta(x_{t+1} \\mid x_{\\le t})$ is the per-step cross-entropy.",
      entries: [
        {
          id: "seq-ce-mean",
          name: "Per-token cross-entropy, masked mean",
          formula: "$\\dfrac{\\sum_t m_t\\,\\ell_t}{\\sum_t m_t}$",
          what: "Average over real tokens only ($m_t = 0$ on padding). The standard for language modelling (`ignore_index` in PyTorch).",
          pros: ["Comparable across sequence lengths", "Equals the log of perplexity"],
          cons: ["Long and short sequences count per token, so long ones dominate a batch"],
          standard: true,
        },
        {
          id: "seq-ce-sum",
          name: "Summed sequence loss",
          formula: "$\\sum_t \\ell_t = -\\log p_\\theta(x_{1:T})$",
          what: "The negative log-likelihood of the whole sequence. Gradients grow with sequence length, so the learning rate must account for $T$.",
          pros: ["Exactly the sequence log-likelihood (needed for scoring and beam search)"],
          cons: ["Scale depends on $T$; unstable with variable lengths"],
        },
        {
          id: "padding-unmasked",
          name: "Mean including padding (a bug)",
          formula: "$\\frac1{T_{\\text{pad}}}\\sum_{t \\le T_{\\text{pad}}} \\ell_t$",
          what: "Padding tokens are trivially predictable, so averaging over them makes the loss look better and dilutes the gradient from real tokens.",
          pros: ["None; included because it's a common mistake"],
          cons: ["Misleadingly low loss", "Weaker learning signal from real tokens"],
        },
        {
          id: "tbptt",
          name: "Truncated BPTT",
          formula: "$\\nabla \\sum_{t=k}^{k+K} \\ell_t$, gradients stopped after $K$ steps",
          what: "Backpropagate through only the last $K$ steps of a long stream (carrying the hidden state forward). Same loss, approximate gradient.",
          pros: ["Bounded memory and compute per update"],
          cons: ["Can't learn dependencies longer than $K$ from the gradient"],
        },
        {
          id: "seq-mse",
          name: "Per-step MSE (sequence regression)",
          formula: "$\\frac1T\\sum_t \\lVert y_t - \\hat y_t \\rVert^2$",
          what: "For real-valued outputs (signals, forecasts). Same summation-through-time structure, different per-step loss.",
          pros: ["Natural for continuous targets"],
          cons: ["Sensitive to spikes and outliers"],
        },
      ],
    },
    {
      title: "Evaluation metrics",
      kind: "metric",
      entries: [
        {
          id: "perplexity-rnn",
          name: "Perplexity",
          formula: "$\\exp\\big(\\frac1T \\sum_t \\ell_t\\big)$",
          what: "Effective branching factor: a perplexity of 5 means the model is as unsure as a uniform choice among 5 tokens.",
          pros: ["Intuitive; standard for language models"],
          cons: ["Only comparable with the same vocabulary or tokenizer"],
          standard: true,
        },
        {
          id: "bpc",
          name: "Bits per character",
          formula: "$\\frac{1}{T \\ln 2}\\sum_t \\ell_t$",
          what: "The loss in base 2 per character: how many bits an ideal compressor using the model would need per character.",
          pros: ["Tokenizer-independent at the character level", "Links directly to compression"],
          cons: ["Only for character-level models"],
        },
        {
          id: "token-accuracy",
          name: "Next-token accuracy",
          formula: "$\\frac1T\\sum_t \\mathbb 1[\\arg\\max p_t = x_{t+1}]$",
          what: "How often the single most likely next token is right.",
          pros: ["Easy to read"],
          cons: ["Ignores how much probability went to the right answer", "Low even for good language models (text is genuinely uncertain)"],
        },
      ],
    },
  ],
});
