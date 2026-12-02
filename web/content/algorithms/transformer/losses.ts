import { defineLosses } from "@/lib/content/types";

export default defineLosses({
  intro:
    "A Transformer language model is trained with **next-token cross-entropy**, averaged over every position in every sequence (with padding masked out). The original Transformer added label smoothing; evaluation reports the same quantity as **perplexity**, alongside task metrics such as BLEU for translation.",
  tryThis:
    "Push the logit of *mat* (the true next token) to 6 and compare cross-entropy with the label-smoothed version, which stops improving above 0. In the corpus panel, perplexity is $e^{\\text{NLL}}$: lower the model skill and watch perplexity rise toward the vocabulary size.",
  groups: [
    {
      title: "Training losses",
      kind: "objective",
      entries: [
        {
          id: "next-token-ce",
          name: "Next-token cross-entropy (teacher forcing)",
          formula: "$\\frac{1}{\\sum_t m_t}\\sum_t m_t\\,\\big(-\\log p_\\theta(x_t \\mid x_{<t})\\big)$",
          what: "Every position predicts its next token in parallel (causal mask), so one forward pass gives $T$ losses. The mask $m_t$ removes padding.",
          pros: ["Massively parallel training", "Directly maximises the likelihood of the data"],
          cons: ["Exposure bias: trained on true prefixes, generates from its own", "Treats all tokens equally, whether content words or punctuation"],
          standard: true,
        },
        {
          id: "label-smoothing-tf",
          name: "Label smoothing (ε = 0.1)",
          formula: "$(1-\\varepsilon)(-\\log p_y) + \\tfrac{\\varepsilon}{V}\\sum_v (-\\log p_v)$",
          what: "Used in *Attention Is All You Need*: it hurt perplexity but improved accuracy and BLEU.",
          pros: ["Less overconfident outputs, better BLEU"],
          cons: ["Perplexity gets worse by construction", "Interacts badly with distillation"],
        },
        {
          id: "masked-lm",
          name: "Masked-language-model loss",
          formula: "$-\\sum_{t \\in M} \\log p_\\theta(x_t \\mid x_{\\setminus M})$",
          what: "BERT-style encoders hide about 15% of tokens and predict only those, using context from both sides.",
          pros: ["Bidirectional context for understanding tasks"],
          cons: ["Learns from only the masked fraction of tokens", "Can't generate left to right directly"],
        },
        {
          id: "z-loss",
          name: "Auxiliary z-loss",
          formula: "$\\alpha\\,\\big(\\log \\textstyle\\sum_v e^{z_v}\\big)^2$",
          what: "Small penalty on the softmax normaliser used in large-scale training (PaLM) to keep logits from drifting and blowing up in low precision.",
          pros: ["Stabilises very large runs", "Cheap"],
          cons: ["Another coefficient; irrelevant for small models"],
        },
        {
          id: "preference-loss",
          name: "Preference losses (RLHF reward model, DPO)",
          formula: "$-\\log \\sigma\\big(\\beta[\\log\\tfrac{\\pi(y_w)}{\\pi_{\\text{ref}}(y_w)} - \\log\\tfrac{\\pi(y_l)}{\\pi_{\\text{ref}}(y_l)}]\\big)$",
          what: "After pre-training, models are tuned on pairs of preferred ($y_w$) and rejected ($y_l$) answers. DPO's loss, shown here, is a logistic loss on a log-ratio margin.",
          pros: ["Optimises for human preference rather than likelihood", "DPO needs no separate reward model"],
          cons: ["Can over-optimise and drift from the reference model", "Needs preference data"],
        },
      ],
    },
    {
      title: "Evaluation metrics",
      kind: "metric",
      entries: [
        {
          id: "perplexity",
          name: "Perplexity",
          formula: "$\\exp\\big(\\text{mean token NLL}\\big)$",
          what: "The effective number of equally likely choices per token. A uniform model over $V$ tokens has perplexity $V$.",
          pros: ["Direct readout of the training objective", "Intuitive scale"],
          cons: ["Depends on the tokenizer: not comparable across vocabularies", "Says little about usefulness for a task"],
          standard: true,
        },
        {
          id: "bits-per-byte",
          name: "Bits per byte / character",
          formula: "$\\dfrac{\\sum_t -\\log_2 p(x_t)}{\\#\\text{bytes}}$",
          what: "Normalises total log-loss by text length in bytes, so models with different tokenizers can be compared.",
          pros: ["Tokenizer-independent", "Links to compression"],
          cons: ["Less familiar than perplexity"],
        },
        {
          id: "bleu",
          name: "BLEU / ROUGE / chrF",
          formula: "$\\text{BP}\\cdot\\exp\\big(\\sum_n w_n \\log p_n\\big)$",
          what: "n-gram overlap between output and reference text. BLEU (precision-based) for translation, ROUGE (recall-based) for summarisation.",
          pros: ["Cheap, automatic, decades of comparability"],
          cons: ["Misses paraphrases and meaning", "Correlates weakly with human judgement at the top end"],
        },
        {
          id: "task-accuracy",
          name: "Task accuracy / pass@k / win rate",
          formula: "e.g. pass@k $= 1 - \\binom{n-c}{k}/\\binom{n}{k}$",
          what: "Downstream benchmarks: exact-match accuracy, unit-test pass rates for code, or pairwise win rates judged by humans or models.",
          pros: ["Measures what users care about"],
          cons: ["Benchmark contamination", "Judge-based metrics carry the judge's biases"],
        },
      ],
    },
  ],
});
