import { defineLosses } from "@/lib/content/types";

export default defineLosses({
  intro:
    "An embedding is only as good as the loss that says which things should be close. Word2vec's **skip-gram with negative sampling** gets similarity from co-occurrence; metric-learning losses (contrastive, triplet, InfoNCE) get it from labelled or augmented pairs. They agree that positives should be close and negatives far, but disagree on *how*: absolute distances, relative rankings, or a softmax over candidates.",
  tryThis:
    "Compare **Contrastive** with **Triplet**: contrastive pulls every same-topic pair to distance 0, so topics collapse to points (silhouette 1.0), while triplet stops once each positive beats each negative by the margin and leaves clusters spread out (lowest uniformity). Lower InfoNCE's τ to sharpen its softmax.",
  groups: [
    {
      title: "Training losses",
      kind: "objective",
      blurb: "$d$ = distance, $s$ = cosine similarity, $(a, p, n)$ = anchor, positive, negative.",
      entries: [
        {
          id: "sgns",
          name: "Skip-gram with negative sampling",
          formula: "$-\\log\\sigma(u_c^\\top v_w) - \\sum_{k=1}^{K} \\log\\sigma(-u_{n_k}^\\top v_w)$",
          what: "Word2vec's objective: score real (word, context) pairs high and $K$ random noise words low. It implicitly factorises a shifted PMI matrix (Levy & Goldberg, 2014). This module's playground trains it.",
          pros: ["Needs only raw text", "Cheap: $K$ negatives instead of a full softmax over the vocabulary"],
          cons: ["Similarity means \"used in similar contexts\", so antonyms end up close", "Frequent words dominate unless subsampled"],
          standard: true,
        },
        {
          id: "contrastive-pairs",
          name: "Contrastive (pairwise) loss",
          formula: "$y\\,d^2 + (1-y)\\max(0,\\ m - d)^2$",
          what: "Positive pairs are pulled to distance 0; negative pairs are pushed until they are at least $m$ apart (Hadsell, Chopra & LeCun, 2006).",
          pros: ["Simple; works with pair labels only"],
          cons: ["Forcing positives to exactly 0 collapses within-class variation", "Absolute margin depends on the embedding scale"],
        },
        {
          id: "triplet",
          name: "Triplet loss",
          formula: "$\\max\\big(0,\\ d(a,p)^2 - d(a,n)^2 + m\\big)$",
          what: "Only relative order matters: each positive must be closer than each negative by $m$. Used by FaceNet.",
          pros: ["Preserves within-class spread", "Directly optimises retrieval ranking"],
          cons: ["Most triplets are easy (zero loss), so hard-negative mining is needed", "$O(n^3)$ possible triplets"],
        },
        {
          id: "infonce",
          name: "InfoNCE / NT-Xent",
          formula: "$-\\log \\dfrac{e^{s(a,p)/\\tau}}{\\sum_{k \\ne a} e^{s(a,k)/\\tau}}$",
          what: "A softmax classification of the positive among all candidates in the batch. Core of SimCLR, CLIP and MoCo; a lower bound on mutual information.",
          pros: ["Uses every other batch item as a negative", "Temperature $\\tau$ controls how hard negatives are weighted"],
          cons: ["Needs large batches or memory banks for many negatives", "Sensitive to $\\tau$; false negatives in the batch hurt"],
        },
        {
          id: "cosine-embedding",
          name: "Cosine embedding loss",
          formula: "$y\\,(1 - s) + (1-y)\\max(0,\\ s - \\text{margin})$",
          what: "Pairwise loss on angles only (`CosineEmbeddingLoss`). Vector length is free.",
          pros: ["Scale-invariant; matches cosine retrieval"],
          cons: ["Norms carry no meaning, and can drift"],
        },
      ],
    },
    {
      title: "Evaluation metrics",
      kind: "metric",
      entries: [
        {
          id: "recall-at-k",
          name: "Recall@k / precision@k",
          formula: "$\\frac1n\\sum_a \\mathbb 1[\\text{a positive is in the top-}k\\text{ neighbours of } a]$",
          what: "Retrieval quality: is something relevant among the $k$ nearest neighbours?",
          pros: ["Matches how embeddings are used (search, recommendations)"],
          cons: ["Ignores the order within the top $k$"],
          standard: true,
        },
        {
          id: "mrr-map",
          name: "MRR / mAP / NDCG",
          formula: "$\\text{MRR} = \\frac1n\\sum_a \\frac{1}{\\text{rank of first positive}}$",
          what: "Rank-aware retrieval metrics: they reward putting relevant items first.",
          pros: ["Sensitive to ranking order"],
          cons: ["Need relevance labels for many items"],
        },
        {
          id: "alignment-uniformity",
          name: "Alignment and uniformity",
          formula: "$\\mathbb E\\lVert f(a) - f(p)\\rVert^2$ ,  $\\log \\mathbb E\\, e^{-2\\lVert f(x) - f(y)\\rVert^2}$",
          what: "Wang & Isola (2020): good contrastive embeddings put positives close (alignment ↓) and spread all points over the sphere (uniformity ↓).",
          pros: ["Label-light diagnostics", "Explain what InfoNCE optimises"],
          cons: ["Two numbers to trade off, not one score"],
        },
        {
          id: "word-similarity",
          name: "Word similarity / analogy benchmarks",
          formula: "Spearman $\\rho$(cosine, human score) ;  $\\arg\\max_w \\cos(w,\\ b - a + c)$",
          what: "Intrinsic evaluations for word vectors: correlation with human similarity ratings (SimLex, WordSim) and analogy accuracy (king − man + woman).",
          pros: ["Quick, standard comparisons"],
          cons: ["Correlate weakly with downstream task performance"],
        },
      ],
    },
  ],
});
