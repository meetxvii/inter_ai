# LLM Decoding & Sampling: design brief

Confirmed by the user on 2026-12-09 together with the other four L1 briefs. Cheat sheet, Q&A, MCQs and snippets are drafts awaiting review.

- **Playground**: a toy bigram language model (13 words, trained on a tiny corpus) writes text one token per step. A bar chart shows the next-token distribution twice: the model's own probabilities (light) and what the sampler leaves to choose from after temperature, top-k and top-p (dark). Stats: tokens, surprise (bits/token), perplexity.
- **Controls**: temperature slider, top-k, top-p, greedy toggle, seed.
- **Step granularity**: one token per step.
- **Explainer video (~65 s, three scenes)**: TemperatureBars, TopKTopP, GreedyLoops.
- **Loss lab**: the "loss" is the decoding rule. Six rules (greedy, T=0.5, T=1, T=2, top-k 3, top-p 0.8), 30 seeds × 24 tokens each; metrics: perplexity, distinct bigrams, repeated 3-grams, with three samples per rule. Headline numbers are pinned in `labdata.test.ts`.
- **Math depth**: the temperature softmax, the top-p set definition and perplexity.
- **Interview focus**: greedy vs sampling, temperature, top-k vs top-p, why perplexity misleads, temperature 0 non-determinism, beam search, self-consistency, min-p.
