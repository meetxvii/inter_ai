# Tokenization (BPE): design brief

Briefs for the five L1 modules were proposed and confirmed by the user on 2026-12-09 ("build all five as proposed"). Cheat sheet, Q&A, MCQs and snippets are drafts awaiting review.

- **Playground**: BPE training one merge per step on a small corpus. Shows the corpus as tokens (count × word, newest merge outlined), the most frequent pairs (next merge in bold), vocabulary size and corpus length. A text box tokenises any text with the merges learned so far and reports characters per token.
- **Controls**: corpus (English, code, numbers, repeated text), stop-after-merges, text to tokenise.
- **Step granularity**: one merge per step.
- **Explainer video (~65 s, three scenes)**: MergeLoop, RareAndNumbers, VocabCost.
- **Loss lab**: the "loss" is the merge budget. Same paragraph, six budgets (0 to 47 merges; stops when no pair repeats); metrics: vocabulary size, training and held-out sequence length, held-out characters per token, share of single-character tokens.
- **Math depth**: the merge rule and compression ratio only.
- **Interview focus**: what BPE solves, how training and encoding work, vocabulary-size trade-off, numbers and non-English cost, byte-level BPE, glitch tokens, swapping tokenizers.
