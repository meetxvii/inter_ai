# Prompting & Structured Output: design brief

Confirmed by the user on 2026-12-09 together with the other L1 briefs. Cheat sheet, Q&A, MCQs and snippets are drafts awaiting review.

- **Playground**: the validate-and-retry loop, one beat per step: prompt with schema, model reply, validator check (✓ or ✗ with field-level errors), the feedback message sent back, next reply, final result. A stat row shows model calls and input tokens sent (growing with every retry). The schema is shown beside it.
- **Scripted replies**: five scenarios in the shapes models really produce (clean, markdown fences, chatty prose, wrong type fixed on retry, invalid enum never fixed). They are hand-written examples, labelled as such in the page, not recordings. The validator, the tolerant parser and the loop are real code with tests.
- **Controls**: scenario, retries allowed, tolerant parser on/off.
- **Step granularity**: one beat per step.
- **Explainer video (~65 s, three scenes)**: ValidateRetryLoop, FewShotExamples, ChainOfThought.
- **Loss lab**: the "loss" is the output-handling policy. Sliders set the per-attempt validity rate and the cosmetic share of failures (inputs to measure on your own prompts, not claims about any model); six policies (trust, fail closed, 1 retry, 3 retries, tolerant + 2 retries, constrained decoding) are scored exactly on valid rate, silent and detected failures, expected calls and tokens. Default and 60% numbers are pinned in `labdata.test.ts`.
- **Math depth**: $1-(1-p)^{k+1}$, expected calls, and the token growth from re-sent history.
- **Interview focus**: parse vs validate, few-shot, low temperature for extraction, writing a retry, tolerant parsing limits, constrained decoding, correlated failures, injection in extraction, cost of reasoning.
