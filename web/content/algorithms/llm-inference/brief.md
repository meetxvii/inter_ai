# LLM Inference: KV Cache & Context: design brief

Confirmed by the user on 2026-12-09 together with the other L1 briefs. Cheat sheet, Q&A, MCQs and snippets are drafts awaiting review.

- **Playground**: autoregressive generation, one forward pass per step. A grid of 32 context positions shows which tokens were computed this pass (filled), read from the cache (grey) or not yet reached (outline); prompt tokens have a thick bottom edge. A chart plots cumulative tokens computed with and without the cache. Stats: pass, tokens computed this pass and in total; a note gives KV memory for a 7B-class model.
- **Controls**: KV cache on/off, prompt tokens, tokens to generate, concurrent requests (scales the memory figure).
- **Step granularity**: one forward pass per step; pass 1 is the prefill.
- **Explainer video (~65 s, three scenes)**: NoCache, WithCache, MemoryGrows.
- **Loss lab**: the "loss" is the serving policy. One request (1000 shared + 200 user + 200 generated tokens) under five cumulative policies: no cache, KV cache, + grouped-query attention, + int8 KV, + shared-prefix caching. Metrics: tokens computed, attention pairs, KV bytes per token, requests that fit in 20 GiB. Headline numbers are pinned in `labdata.test.ts`.
- **Math depth**: the KV-bytes formula and the closed forms for tokens computed.
- **Interview focus**: what is cached, prefill vs decode, cache size, GQA, why longer context still costs, prefix caching, paged attention, batching trade-off.
