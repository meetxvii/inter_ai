# Transformer: design brief

Proposed by Claude on 2026-11-23 under the "complete all ML algorithms" goal. **Awaiting the user's review.**

- **Playground**: one Transformer block's forward pass on a short sentence with fixed random weights (d = 16). It shows the token embeddings + sinusoidal positional encodings (heatmap), one attention map per head, and the residual stream before and after layer norm. A **shuffle** button permutes the words: without positional encoding the attention pattern just permutes along with them; with it, it changes.
- **No steps**: forward pass only, instant.
- **Controls**: sentence, number of heads (1/2/4), positional encoding on/off, causal mask, shuffle.
- **Video**: one scene. The block diagram: embed + position → multi-head attention → add & norm → feed-forward → add & norm, ×N.
- **Interview focus**: block structure, why positional encodings, multi-head, residuals and pre-/post-norm, encoder vs decoder vs encoder-decoder, KV cache, scaling.

## Explained simply (2026-12-01)

Plain-language layer (`explain.mdx` + `explain.tsx`), built in the k-means format the user approved on 2026-12-01.

- **Figures**: ArchitectureMap (The Transformer, from text to next word) · WordOrder (Does the model know word order?) · NextWordGame (Writing one word at a time).
- **Real-world examples**: One architecture, many senses, Chat assistants and coding tools, Search and translation.

## Loss functions & metrics (added 2026-12-01, awaiting the user's review)

`losses.ts` lists the losses/criteria and evaluation metrics with formula, pros and cons; `losslab.tsx` runs this algorithm under each one and scores every result on every metric. Built under a `/goal` without the pairing Q&A. The lab's "Try this" claim was checked against its actual numbers.
