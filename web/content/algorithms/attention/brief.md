# Attention: design brief

Proposed by Claude on 2026-11-23 under the "complete all ML algorithms" goal. **Awaiting the user's review.**

- **Playground, two panels**:
  - **Geometry**: six keys are points in 2-D, each carrying a value. Click to move the query. Lines to each key are as thick as its softmax weight, and the output (the weighted average of values) is a blue dot. Controls: temperature and √d scaling.
  - **Self-attention matrix** for a short sentence with hand-made 2-D embeddings (Q = K = V = embeddings), with an optional causal mask.
- **No steps**: everything is instant.
- **Video**: one scene. Query · keys → scores → softmax → weighted sum of values.
- **Interview focus**: Q/K/V roles, why scale by √d, softmax temperature, masking, attention vs RNNs (parallelism, long range), O(n²) cost and efficient variants.

## Explained simply (2026-12-01)

Plain-language layer (`explain.mdx` + `explain.tsx`), built in the k-means format the user approved on 2026-12-01.

- **Figures**: SoftLookup (Asking a library a fuzzy question) · WhoLooksAtWhom (Every word looks at every other word).
- **Real-world examples**: Where attention came from: translation, Every large language model, Beyond text.

## Loss functions & metrics (added 2026-12-01, awaiting the user's review)

`losses.ts` lists the losses/criteria and evaluation metrics with formula, pros and cons; `losslab.tsx` runs this algorithm under each one and scores every result on every metric. Built under a `/goal` without the pairing Q&A. The lab's "Try this" claim was checked against its actual numbers.
