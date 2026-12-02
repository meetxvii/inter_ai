# Embeddings: design brief

Proposed by Claude on 2026-11-23 under the "complete all ML algorithms" goal. **Awaiting the user's review.**

- **Playground**: skip-gram word2vec with negative sampling, trained live on a tiny generated corpus with three topics (animals, colours, numbers). Vectors are 2-D, so they're plotted directly. Each step is one pass over the corpus; words of a topic drift together. Click a word to list its nearest neighbours by cosine similarity. Topic colours use the categorical palette (labels only; the model never sees them).
- **Controls**: window size, negatives per pair, learning rate, seed.
- **Side panel**: loss per epoch; within- vs across-topic similarity.
- **Video**: one scene. Words that share contexts slide toward each other.
- **Interview focus**: the distributional hypothesis, one-hot vs dense, skip-gram vs CBOW, negative sampling, cosine similarity and analogies, contextual (Transformer) vs static embeddings, embedding layers in practice.

## Explained simply (2026-12-01)

Plain-language layer (`explain.mdx` + `explain.tsx`), built in the k-means format the user approved on 2026-12-01.

- **Figures**: WordsFindTheirPlace (Teaching words where to live) · DirectionsHaveMeaning (Directions that mean something) · OneHotVsDense (Why not just number the words?).
- **Real-world examples**: Embeddings can learn our biases, Search by meaning and chatbots over your documents, Recommendations, Spotting duplicates and fraud.

## Loss functions & metrics (added 2026-12-01, awaiting the user's review)

`losses.ts` lists the losses/criteria and evaluation metrics with formula, pros and cons; `losslab.tsx` runs this algorithm under each one and scores every result on every metric. Built under a `/goal` without the pairing Q&A. The lab's "Try this" claim was checked against its actual numbers.
