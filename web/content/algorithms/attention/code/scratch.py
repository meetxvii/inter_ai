"""Scaled dot-product self-attention from scratch, with a causal mask."""

import numpy as np

rng = np.random.default_rng(0)
n, d_model, d_k = 5, 16, 8
X = rng.normal(0, 1, (n, d_model))  # 5 token embeddings
W_q, W_k, W_v = (rng.normal(0, d_model**-0.5, (d_model, d_k)) for _ in range(3))


def softmax(z):
    z = z - z.max(-1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(-1, keepdims=True)


Q, K, V = X @ W_q, X @ W_k, X @ W_v
scores = Q @ K.T / np.sqrt(d_k)
scores[np.triu_indices(n, k=1)] = -np.inf  # causal mask: no peeking at later tokens
weights = softmax(scores)
out = weights @ V

print("attention weights (row = query):\n", weights.round(2))
assert np.allclose(weights.sum(1), 1) and np.allclose(np.triu(weights, 1), 0)
assert out.shape == (n, d_k)
