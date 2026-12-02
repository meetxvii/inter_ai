"""One pre-norm Transformer block forward pass from scratch in NumPy."""

import numpy as np

rng = np.random.default_rng(0)
n, d, heads = 6, 16, 4
dh = d // heads


def layer_norm(x):
    return (x - x.mean(-1, keepdims=True)) / np.sqrt(x.var(-1, keepdims=True) + 1e-5)


def softmax(z):
    z = z - z.max(-1, keepdims=True)
    return np.exp(z) / np.exp(z).sum(-1, keepdims=True)


def positional_encoding(n, d):
    pos, i = np.arange(n)[:, None], np.arange(d)[None, :]
    angle = pos / 10000 ** (2 * (i // 2) / d)
    return np.where(i % 2 == 0, np.sin(angle), np.cos(angle))


W = {k: rng.normal(0, d**-0.5, (d, d)) for k in "qkvo"}
W1, W2 = rng.normal(0, d**-0.5, (d, 4 * d)), rng.normal(0, (4 * d) ** -0.5, (4 * d, d))
x = rng.normal(0, 1, (n, d)) + positional_encoding(n, d)

h = layer_norm(x)
Q, K, V = (h @ W[k] for k in "qkv")
split = lambda m: m.reshape(n, heads, dh).transpose(1, 0, 2)  # (heads, n, dh)
scores = split(Q) @ split(K).transpose(0, 2, 1) / np.sqrt(dh)
scores += np.triu(np.full((n, n), -np.inf), 1)  # causal mask
attn = softmax(scores) @ split(V)
x = x + attn.transpose(1, 0, 2).reshape(n, d) @ W["o"]  # residual
x = x + np.maximum(0, layer_norm(x) @ W1) @ W2  # residual around the MLP

print("block output shape:", x.shape)
assert x.shape == (n, d) and np.isfinite(x).all()
