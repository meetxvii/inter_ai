"""KV cache from scratch: single-head attention with and without caching, and the cost model."""

import numpy as np

rng = np.random.default_rng(0)
d = 8
Wq, Wk, Wv = (rng.normal(size=(d, d)) / np.sqrt(d) for _ in range(3))
tokens = rng.normal(size=(10, d))  # stand-ins for token embeddings


def attend(q, K, V):
    scores = K @ q / np.sqrt(d)
    w = np.exp(scores - scores.max())
    return (w / w.sum()) @ V


def decode_without_cache(xs):
    """Recompute keys and values for the whole prefix at every step."""
    outs, computed = [], 0
    for t in range(len(xs)):
        prefix = xs[: t + 1]
        K, V = prefix @ Wk, prefix @ Wv
        computed += len(prefix)
        outs.append(attend(xs[t] @ Wq, K, V))
    return np.array(outs), computed


def decode_with_cache(xs):
    """Compute K and V once per token; append to the cache."""
    K_cache, V_cache, outs, computed = [], [], [], 0
    for x in xs:
        K_cache.append(x @ Wk)
        V_cache.append(x @ Wv)
        computed += 1
        outs.append(attend(x @ Wq, np.array(K_cache), np.array(V_cache)))
    return np.array(outs), computed


a, work_a = decode_without_cache(tokens)
b, work_b = decode_with_cache(tokens)
assert np.allclose(a, b)  # the cache changes cost, never the result
assert work_a == 55 and work_b == 10  # 1+2+...+10 versus 10

# Cost model for a prompt of P tokens and G generated tokens
P, G = 1000, 200
no_cache = G * P + G * (G - 1) // 2
with_cache = P + G - 1
print(no_cache, with_cache, round(no_cache / with_cache))
assert (no_cache, with_cache) == (219900, 1199)

# KV bytes per token for a 7B-class model (32 layers, 32 KV heads, head dim 128, fp16)
bytes_per_token = 2 * 32 * 32 * 128 * 2
assert bytes_per_token == 524288  # 0.5 MiB
assert bytes_per_token * 8192 == 4 * 1024**3  # 4 GiB for an 8k-token request
