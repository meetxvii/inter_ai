"""KV cache in PyTorch: scaled dot-product attention for one new token, with and without cached keys/values."""

import torch
import torch.nn.functional as F

torch.manual_seed(0)
d, n = 16, 6
x = torch.randn(n, d)
Wq, Wk, Wv = (torch.randn(d, d) / d**0.5 for _ in range(3))

# Full causal attention over all n tokens at once (what a no-cache pass computes).
q, k, v = x @ Wq, x @ Wk, x @ Wv
full = F.scaled_dot_product_attention(q[None], k[None], v[None], is_causal=True)[0]

# Cached decoding: the last token's query attends over cached keys/values.
cached_k, cached_v = k[:-1], v[:-1]  # what was stored by earlier steps
k_all = torch.cat([cached_k, k[-1:]])
v_all = torch.cat([cached_v, v[-1:]])
last = F.scaled_dot_product_attention(q[-1:][None], k_all[None], v_all[None])[0]

assert torch.allclose(full[-1], last[0], atol=1e-5)  # same output, one position of new work
print("cached decode matches full attention for the last token")
