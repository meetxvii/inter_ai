"""PyTorch: scaled_dot_product_attention and nn.MultiheadAttention."""

import torch
import torch.nn.functional as F
from torch import nn

torch.manual_seed(0)
x = torch.randn(1, 5, 16)  # (batch, sequence, features)
q = k = v = x.view(1, 5, 2, 8).transpose(1, 2)  # 2 heads of 8 dims
out = F.scaled_dot_product_attention(q, k, v, is_causal=True)  # fused kernel (FlashAttention when available)
print("per-head output:", tuple(out.shape))

mha = nn.MultiheadAttention(embed_dim=16, num_heads=2, batch_first=True)
mask = nn.Transformer.generate_square_subsequent_mask(5)
y, w = mha(x, x, x, attn_mask=mask)
print("average attention weights:\n", w[0].detach().numpy().round(2))
assert torch.allclose(w[0].triu(1), torch.zeros(5, 5))
